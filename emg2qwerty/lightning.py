# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    BatchLogSpectrogram,
    BatchSpecAugment,
    LearnableFilterbank,
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class TDSConvCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class SEMGEncoderCTCModule(pl.LightningModule):
    """Baseline front end (per-channel `SpectrogramNorm` + per-band rotation
    invariant MLP) followed by a pluggable sequence encoder (see the encoders
    in `emg2qwerty.modules`) and a linear CTC head.

    Training windows carry ``datamodule.padding`` samples of context on each
    side, but their labels only cover the un-padded window. Encoders that keep
    the time length (RNN, Transformer, ...) therefore drop ``context_frames``
    = (left, right) spectrogram frames from each item before the CTC loss, so
    the context is seen but never asked to be transcribed. Encoders that consume
    context themselves (``shrinks_time``, e.g. the TDS baseline) are untouched.

    At test time a whole session is decoded at once. With ``test_chunk_frames``
    set (and a length-preserving encoder), the session is instead decoded in
    chunks of that many frames, each with the same left/right context as in
    training, and the chunk outputs are concatenated. ``test_chunk_context``
    (left, right) overrides that context for chunked decoding only (training
    and windowed validation keep ``context_frames``), e.g. to measure how much
    context an encoder needs at inference.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        encoder: DictConfig,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        num_bands: int = 2,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
        context_frames: Sequence[int] = (112, 12),
        test_chunk_frames: int | None = None,
        test_chunk_context: Sequence[int] | None = None,
        gpu_frontend: DictConfig | None = None,
        train_decode_every: int = 1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # Optional on-device feature extraction: inputs are then raw EMG
        # (T, N, bands, C) and the log-spectrogram / SpecAugment run here.
        self.logspec = self.specaug = None
        if gpu_frontend is not None:
            filterbank = gpu_frontend.get("learnable_filterbank")
            if filterbank:  # "stft" or "random" initialization
                self.logspec = LearnableFilterbank(
                    gpu_frontend["n_fft"], gpu_frontend["hop_length"], init=filterbank
                )
            else:
                self.logspec = BatchLogSpectrogram(
                    gpu_frontend["n_fft"], gpu_frontend["hop_length"]
                )
            if gpu_frontend.get("specaug") is not None:
                self.specaug = BatchSpecAugment(**gpu_frontend["specaug"])

        num_features = num_bands * mlp_features[-1]
        self.frontend = nn.Sequential(
            # (T, N, bands, C, freq)
            SpectrogramNorm(channels=num_bands * electrode_channels),
            # (T, N, bands, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                offsets=tuple(rotation_offsets),
                num_bands=num_bands,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
        )
        self.encoder = instantiate(encoder, num_features=num_features)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class, zero_infinity=True)
        self.decoder = instantiate(decoder)

        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def featurize(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw EMG -> (spectrogram frames, frame lengths) if the GPU front end is
        enabled; otherwise the inputs already are spectrogram frames.

        Optional ``gpu_frontend.resample_freq`` resamples the 2 kHz input
        (anti-aliased windowed sinc) before the spectrogram; with
        ``lowpass_only`` the signal is resampled back to 2 kHz instead, which
        removes the same band but keeps the input size (bandwidth control).
        ``keep_bins`` keeps only the lowest frequency bins of the spectrogram
        (no resampling): with n_fft 64 at 2 kHz, 17 bins are the same 0-500 Hz
        bins, 31.25 Hz apart, as the 1 kHz front end (n_fft 32)."""
        if self.logspec is None:
            return inputs, input_lengths
        cfg = self.hparams.gpu_frontend
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x, lengths = inputs.float(), input_lengths
            fs = cfg.get("resample_freq")
            if fs and int(fs) != self.RAW_FREQ:
                x, lengths = self._resample(x, lengths, int(fs), bool(cfg.get("lowpass_only")))
            x, lengths = self.logspec(x, lengths)
            keep_bins = cfg.get("keep_bins")
            if keep_bins:  # band-cut control: drop the upper frequency bins
                x = x[..., : int(keep_bins)].contiguous()
            if self.specaug is not None:
                x = self.specaug(x, lengths)
        return x, lengths

    RAW_FREQ: ClassVar[int] = 2000

    def _resample(
        self, x: torch.Tensor, lengths: torch.Tensor, fs: int, lowpass_only: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torchaudio

        T = x.shape[0]
        y = torchaudio.functional.resample(x.movedim(0, -1), self.RAW_FREQ, fs)
        if lowpass_only:
            y = torchaudio.functional.resample(y, fs, self.RAW_FREQ)[..., :T]
            return y.movedim(-1, 0).contiguous(), lengths
        new_lengths = self._resampled_lengths(lengths, fs)
        return y.movedim(-1, 0).contiguous(), new_lengths.to(lengths.dtype)

    @classmethod
    def _resampled_lengths(cls, lengths: torch.Tensor, fs: int) -> torch.Tensor:
        """ceil(lengths * fs / RAW_FREQ), computed in int64: lengths are int32 and a
        whole session (~2.4M samples) times fs overflows int32 at fs >= 1000."""
        return torch.div(lengths.long() * fs + cls.RAW_FREQ - 1, cls.RAW_FREQ, rounding_mode="floor")

    def forward(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor,
        trim: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(*self.featurize(inputs, input_lengths), trim=trim)

    def encode(
        self,
        frames: torch.Tensor,
        frame_lengths: torch.Tensor,
        trim: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_lengths = frame_lengths
        x = self.frontend(frames)
        x, lengths = self.encoder(x, input_lengths)
        emissions = self.head(x)  # (T, N, num_classes)

        if not self.encoder.shrinks_time:
            left, right = trim if trim is not None else self.hparams.context_frames
            if left or right:
                items = [
                    emissions[left : int(n) - right, i] for i, n in enumerate(lengths)
                ]
                emissions = nn.utils.rnn.pad_sequence(items)
                lengths = torch.as_tensor(
                    [len(item) for item in items],
                    dtype=input_lengths.dtype,
                    device=input_lengths.device,
                )
        return emissions, lengths

    @torch.no_grad()
    def chunked_forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode a single long sequence (N == 1) chunk by chunk."""
        assert inputs.shape[1] == 1 and not self.encoder.shrinks_time
        frames, frame_lengths = self.featurize(inputs, input_lengths)
        chunk = int(self.hparams.test_chunk_frames)
        left, right = self.hparams.get("test_chunk_context") or self.hparams.context_frames
        T = int(frame_lengths[0])
        pieces = []
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            a, b = max(0, start - left), min(T, end + right)
            em, em_len = self.encode(
                frames[a:b], frame_lengths.new_tensor([b - a]), trim=(start - a, b - end)
            )
            pieces.append(em[: int(em_len[0])])
        emissions = torch.cat(pieces, dim=0)
        return emissions, input_lengths.new_tensor([emissions.shape[0]])

    def num_frames(self, input_lengths: torch.Tensor) -> torch.Tensor:
        if self.logspec is None:
            return input_lengths
        cfg = self.hparams.gpu_frontend
        fs = cfg.get("resample_freq")
        if fs and int(fs) != self.RAW_FREQ and not cfg.get("lowpass_only"):
            input_lengths = self._resampled_lengths(input_lengths, int(fs)).to(input_lengths.dtype)
        n_fft, hop = self.logspec.n_fft, self.logspec.hop_length
        return torch.div(input_lengths - n_fft, hop, rounding_mode="floor") + 1

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], batch_idx: int = 0, *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        if phase == "test" and not self.encoder.shrinks_time:
            # A whole session: there is no padded context to trim.
            if self.hparams.get("test_chunk_frames"):
                emissions, emission_lengths = self.chunked_forward(inputs, input_lengths)
            else:
                emissions, emission_lengths = self.forward(
                    inputs, input_lengths, trim=(0, 0)
                )
        else:
            emissions, emission_lengths = self.forward(inputs, input_lengths)

        if phase == "test":
            # A whole session: the CTC alpha table is frames x (2 x labels + 1)
            # (> 7 GB at 250 Hz frames), and the test loss is never used.
            loss = emissions.new_zeros(())
        else:
            loss = self.ctc_loss(
                log_probs=emissions.float(),  # (T, N, num_classes)
                targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
                input_lengths=emission_lengths,  # (N,)
                target_lengths=target_lengths,  # (N,)
            )
            self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)

        # Greedy decoding runs on the CPU; for training it is only a progress
        # signal, so it can be done on every n-th batch.
        if phase == "train" and batch_idx % max(1, self.hparams.train_decode_every) != 0:
            return loss

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().float().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        if phase == "test":
            # Keep per-session outputs for offline LM decoding / error analysis.
            # Emission frame k corresponds to spectrogram frame k + offset.
            n_frames = int(self.num_frames(input_lengths)[0])
            offset = n_frames - int(emission_lengths[0]) if self.encoder.shrinks_time else 0
            self._test_outputs.append({
                "emissions": emissions[: int(emission_lengths[0]), 0].float().cpu().numpy(),
                "frame_offset": offset,
                "prediction": predictions[0].text,
                "target": LabelData.from_labels(targets[: target_lengths[0], 0]).text,
            })

        return loss

    def on_test_epoch_start(self) -> None:
        self._test_outputs: list[dict[str, Any]] = []

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()
        if phase == "test" and self.trainer is not None and self._test_outputs:
            out_dir = Path(self.trainer.default_root_dir) / getattr(
                self, "test_output_name", "test_outputs"
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            for k, item in enumerate(self._test_outputs):
                np.save(out_dir / f"emissions_{k}.npy", item["emissions"].astype(np.float16))
            summary = [{key: v for key, v in item.items() if key != "emissions"}
                       for item in self._test_outputs]
            with open(out_dir / "decodings.json", "w") as f:
                json.dump(summary, f, indent=1, ensure_ascii=False)

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )
