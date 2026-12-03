# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


# ---------------------------------------------------------------------------
# On-GPU feature extraction (same math as transforms.LogSpectrogram /
# transforms.SpecAugment, but batched on the model's device; the CPU versions
# were the data-loading bottleneck).
# ---------------------------------------------------------------------------


class BatchLogSpectrogram(nn.Module):
    """log10 power spectrogram of a padded raw batch (T, N, *channels), equal to
    `transforms.LogSpectrogram` (torchaudio Spectrogram: periodic Hann window,
    normalized=True, center=False) applied per item before padding. Frames past
    each item's length are set to 0, as `WindowedEMGDataset.collate` pads them.

    Returns (frames (F, N, *channels, freq), frame_lengths (N,))."""

    def __init__(self, n_fft: int = 64, hop_length: int = 16) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    MAX_CHUNK_SAMPLES = 1 << 18  # bound peak memory for whole-session inputs

    def _logspec(self, signals: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            signals, self.n_fft, self.hop_length, window=self.window,
            center=False, return_complex=True,
        )  # (B, freq, F)
        power = spec.real.pow(2) + spec.imag.pow(2)
        return torch.log10(power / self.window.pow(2).sum() + 1e-6)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, N = inputs.shape[:2]
        channels = inputs.shape[2:]
        signals = inputs.reshape(T, -1).transpose(0, 1).float()  # (N * prod(ch), T)
        if T <= self.MAX_CHUNK_SAMPLES:
            logspec = self._logspec(signals)
        else:
            # Frames are independent, so compute them in hop-aligned time chunks.
            step = (self.MAX_CHUNK_SAMPLES // self.hop_length) * self.hop_length
            pieces = []
            for s in range(0, T - self.n_fft + 1, step):
                e = min(T, s + step + self.n_fft - self.hop_length)
                pieces.append(self._logspec(signals[:, s:e]))
            logspec = torch.cat(pieces, dim=-1)
        freq, F = logspec.shape[-2:]
        logspec = logspec.reshape(N, *channels, freq, F)
        logspec = logspec.permute(-1, *range(0, len(channels) + 1), -2)  # (F, N, *ch, freq)

        frame_lengths = torch.div(lengths - self.n_fft, self.hop_length, rounding_mode="floor") + 1
        pad = torch.arange(F, device=inputs.device)[:, None] >= frame_lengths[None, :]
        logspec = logspec.masked_fill(pad.view(F, N, *([1] * (len(channels) + 1))), 0.0)
        return logspec.contiguous(), frame_lengths.to(lengths.dtype)


class LearnableFilterbank(BatchLogSpectrogram):
    """Learnable replacement for `BatchLogSpectrogram` on raw EMG.

    Every electrode signal goes through the same bank of ``n_fft // 2 + 1``
    cosine/sine filter pairs (1D convolution, kernel ``n_fft``, stride
    ``hop_length``); each pair's squared outputs are summed and log10-compressed.
    ``init="stft"`` starts exactly at the Hann-windowed, normalized STFT power
    spectrum, i.e. the same features as `BatchLogSpectrogram`, so training only
    changes the filters away from it; ``init="random"`` learns them from scratch."""

    def __init__(self, n_fft: int = 64, hop_length: int = 16, init: str = "stft") -> None:
        super().__init__(n_fft, hop_length)
        import math

        n_bins = n_fft // 2 + 1
        t = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(n_bins, dtype=torch.float32)
        angle = 2 * math.pi * k[:, None] * t[None, :] / n_fft
        scale = self.window / self.window.pow(2).sum().sqrt()
        weight = torch.cat([torch.cos(angle), -torch.sin(angle)], dim=0) * scale
        if init == "random":
            weight = torch.randn_like(weight) * weight.std()
        elif init != "stft":
            raise ValueError(f"unknown init {init!r}")
        self.n_bins = n_bins
        self.weight = nn.Parameter(weight.unsqueeze(1))  # (2 * bins, 1, n_fft)

    def _logspec(self, signals: torch.Tensor) -> torch.Tensor:
        y = nn.functional.conv1d(signals.unsqueeze(1), self.weight, stride=self.hop_length)
        power = y[:, : self.n_bins].pow(2) + y[:, self.n_bins :].pow(2)  # (B, bins, F)
        return torch.log10(power + 1e-6)


class BatchSpecAugment(nn.Module):
    """`transforms.SpecAugment` for a padded batch (F, N, *channels, freq), training only.
    Per item, U{0..n} masks are drawn; each mask is i.i.d. per (item, channel group)
    with torchaudio's `mask_along_axis_iid` sampling (time masks use the item's own
    length)."""

    def __init__(
        self,
        n_time_masks: int = 0,
        time_mask_param: int = 0,
        n_freq_masks: int = 0,
        freq_mask_param: int = 0,
        mask_value: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_time_masks = n_time_masks
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.freq_mask_param = freq_mask_param
        self.mask_value = mask_value

    def _masks(self, n_masks, param, size, axis_len, groups, device):
        """Boolean mask (axis_len, *groups) covering the union of drawn masks."""
        N = groups[0]
        n_per_item = torch.randint(0, n_masks + 1, (N,), device=device)
        n_per_item = n_per_item.view(N, *([1] * (len(groups) - 1)))
        pos = torch.arange(axis_len, device=device).view(-1, *([1] * len(groups)))
        union = torch.zeros((axis_len, *groups), dtype=torch.bool, device=device)
        for m in range(n_masks):
            value = torch.rand(groups, device=device) * param
            min_value = torch.rand(groups, device=device) * (size - value)
            start = min_value.long()
            end = start + value.long()
            hit = (pos >= start) & (pos < end) & (n_per_item > m)
            union |= hit
        return union

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        F, N = x.shape[:2]
        groups = (N, *x.shape[2:-1])
        freq = x.shape[-1]
        if self.n_time_masks > 0 and self.time_mask_param > 0:
            size = lengths.view(N, *([1] * (len(groups) - 1))).float()
            tmask = self._masks(self.n_time_masks, self.time_mask_param, size, F, groups, x.device)
            x = x.masked_fill(tmask.unsqueeze(-1), self.mask_value)
        if self.n_freq_masks > 0 and self.freq_mask_param > 0:
            fmask = self._masks(self.n_freq_masks, self.freq_mask_param, float(freq), freq, groups, x.device)
            x = x.masked_fill(fmask.movedim(0, -1).unsqueeze(0), self.mask_value)
        return x


# ---------------------------------------------------------------------------
# Pluggable sequence encoders for `SEMGEncoderCTCModule`.
#
# Every encoder takes ``(inputs, lengths)`` with inputs of shape (T, N, C) and
# returns ``(outputs, output_lengths)`` with outputs of shape (T', N, out_features).
# ``shrinks_time = True`` means the encoder consumes context itself (valid
# convolutions, T' < T); otherwise T' == T and the Lightning module trims the
# padded context frames before computing the CTC loss.
# ---------------------------------------------------------------------------


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(N,) lengths -> (N, max_len) bool mask that is True on padded positions."""
    steps = torch.arange(max_len, device=lengths.device)
    return steps[None, :] >= lengths[:, None]


class TDSEncoder(nn.Module):
    """The baseline TDS-Conv encoder (valid convolutions, shrinks time by
    ``len(block_channels) * (kernel_width - 1)`` frames)."""

    shrinks_time = True

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()
        self.tds = TDSConvEncoder(num_features, block_channels, kernel_width)
        self.out_features = num_features

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tds(inputs)
        return x, lengths - (inputs.shape[0] - x.shape[0])


class SameTDSConv2dBlock(TDSConv2dBlock):
    """`TDSConv2dBlock` with symmetric zero padding so that T_out == T_in."""

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        assert kernel_width % 2 == 1, "use an odd kernel for symmetric padding"
        super().__init__(channels, width, kernel_width)
        self.conv2d.padding = (0, kernel_width // 2)


class RNNEncoder(nn.Module):
    """Stacked (Bi)LSTM / (Bi)GRU over packed sequences, optionally preceded by
    length-preserving TDS conv blocks (CNN+RNN hybrid when ``conv_blocks > 0``)."""

    shrinks_time = False

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        cell: str = "lstm",
        bidirectional: bool = True,
        dropout: float = 0.2,
        conv_blocks: int = 0,
        conv_channels: int = 24,
        conv_kernel_width: int = 31,
    ) -> None:
        super().__init__()
        convs: list[nn.Module] = []
        for _ in range(conv_blocks):
            convs += [
                SameTDSConv2dBlock(
                    conv_channels, num_features // conv_channels, conv_kernel_width
                ),
                TDSFullyConnectedBlock(num_features),
            ]
        self.convs = nn.Sequential(*convs)

        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.out_features = hidden_size * (2 if bidirectional else 1)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.convs(inputs)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), enforce_sorted=False
        )
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, total_length=x.shape[0])
        return self.dropout(out), lengths


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20000) -> None:
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(1e4)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (T, N, d)
        return x + self.pe[: x.shape[0]]


class TransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder with sinusoidal positions and padding masks."""

    shrinks_time = False

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(num_features, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.out_features = d_model

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pos(self.in_proj(inputs))
        mask = lengths_to_padding_mask(lengths, x.shape[0])
        return self.encoder(x, src_key_padding_mask=mask), lengths


class ConformerEncoder(nn.Module):
    """torchaudio Conformer (MHSA + depthwise conv module, no explicit positions)."""

    shrinks_time = False

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 1024,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        import torchaudio

        self.in_proj = nn.Linear(num_features, d_model)
        self.conformer = torchaudio.models.Conformer(
            input_dim=d_model,
            num_heads=nhead,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=conv_kernel_size,
            dropout=dropout,
        )
        self.out_features = d_model

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(inputs).transpose(0, 1)  # (N, T, d)
        x, lengths = self.conformer(x, lengths)
        return x.transpose(0, 1), lengths
