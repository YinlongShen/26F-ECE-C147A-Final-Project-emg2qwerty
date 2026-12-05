"""Shape/length checks for the pluggable encoders and the generic CTC module."""
from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from emg2qwerty.charset import charset
from emg2qwerty.lightning import SEMGEncoderCTCModule, TDSConvCTCModule

FREQ = 33  # n_fft 64 -> 33 bins
OPT = OmegaConf.create({"_target_": "torch.optim.Adam", "lr": 1e-3})
SCHED = OmegaConf.create({
    "scheduler": {"_target_": "torch.optim.lr_scheduler.ConstantLR", "factor": 1.0},
    "interval": "epoch",
})
DEC = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})

ENCODERS = {
    "tds": {"_target_": "emg2qwerty.modules.TDSEncoder"},
    "bilstm": {"_target_": "emg2qwerty.modules.RNNEncoder", "hidden_size": 64, "num_layers": 2},
    "gru_causal": {"_target_": "emg2qwerty.modules.RNNEncoder", "cell": "gru",
                   "bidirectional": False, "hidden_size": 64, "num_layers": 2},
    "hybrid": {"_target_": "emg2qwerty.modules.RNNEncoder", "conv_blocks": 2,
               "hidden_size": 64, "num_layers": 1},
    "transformer": {"_target_": "emg2qwerty.modules.TransformerEncoder", "d_model": 64,
                    "nhead": 4, "num_layers": 2, "dim_feedforward": 128},
    "conformer": {"_target_": "emg2qwerty.modules.ConformerEncoder", "d_model": 64,
                  "nhead": 4, "num_layers": 2, "ffn_dim": 128},
}


def make(encoder: str, **kw) -> SEMGEncoderCTCModule:
    kw.setdefault("in_features", 16 * FREQ)
    return SEMGEncoderCTCModule(
        mlp_features=[384],
        encoder=OmegaConf.create(ENCODERS[encoder]),
        optimizer=OPT, lr_scheduler=SCHED, decoder=DEC, **kw,
    ).eval()


@pytest.mark.parametrize("encoder", list(ENCODERS))
def test_forward_lengths(encoder: str) -> None:
    module = make(encoder)
    T, N = 622, 3
    lengths = torch.tensor([622, 600, 510], dtype=torch.int32)
    x = torch.randn(T, N, 2, 16, FREQ)
    em, em_len = module(x, lengths)
    assert em.shape[1] == N and em.shape[2] == charset().num_classes
    if module.encoder.shrinks_time:
        assert torch.equal(em_len, lengths - (T - em.shape[0]))
    else:
        assert torch.equal(em_len, lengths - 112 - 12)
    assert torch.allclose(em.exp().sum(-1)[: em_len[0], 0], torch.ones(int(em_len[0])), atol=1e-4)


@pytest.mark.parametrize("encoder", ["bilstm", "transformer", "conformer"])
def test_chunked_forward_covers_sequence(encoder: str) -> None:
    module = make(encoder, test_chunk_frames=500)
    T = 1730
    x = torch.randn(T, 1, 2, 16, FREQ)
    em, em_len = module.chunked_forward(x, torch.tensor([T], dtype=torch.int32))
    assert em.shape[0] == T and int(em_len[0]) == T


@pytest.mark.parametrize("encoder", ["bilstm", "transformer"])
def test_chunked_forward_custom_context(encoder: str) -> None:
    T = 1730
    x = torch.randn(T, 1, 2, 16, FREQ)
    n = torch.tensor([T], dtype=torch.int32)
    default = make(encoder, test_chunk_frames=40)
    custom = make(encoder, test_chunk_frames=40, test_chunk_context=[0, 0])
    custom.load_state_dict(default.state_dict())
    em_d, len_d = default.chunked_forward(x, n)
    em_c, len_c = custom.chunked_forward(x, n)
    assert em_c.shape[0] == T == int(len_c[0]) == int(len_d[0])
    assert not torch.allclose(em_c, em_d)  # the context really changed
    # Explicitly passing the training context reproduces the default.
    same = make(encoder, test_chunk_frames=40, test_chunk_context=[112, 12])
    same.load_state_dict(default.state_dict())
    assert torch.allclose(same.chunked_forward(x, n)[0], em_d)


def test_batch_logspec_matches_cpu_transform() -> None:
    from emg2qwerty.data import WindowedEMGDataset
    from emg2qwerty.modules import BatchLogSpectrogram
    from emg2qwerty.transforms import LogSpectrogram

    torch.manual_seed(0)
    raws = [torch.randn(n, 2, 16) * 30 for n in (10000, 9937, 6200)]
    cpu = LogSpectrogram(n_fft=64, hop_length=16)
    batch = WindowedEMGDataset.collate(
        [(cpu(r), torch.zeros(1, dtype=torch.long)) for r in raws]
    )
    raw_batch = torch.nn.utils.rnn.pad_sequence(raws)
    lengths = torch.tensor([len(r) for r in raws], dtype=torch.int32)
    frames, frame_lengths = BatchLogSpectrogram(64, 16)(raw_batch, lengths)
    assert torch.equal(frame_lengths, batch["input_lengths"])
    assert frames.shape == batch["inputs"].shape
    assert torch.allclose(frames, batch["inputs"], atol=1e-4)


def test_batch_logspec_chunked_long_input() -> None:
    from emg2qwerty.modules import BatchLogSpectrogram

    spec = BatchLogSpectrogram(64, 16)
    x = torch.randn(70001, 1, 2, 3) * 30
    lengths = torch.tensor([70001])
    full, n_full = spec(x, lengths)
    spec.MAX_CHUNK_SAMPLES = 5000  # force several chunks
    chunked, n_chunked = spec(x, lengths)
    assert torch.equal(n_full, n_chunked)
    assert full.shape == chunked.shape == ((70001 - 64) // 16 + 1, 1, 2, 3, 33)
    assert torch.allclose(full, chunked, atol=1e-5)


def test_batch_specaugment() -> None:
    from emg2qwerty.modules import BatchSpecAugment

    aug = BatchSpecAugment(3, 25, 2, 4)
    x = torch.randn(622, 8, 2, 16, 33) + 10.0  # no natural zeros
    lengths = torch.full((8,), 622)
    aug.eval()
    assert torch.equal(aug(x, lengths), x)
    aug.train()
    torch.manual_seed(0)
    y = aug(x, lengths)
    changed = y != x
    assert y.shape == x.shape
    assert torch.all(y[changed] == 0.0)
    frac = changed.float().mean().item()
    assert 0.01 < frac < 0.5, frac


def test_gpu_frontend_module() -> None:
    gpu = OmegaConf.create({"n_fft": 64, "hop_length": 16, "specaug": {
        "n_time_masks": 3, "time_mask_param": 25, "n_freq_masks": 2, "freq_mask_param": 4}})
    module = make("bilstm", gpu_frontend=gpu, test_chunk_frames=500)
    raw = torch.randn(10000, 3, 2, 16)
    lengths = torch.tensor([10000, 9000, 8000], dtype=torch.int32)
    em, em_len = module(raw, lengths)
    frames = (lengths - 64) // 16 + 1
    assert torch.equal(em_len, (frames - 112 - 12).to(em_len.dtype))
    long_raw = torch.randn(30000, 1, 2, 16)
    em, em_len = module.chunked_forward(long_raw, torch.tensor([30000], dtype=torch.int32))
    assert int(em_len[0]) == (30000 - 64) // 16 + 1 == em.shape[0]


@pytest.mark.parametrize("fs,n_fft,hop", [(1000, 32, 8), (500, 16, 4), (250, 8, 2)])
def test_gpu_resample_keeps_frame_grid(fs: int, n_fft: int, hop: int) -> None:
    import math
    gpu = OmegaConf.create({"n_fft": n_fft, "hop_length": hop, "resample_freq": fs})
    module = make("bilstm", gpu_frontend=gpu, in_features=16 * (n_fft // 2 + 1))
    raw = torch.randn(10000, 2, 2, 16)
    lengths = torch.tensor([10000, 9000], dtype=torch.int32)
    frames, frame_lengths = module.featurize(raw, lengths)
    assert frames.shape[-1] == n_fft // 2 + 1
    expected = torch.tensor([(math.ceil(n * fs / 2000) - n_fft) // hop + 1 for n in (10000, 9000)])
    assert torch.equal(frame_lengths.long(), expected)
    assert torch.equal(module.num_frames(lengths).long(), expected)
    # Same 125 Hz frame grid as the 2 kHz front end (n_fft 64, hop 16).
    assert abs(int(expected[0]) - ((10000 - 64) // 16 + 1)) <= 1
    em, em_len = module(raw, lengths)
    assert torch.equal(em_len.long(), expected - 112 - 12)


def test_resampled_lengths_no_int32_overflow() -> None:
    # A whole test session is ~2.4M samples; 2.4M * 1000 exceeds int32.
    n = 2_400_011
    lengths = torch.tensor([n], dtype=torch.int32)
    for fs in (1000, 500, 250):
        assert int(SEMGEncoderCTCModule._resampled_lengths(lengths, fs)[0]) == -(-n * fs // 2000)
    gpu = OmegaConf.create({"n_fft": 32, "hop_length": 8, "resample_freq": 1000})
    module = make("bilstm", gpu_frontend=gpu, in_features=16 * 17)
    assert int(module.num_frames(lengths)[0]) == (-(-n // 2) - 32) // 8 + 1


def test_gpu_keep_bins_is_the_low_band_of_the_full_spectrogram() -> None:
    full = make("bilstm", gpu_frontend=OmegaConf.create({"n_fft": 64, "hop_length": 16}))
    cut = make("bilstm", in_features=16 * 17,
               gpu_frontend=OmegaConf.create({"n_fft": 64, "hop_length": 16, "keep_bins": 17}))
    raw = torch.randn(10000, 2, 2, 16)
    lengths = torch.tensor([10000, 9000], dtype=torch.int32)
    f_full, n_full = full.featurize(raw, lengths)
    f_cut, n_cut = cut.featurize(raw, lengths)
    assert f_cut.shape[-1] == 17 and torch.equal(n_full, n_cut)
    assert torch.equal(f_cut, f_full[..., :17])
    em, em_len = cut(raw, lengths)
    assert em.shape[-1] == charset().num_classes and torch.equal(em_len, n_cut - 112 - 12)


def test_gpu_lowpass_only_removes_high_band() -> None:
    gpu = OmegaConf.create({"n_fft": 64, "hop_length": 16, "resample_freq": 500, "lowpass_only": True})
    module = make("bilstm", gpu_frontend=gpu)
    t = torch.arange(20000) / 2000.0
    tone = torch.sin(2 * torch.pi * 600.0 * t) + torch.sin(2 * torch.pi * 100.0 * t)
    raw = tone.view(-1, 1, 1, 1).expand(-1, 1, 2, 16).contiguous()
    lengths = torch.tensor([20000], dtype=torch.int32)
    frames, frame_lengths = module.featurize(raw, lengths)
    assert int(frame_lengths[0]) == (20000 - 64) // 16 + 1
    spec = frames[100:-100, 0, 0, 0]  # (F, 33) log10 power, bins of 31.25 Hz
    assert spec[:, 3].mean() > spec[:, 19].mean() + 3  # 100 Hz kept, 600 Hz removed


def test_learnable_filterbank_starts_at_stft() -> None:
    from emg2qwerty.modules import BatchLogSpectrogram, LearnableFilterbank

    torch.manual_seed(0)
    x = torch.randn(30001, 2, 2, 16) * 30
    lengths = torch.tensor([30001, 25000], dtype=torch.int32)
    ref, ref_len = BatchLogSpectrogram(64, 16)(x, lengths)
    fb = LearnableFilterbank(64, 16, init="stft")
    out, out_len = fb(x, lengths)
    assert torch.equal(ref_len, out_len) and out.shape == ref.shape
    assert torch.allclose(out, ref, atol=2e-3)
    fb.MAX_CHUNK_SAMPLES = 4000  # chunked path, same result
    assert torch.allclose(fb(x, lengths)[0], out, atol=1e-5)
    out.sum().backward()
    assert fb.weight.grad is not None and fb.weight.grad.abs().sum() > 0


def test_learnable_filterbank_module() -> None:
    gpu = OmegaConf.create({"n_fft": 64, "hop_length": 16, "learnable_filterbank": "random",
                            "specaug": {"n_time_masks": 3, "time_mask_param": 25,
                                        "n_freq_masks": 2, "freq_mask_param": 4}})
    module = make("tds", gpu_frontend=gpu)
    assert any(n.startswith("logspec.weight") for n, _ in module.named_parameters())
    raw = torch.randn(10000, 2, 2, 16)
    em, em_len = module(raw, torch.tensor([10000, 9000], dtype=torch.int32))
    assert em.shape[1] == 2 and int(em_len[0]) == (10000 - 64) // 16 + 1 - 4 * 31


def test_tds_generic_matches_baseline() -> None:
    torch.manual_seed(0)
    base = TDSConvCTCModule(
        in_features=16 * FREQ, mlp_features=[384], block_channels=[24] * 4,
        kernel_width=32, optimizer=OPT, lr_scheduler=SCHED, decoder=DEC,
    ).eval()
    gen = make("tds")
    n_base = sum(p.numel() for p in base.parameters())
    n_gen = sum(p.numel() for p in gen.parameters())
    assert n_base == n_gen
    # Copy weights over in order (same layers, same order) and compare outputs.
    for p_gen, p_base in zip(gen.parameters(), base.parameters()):
        p_gen.data.copy_(p_base.data)
    for b_gen, b_base in zip(gen.buffers(), base.buffers()):
        b_gen.data.copy_(b_base.data)
    x = torch.randn(622, 2, 2, 16, FREQ)
    em_gen, _ = gen(x, torch.tensor([622, 622]))
    assert torch.allclose(em_gen, base(x), atol=1e-5)
