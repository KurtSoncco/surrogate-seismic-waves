"""Zero-training mathematical-identity & physics-invariant tests for SeisOperatorV3."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
if str(VARDOMAIN_DIR) not in sys.path:
    sys.path.insert(0, str(VARDOMAIN_DIR))

from v3.operator_v3 import SeisOperatorV3  # noqa: E402
from v3.ot_spectral_loss import ShiftAwareSpectralLoss, wasserstein_1d_spectral_loss  # noqa: E402
from v3.physics_invariants import compute_column_physics, resolved_frequency_mask  # noqa: E402
from v3.spectral_heads import quasistatic_low_gate  # noqa: E402


def _freq_grid(n: int = 200, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.logspace(-1.0, 1.0, n, device=device, dtype=torch.float32)


def _randomize_head_weights(model: SeisOperatorV3, seed: int = 7) -> None:
    """Break zero-initialization so tests verify architectural invariants, not init zeros."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 1 and ("head" in name or "conv2" in name or "scatter_mix" in name or "film" in name):
                p.copy_(0.15 * torch.randn(p.shape, generator=gen, dtype=p.dtype, device=p.device))


def _make_canvas(vs: torch.Tensor, zeta: torch.Tensor, n_active: int, f1: float = 1.0, f2: float = 3.0) -> torch.Tensor:
    """Pack ``(B, H, W)`` physical Vs & zeta into the 11-channel metric canvas format."""
    b, h, w = vs.shape
    x = torch.zeros(b, 11, h, w, device=vs.device, dtype=torch.float32)
    x[:, 0] = torch.log(vs.clamp_min(1.0) / 400.0)
    x[:, 1] = torch.log(zeta.clamp_min(1e-6) / 0.02)
    x[:, 2, :n_active, :] = 1.0
    x[:, 9] = math.log(f1)
    x[:, 10] = math.log(f2)
    return x


@pytest.mark.parametrize("readout", ["simple_dimless", "warped", "complex"])
def test_exact_1d_identity(readout: str) -> None:
    """Homogeneous half-space and layered 1D columns must return exact g == 0.0 even with trained weights."""
    torch.manual_seed(0)
    model = SeisOperatorV3(readout=readout, base_channels=16, head_hidden=16, gate_radii_m=(32, 64))
    _randomize_head_weights(model)
    model.eval()

    h, w, k, n_f = 64, 192, 11, 128
    freq = _freq_grid(n_f)
    query = torch.linspace(20.0, w - 21.0, k).unsqueeze(0).expand(2, -1)

    # Sample 0: homogeneous bedrock; Sample 1: 3-layer stratified 1D column (cov0).
    vs = torch.full((2, h, w), 1000.0)
    vs[1, :16, :] = 160.0
    vs[1, 16:36, :] = 340.0
    zeta = torch.full((2, h, w), 0.02)
    zeta[1, :36, :] = 0.035
    x = _make_canvas(vs, zeta, n_active=56)

    prior = torch.randn(2, k, n_f) * 0.5
    prior_c = torch.stack([torch.exp(prior) * torch.cos(prior), torch.exp(prior) * torch.sin(prior)], dim=-1)

    with torch.no_grad():
        out = model(x, query, prior, freq, prior_complex=prior_c if readout == "complex" else None)

    assert float(out["alpha"].abs().max().item()) == 0.0
    assert float(out["g_pred"].abs().max().item()) == 0.0
    assert torch.allclose(out["log_tf_pred"], prior, atol=1e-6)


@pytest.mark.parametrize("readout", ["warped", "complex"])
def test_exact_mirror_equivariance(readout: str) -> None:
    """Flipping an asymmetric dipping basin horizontally must give identical station residuals (<1e-5)."""
    torch.manual_seed(1)
    model = SeisOperatorV3(readout=readout, base_channels=16, head_hidden=16, gate_radii_m=(32, 64))
    _randomize_head_weights(model)
    model.eval()

    h, w, k, n_f = 64, 160, 13, 128
    freq = _freq_grid(n_f)
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    x_pos = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    # Strongly asymmetric basin with steep left wall and gentle right ramp.
    depth = torch.clamp(40.0 - 0.8 * torch.relu(60.0 - x_pos) - 0.35 * torch.relu(x_pos - 60.0), min=0.0)
    vs = torch.where(z < depth, torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    zeta = torch.where(z < depth, torch.full((1, h, w), 0.03), torch.full((1, h, w), 0.005))
    x_in = _make_canvas(vs, zeta, n_active=56)

    query = torch.linspace(15.0, w - 16.0, k).unsqueeze(0)
    prior = torch.sin(torch.linspace(0.0, 6.0, n_f)).view(1, 1, n_f).expand(1, k, n_f).clone()
    prior_c = torch.stack([torch.exp(prior), 0.2 * torch.exp(prior)], dim=-1)

    with torch.no_grad():
        out_pos = model(x_in, query, prior, freq, prior_complex=prior_c if readout == "complex" else None)
        x_flip = torch.flip(x_in, dims=(-1,))
        q_flip = (w - 1.0) - query
        out_neg = model(x_flip, q_flip, prior, freq, prior_complex=prior_c if readout == "complex" else None)

    diff = float((out_pos["g_pred"] - out_neg["g_pred"]).abs().max().item())
    assert diff < 1e-5, f"Mirror equivariance violated: max diff={diff:.3e}"
    # Sanity check: asymmetric basin must actually produce a non-trivial signal!
    assert float(out_pos["g_pred"].abs().max().item()) > 1e-3


def test_translation_and_rock_flank_locality() -> None:
    """Distant rock flanks return exact 0.0, and extending rock pads leaves basin predictions invariant."""
    torch.manual_seed(2)
    # Use compact radii so the test runs fast on CPU while preserving exact locality physics.
    model = SeisOperatorV3(
        readout="warped",
        base_channels=16,
        head_hidden=16,
        gate_radii_m=(32, 96),
        use_reflect_spectral=False,
    )
    _randomize_head_weights(model)
    model.eval()

    h, n_f = 64, 96
    freq = _freq_grid(n_f)
    # Basin in [300, 420] inside a 720 m section -> flanks x < 180 and x > 540 are > 96 m away.
    w_base = 720
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w_base, dtype=torch.float32).view(1, 1, w_base)
    s = ((xg - 360.0).abs() / 60.0).clamp(0.0, 1.0)
    depth = 30.0 * 0.5 * (1.0 + torch.cos(math.pi * s))
    vs = torch.where(z < depth, torch.full((1, h, w_base), 200.0), torch.full((1, h, w_base), 1000.0))
    zeta = torch.where(z < depth, torch.full((1, h, w_base), 0.03), torch.full((1, h, w_base), 0.005))
    x_base = _make_canvas(vs, zeta, n_active=56)

    q_flanks = torch.tensor([[20.0, 100.0, 180.0, 540.0, 620.0, 700.0]])
    q_basin = torch.tensor([[320.0, 340.0, 360.0, 380.0, 400.0]])
    prior_f = torch.zeros(1, q_flanks.shape[1], n_f)
    prior_b = torch.zeros(1, q_basin.shape[1], n_f)

    with torch.no_grad():
        out_f = model(x_base, q_flanks, prior_f, freq)
        out_b1 = model(x_base, q_basin, prior_b, freq)

        # Extend pure rock flanks by +160 m on the left and +160 m on the right.
        pad = 160
        vs_ext = torch.nn.functional.pad(vs, (pad, pad), mode="replicate")
        zeta_ext = torch.nn.functional.pad(zeta, (pad, pad), mode="replicate")
        x_ext = _make_canvas(vs_ext, zeta_ext, n_active=56)
        out_b2 = model(x_ext, q_basin + pad, prior_b, freq)

    # 1. Pure rock flanks farther than max(gate_radii_m) must be bit-exact 0.0!
    assert float(out_f["g_pred"].abs().max().item()) == 0.0
    # 2. Basin interior prediction must be invariant to adding rock padding.
    pad_diff = float((out_b1["g_pred"] - out_b2["g_pred"]).abs().max().item())
    assert pad_diff < 1e-4, f"Padding shifted basin interior by {pad_diff:.3e}"


def test_dip_polarity_sensitivity() -> None:
    """Core encoder sees signed dip polarity before Reynolds symmetrization."""
    torch.manual_seed(3)
    model_raw = SeisOperatorV3(readout="warped", base_channels=16, head_hidden=16, parity_equivariant=False)
    _randomize_head_weights(model_raw)
    model_raw.eval()

    h, w = 64, 128
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    depth_r = 10.0 + 35.0 * (xg / float(w - 1))  # dips deeper to the right
    depth_l = torch.flip(depth_r, dims=(-1,))  # dips deeper to the left
    vs_r = torch.where(z < depth_r, torch.full((1, h, w), 200.0), torch.full((1, h, w), 1000.0))
    vs_l = torch.where(z < depth_l, torch.full((1, h, w), 200.0), torch.full((1, h, w), 1000.0))
    zeta = torch.full((1, h, w), 0.02)

    x_r = _make_canvas(vs_r, zeta, n_active=56)
    x_l = _make_canvas(vs_l, zeta, n_active=56)

    with torch.no_grad():
        lat_r, *_ = model_raw.encode_fields(*model_raw.unpack_canvas(x_r))
        lat_l, *_ = model_raw.encode_fields(*model_raw.unpack_canvas(x_l))

    # At the exact center column x = w/2, the local column Vs(z) is identical,
    # yet left-dip vs right-dip MUST yield distinct raw latents (unlike symmetric _ChainGNO!).
    center_diff = float((lat_r[0, :, w // 2] - lat_l[0, :, w // 2]).abs().max().item())
    assert center_diff > 1e-4, f"Dip polarity lost at center: diff={center_diff:.3e}"


def test_warp_monotonicity_and_zero_init() -> None:
    """Epoch-0 output equals exact 1D column, and frequency warp is strictly monotone under random weights."""
    torch.manual_seed(4)
    model = SeisOperatorV3(readout="warped", base_channels=16, head_hidden=16)
    h, w, k, n_f = 64, 128, 7, 200
    freq = _freq_grid(n_f)
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    vs = torch.where(z < (15.0 + 25.0 * (xg / w)), torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    x = _make_canvas(vs, torch.full((1, h, w), 0.02), n_active=56)
    query = torch.linspace(16.0, w - 17.0, k).unsqueeze(0)
    prior = torch.randn(1, k, n_f)

    # 1. Zero-init exact identity with 1D column
    with torch.no_grad():
        out0 = model(x, query, prior, freq)
    assert float(out0["g_pred"].abs().max().item()) < 1e-6

    # 2. Strict monotonicity even under large random warp weights
    with torch.no_grad():
        for p in model.head.warp_net.parameters():
            p.copy_(2.0 * torch.randn_like(p))
        out1 = model(x, query, prior, freq)
    du = torch.diff(out1["warped_u"], dim=-1)
    assert float(du.min().item()) > 0.0, f"Non-monotone frequency warp detected: min du={float(du.min().item())}"


def test_fres_mask_zero_grad() -> None:
    """Target changes strictly above f_res(x) must produce exact 0.0 loss & gradient difference."""
    torch.manual_seed(5)
    model = SeisOperatorV3(readout="warped", base_channels=16, head_hidden=16, gate_radii_m=(32,))
    _randomize_head_weights(model)
    criterion = ShiftAwareSpectralLoss()

    h, w, k, n_f = 64, 128, 5, 100
    freq = _freq_grid(n_f)
    # Soft soil Vs = 40 m/s -> f_res = 40 / 10 = 4.0 Hz (bins > 4.0 Hz must be masked out).
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    vs = torch.where(z < (10.0 + 20.0 * (xg / w)), torch.full((1, h, w), 40.0), torch.full((1, h, w), 800.0))
    x = _make_canvas(vs, torch.full((1, h, w), 0.02), n_active=56)
    query = torch.linspace(20.0, w - 21.0, k).unsqueeze(0)
    prior = torch.zeros(1, k, n_f)
    valid = torch.ones(1, k, dtype=torch.bool)
    target_a = torch.randn(1, k, n_f) * 0.2
    target_b = target_a.clone()
    # Huge corruption strictly above 4.0 Hz
    target_b[:, :, freq > 4.0] += 50.0

    def grad_vec(tgt: torch.Tensor) -> tuple[float, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        out = model(x, query, prior, freq)
        f_mask = resolved_frequency_mask(out["f_res_hz"], freq)
        assert not bool(f_mask[:, :, freq > 4.0].any().item())
        loss, _ = criterion(out, tgt, valid, f_mask)
        loss.backward()
        grads = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
        return float(loss.item()), grads

    la, ga = grad_vec(target_a)
    lb, gb = grad_vec(target_b)
    assert abs(la - lb) < 1e-6
    assert float((ga - gb).abs().max().item()) < 1e-6


def test_ot_loss_shift_convexity() -> None:
    """1D Wasserstein-1 spectral loss is strictly monotone in peak shift and has non-vanishing gradient."""
    n_f = 200
    u = torch.linspace(0.0, 1.0, n_f)
    mask = torch.ones(1, 1, n_f, dtype=torch.float32)

    def peak(center: float) -> torch.Tensor:
        return 3.0 * torch.exp(-0.5 * ((u - center) / 0.02) ** 2).view(1, 1, n_f)

    true_curve = peak(0.50)
    shifts = [0.0, 0.04, 0.08, 0.14, 0.22]
    vals = [float(wasserstein_1d_spectral_loss(peak(0.50 + s), true_curve, mask).item()) for s in shifts]
    # Strictly increasing even well past the 0.02 peak width where pointwise L1 saturates!
    for a, b in zip(vals[:-1], vals[1:]):
        assert b > a + 1e-4, f"1D W1 loss not strictly increasing under peak shift: {vals}"

    # Verify non-zero gradient pulling a separated peak back toward center=0.50.
    shift_param = torch.tensor(0.15, requires_grad=True)
    pred_curve = 3.0 * torch.exp(-0.5 * ((u - (0.50 + shift_param)) / 0.02) ** 2).view(1, 1, n_f)
    loss = wasserstein_1d_spectral_loss(pred_curve, true_curve, mask)
    loss.backward()
    assert shift_param.grad is not None and float(shift_param.grad.item()) > 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_forward_backward_and_vram() -> None:
    """Verify realistic 2D basin forward/backward + bf16 autocast + peak VRAM on local RTX 5080."""
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    model = SeisOperatorV3(readout="warped", base_channels=32, head_hidden=48).to(device)
    criterion = ShiftAwareSpectralLoss()

    b, h, w, k, n_f = 2, 160, 1536, 64, 1000
    freq = _freq_grid(n_f, device=device)
    z = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w)
    vs = torch.where(z < (20.0 + 40.0 * (xg / w)), torch.full((b, h, w), 180.0, device=device), torch.full((b, h, w), 1000.0, device=device))
    x = _make_canvas(vs, torch.full((b, h, w), 0.02, device=device), n_active=150)
    query = torch.linspace(100.0, w - 101.0, k, device=device).unsqueeze(0).expand(b, -1)
    prior = torch.randn(b, k, n_f, device=device) * 0.5
    target = prior + 0.1 * torch.randn_like(prior)
    valid = torch.ones(b, k, device=device, dtype=torch.bool)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x, query, prior, freq)
        f_mask = resolved_frequency_mask(out["f_res_hz"], freq)
        loss, parts = criterion(out, target, valid, f_mask)
    loss.backward()

    assert torch.isfinite(loss)
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and math.isfinite(grad_norm)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert peak_gb < 12.0, f"Peak VRAM {peak_gb:.2f} GB too close to 16 GB limit"


def test_v3_1_h0_continuity_and_near_wall_rock_flank_zero() -> None:
    """v3.1: H -> 0 has no f0 discontinuity, and H == 0 rock flanks inside the 1200 m TV gate return bit-exact g == 0."""
    torch.manual_seed(11)
    h, w = 80, 600
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    xg = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    # Basin in [200, 400] with H=0 outcropping bedrock flanks in [0, 200) and (400, 600).
    s = ((xg - 300.0).abs() / 100.0).clamp(0.0, 1.0)
    depth = 40.0 * 0.5 * (1.0 + torch.cos(math.pi * s))
    vs = torch.where(z < depth, torch.full((1, h, w), 200.0), torch.full((1, h, w), 1000.0))
    zeta = torch.where(z < depth, torch.full((1, h, w), 0.03), torch.full((1, h, w), 0.005))
    rm = torch.ones_like(vs)

    # 1. Verify smooth H -> 0 transition in compute_column_physics (no jump to 3.16 Hz at H = 0!)
    _, tau_soil, f0_hz, _, tau_raw = compute_column_physics(vs, rm, continuous_h0=True)
    assert float(tau_raw[0, 0, 50].item()) == 0.0
    assert abs(float(f0_hz[0, 0, 50].item()) - 50.0) < 1e-4
    # Compare with legacy v3.0 jump at H=0:
    _, _, f0_legacy, _, _ = compute_column_physics(vs, rm, continuous_h0=False)
    assert float(f0_legacy[0, 0, 50].item()) < 5.0  # legacy dropped to 3.125 Hz on 80 m bedrock

    # 2. Even with huge gate_radii_m=(50, 200, 600, 1200) (so lateral TV > 0 everywhere!),
    # stations on the H=0 bedrock flank >25 m from the basin wall (x <= 170 or x >= 430) must return bit-exact g == 0.0!
    model = SeisOperatorV3(
        readout="warped",
        base_channels=16,
        head_hidden=16,
        gate_radii_m=(50, 200, 600, 1200),
        v3_1=True,
    )
    _randomize_head_weights(model)
    model.eval()
    x_canvas = _make_canvas(vs, zeta, n_active=h)
    freq = _freq_grid(96)
    q_flanks = torch.tensor([[30.0, 100.0, 170.0, 430.0, 500.0, 570.0]])
    q_basin = torch.tensor([[260.0, 300.0, 340.0]])
    with torch.no_grad():
        out_flank = model(x_canvas, q_flanks, torch.zeros(1, q_flanks.shape[1], 96), freq)
        out_basin = model(x_canvas, q_basin, torch.zeros(1, q_basin.shape[1], 96), freq)
    assert float(out_flank["alpha"].abs().max().item()) == 0.0
    assert float(out_flank["g_pred"].abs().max().item()) == 0.0
    assert float(out_basin["g_pred"].abs().max().item()) > 1e-3


def test_v3_1_quasistatic_low_gate_and_calibration_loss() -> None:
    """v3.1: Quasi-static low gate suppresses f << f0, and calibration loss penalizes amplitude shrinkage."""
    freq = _freq_grid(200)
    f0_eff = torch.tensor([[2.0]])  # shallow basin f0 = 2.0 Hz -> f_cut = 0.44 Hz
    gate = quasistatic_low_gate(freq, f0_eff, low_cut_ratio=0.22)
    assert float(gate[0, 0, 0].item()) < 0.06  # at 0.1 Hz, strongly suppressed
    assert float(gate[0, 0, -1].item()) > 0.99  # at 10 Hz, fully open

    # Calibration loss gradient pulls shrunken amplitude scale s=0.3 toward 1.0.
    criterion = ShiftAwareSpectralLoss(focal_beta=1.25, lambda_calib=0.20)
    prior = torch.zeros(1, 2, 200)
    true_g = 0.5 * torch.sin(torch.linspace(0.0, 8.0, 200)).view(1, 1, 200).expand(1, 2, 200)
    scale = torch.tensor(0.30, requires_grad=True)
    pred_g = scale * true_g
    out = {"log_tf_pred": prior + pred_g, "g_pred": pred_g}
    loss, _ = criterion(out, prior + true_g, torch.ones(1, 2, dtype=torch.bool))
    loss.backward()
    assert scale.grad is not None and float(scale.grad.item()) < -0.1

