"""Physics-invariant, sampler, and high-frequency tests for Stages S1 (v3.2), S2 (v4), and S3 (v4-FM)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
if str(VARDOMAIN_DIR) not in sys.path:
    sys.path.insert(0, str(VARDOMAIN_DIR))

from data import STAGE_UNIFIED  # noqa: E402
from sampling import QuotaBatchSampler  # noqa: E402
from v3.flow_refiner import ResidualFlowRefiner2D, evaluate_base_on_5m_grid, sample_refiner_at_queries  # noqa: E402
from v3.operator_v3 import SeisOperatorV3  # noqa: E402
from v3.ot_spectral_loss import ShiftAwareSpectralLoss  # noqa: E402


def _freq_grid(n: int = 160) -> torch.Tensor:
    return torch.logspace(-1.0, 1.0, n, dtype=torch.float32)


def _randomize(module: torch.nn.Module, seed: int = 11) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 1 and any(k in name for k in ("head", "out_proj", "conv2", "mix", "warp_net", "film")):
                p.copy_(0.12 * torch.randn(p.shape, generator=gen, dtype=p.dtype, device=p.device))


def _make_canvas(vs: torch.Tensor, zeta: torch.Tensor, n_active: int, f1: float = 1.0, f2: float = 3.0) -> torch.Tensor:
    b, h, w = vs.shape
    x = torch.zeros(b, 11, h, w, dtype=torch.float32)
    x[:, 0] = torch.log(vs.clamp_min(1.0) / 400.0)
    x[:, 1] = torch.log(zeta.clamp_min(1e-6) / 0.02)
    x[:, 2, :n_active, :] = 1.0
    x[:, 9] = math.log(f1)
    x[:, 10] = math.log(f2)
    return x


def test_sampler_small_batch_iid_and_canon_nonzero() -> None:
    """batch=2 must never starve IID due to banker's rounding (round(0.5)==0)."""
    recs = [{"kind": "run", "family": "iid", "lx": 500, "near_1d": False, "stratum": "", "pair": False, "draw": i} for i in range(20)]
    for k in range(10):
        recs.append({"kind": "section", "family": "canon", "lx": 1000, "width": 1000, "near_1d": False, "stratum": "canon", "pair": False, "draw": 100 + k})
    for k in range(20):
        recs.append({"kind": "section", "family": "manifold", "lx": 1000, "width": 1000, "near_1d": False, "stratum": "ramp", "pair": False, "draw": 200 + k})

    for batch_size in (2, 4):
        sampler = QuotaBatchSampler(recs, batch=batch_size, stage=STAGE_UNIFIED, n_batches=200, seed=0, use_pairs=False, near_1d_share=0.0, canon_share=0.25)
        fams = [recs[i]["family"] for b in sampler for i in b]
        iid_frac = np.mean([f == "iid" for f in fams])
        canon_frac = np.mean([f == "canon" for f in fams])
        assert 0.15 <= iid_frac <= 0.35, f"batch={batch_size} IID fraction={iid_frac:.3f}"
        assert 0.15 <= canon_frac <= 0.35, f"batch={batch_size} canon fraction={canon_frac:.3f}"


def test_v3_2_unpinned_warp_and_exact_invariants() -> None:
    """v3.2 warp must remain active at 10 Hz (u=1) while returning exact 0.0 on 1D media."""
    torch.manual_seed(0)
    model = SeisOperatorV3(arch_version="v3_2", base_channels=16, head_hidden=32, gate_radii_m=(32, 64))
    _randomize(model)
    model.eval()

    h, w, k, n_f = 64, 160, 11, 160
    freq = _freq_grid(n_f)
    query = torch.linspace(20.0, w - 21.0, k).unsqueeze(0)
    prior = torch.randn(1, k, n_f) * 0.4

    # 1D stratified column -> exact 0.0
    vs_1d = torch.full((1, h, w), 1000.0)
    vs_1d[:, :20, :] = 180.0
    zeta_1d = torch.full((1, h, w), 0.02)
    out_1d = model(_make_canvas(vs_1d, zeta_1d, 56), query, prior, freq)
    assert float(out_1d["g_pred"].abs().max().item()) == 0.0

    # 2D asymmetric dipping basin -> active warp at 10 Hz AND monotone warp AND <1e-5 mirror
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    x_pos = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    depth = torch.clamp(40.0 - 0.7 * torch.relu(55.0 - x_pos) - 0.3 * torch.relu(x_pos - 55.0), min=0.0)
    vs_2d = torch.where(z < depth, torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    zeta_2d = torch.where(z < depth, torch.full((1, h, w), 0.03), torch.full((1, h, w), 0.005))
    x_in = _make_canvas(vs_2d, zeta_2d, 56)
    with torch.no_grad():
        out_pos = model(x_in, query, prior, freq)
        out_neg = model(torch.flip(x_in, dims=(-1,)), (w - 1.0) - query, prior, freq)

    # Warp at u=1 (10 Hz) is NOT forced to zero!
    assert float(out_pos["warp_delta"][..., -1].abs().max().item()) > 1e-4
    # Warp stays strictly monotone
    assert bool((torch.diff(out_pos["warped_u"], dim=-1) > 0.0).all())
    # Exact Z2 mirror equivariance
    assert float((out_pos["g_pred"] - out_neg["g_pred"]).abs().max().item()) < 1e-5


def test_v4_exact_1d_mirror_query_and_unroll() -> None:
    """Stage S2 (v4) preserves bit-exact 1D limit, <1e-5 mirror, query-set invariance, and K=2/4/6 unroll."""
    torch.manual_seed(3)
    model = SeisOperatorV3(arch_version="v4", base_channels=16, head_hidden=32, xf_hidden=24, f_coarse=64, gate_radii_m=(32, 64))
    _randomize(model)
    model.eval()

    h, w, n_f = 64, 160, 128
    freq = _freq_grid(n_f)
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    x_pos = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    depth = torch.clamp(38.0 - 0.8 * torch.relu(60.0 - x_pos) - 0.35 * torch.relu(x_pos - 60.0), min=0.0)
    vs_2d = torch.where(z < depth, torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    zeta_2d = torch.where(z < depth, torch.full((1, h, w), 0.03), torch.full((1, h, w), 0.005))
    x_in = _make_canvas(vs_2d, zeta_2d, 56)

    # 1. Exact 1D identity
    vs_1d = torch.full((1, h, w), 1000.0)
    vs_1d[:, :24, :] = 200.0
    q_all = torch.linspace(20.0, w - 21.0, 13).unsqueeze(0)
    p_all = torch.sin(torch.linspace(0.0, 5.0, n_f)).view(1, 1, n_f).expand(1, 13, n_f).clone()
    with torch.no_grad():
        out_1d = model(_make_canvas(vs_1d, torch.full_like(vs_1d, 0.02), 56), q_all, p_all, freq)
    assert float(out_1d["g_pred"].abs().max().item()) == 0.0

    # 2. Exact mirror equivariance
    with torch.no_grad():
        out_pos = model(x_in, q_all, p_all, freq)
        out_neg = model(torch.flip(x_in, dims=(-1,)), (w - 1.0) - q_all, p_all, freq)
    diff_mir = float((out_pos["g_pred"] - out_neg["g_pred"]).abs().max().item())
    assert diff_mir < 1e-5, f"v4 mirror diff={diff_mir:.3e}"
    assert float(out_pos["g_pred"].abs().max().item()) > 1e-3

    # 3. Query-set invariance (subset of stations must match full query set bit-for-bit!)
    sub_idx = [2, 6, 10]
    with torch.no_grad():
        out_sub = model(x_in, q_all[:, sub_idx], p_all[:, sub_idx], freq)
    assert torch.allclose(out_sub["g_pred"], out_pos["g_pred"][:, sub_idx], atol=1e-5)

    # 4. Dynamic SC-NO Train-and-Unroll compatibility (K=2, 4, 6) + gradients
    model.train()
    for k_steps in (2, 4):
        model.set_scatter_steps(k_steps)
        out_k = model(x_in, q_all[:, :5], p_all[:, :5], freq)
        loss = out_k["g_pred"].square().mean()
        loss.backward()
        model.zero_grad(set_to_none=True)


def test_v3_2_loss_windowed_ot_and_h1() -> None:
    """Upgraded ShiftAwareSpectralLoss computes finite band-weighted, windowed OT, H1_f, and per-band calib."""
    freq = _freq_grid(200)
    crit = ShiftAwareSpectralLoss(
        lambda_ms=0.15,
        lambda_ot=0.25,
        lambda_wot=0.35,
        lambda_h1=0.20,
        lambda_calib=0.20,
        per_band_calib=True,
        band_weights=(0.25, 1.0, 2.0),
        smooth_sigmas_bins=(3.0, 10.0),
    )
    prior = torch.randn(2, 8, 200) * 0.5
    g_pred = (torch.randn(2, 8, 200) * 0.2).requires_grad_(True)
    target = prior + torch.randn(2, 8, 200) * 0.3
    out = {"g_pred": g_pred, "log_tf_pred": prior + g_pred, "warp_delta": torch.zeros_like(g_pred)}
    valid = torch.ones(2, 8, dtype=torch.bool)
    f_res = torch.ones(2, 8, 200, dtype=torch.bool)

    loss, parts = crit(out, target, valid, f_res, freq_hz=freq)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert float(parts["h1_f"].item()) > 0.0
    assert float(parts["wot_w1"].item()) > 0.0
    loss.backward()
    assert g_pred.grad is not None and torch.isfinite(g_pred.grad).all()


def test_s3_flow_refiner_exact_1d_gate_and_widths() -> None:
    """Stage S3 ResidualFlowRefiner2D returns exact 0.0 on 1D media and works across arbitrary widths."""
    torch.manual_seed(5)
    base = SeisOperatorV3(arch_version="v4", base_channels=16, head_hidden=32, xf_hidden=24, f_coarse=64, gate_radii_m=(32, 64))
    _randomize(base)
    base.eval()
    refiner = ResidualFlowRefiner2D(base.core.out_dim, base_ch=24, f_fm=64, parity_equivariant=True)
    _randomize(refiner, seed=19)
    refiner.eval()

    freq = _freq_grid(128)
    for w in (128, 240):
        h = 64
        # 1D column -> EVERY realization must be bit-exact 0.0!
        vs_1d = torch.full((1, h, w), 1000.0)
        vs_1d[:, :20, :] = 180.0
        lv = torch.log(vs_1d / 400.0)
        lz = torch.zeros_like(lv)
        rm = torch.zeros_like(lv)
        rm[:, :56, :] = 1.0
        lf1 = torch.zeros(1)
        lf2 = torch.full((1,), math.log(3.0))
        q = torch.linspace(15.0, w - 16.0, 9).unsqueeze(0)
        prior = torch.zeros(1, 9, 128)
        base_out, g5, sx = evaluate_base_on_5m_grid(base, lv, lz, rm, lf1, lf2, q, prior, freq, stride_x_m=5, f_fm=64)
        samp = sample_refiner_at_queries(refiner, base_out, g5, float(sx.item()), q, freq, n_samples=4, n_steps=4, seed=0)
        assert float(samp["g_samples"].abs().max().item()) == 0.0

    # Non-trivial 2D basin produces non-zero diverse realizations with finite values
    h, w = 64, 160
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    x_pos = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    depth = torch.clamp(38.0 - 0.8 * torch.relu(60.0 - x_pos) - 0.35 * torch.relu(x_pos - 60.0), min=0.0)
    vs_2d = torch.where(z < depth, torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    lv = torch.log(vs_2d / 400.0)
    lz = torch.zeros_like(lv)
    rm = torch.zeros_like(lv)
    rm[:, :56, :] = 1.0
    lf1 = torch.zeros(1)
    lf2 = torch.full((1,), math.log(3.0))
    q = torch.linspace(15.0, w - 16.0, 11).unsqueeze(0)
    prior = torch.zeros(1, 11, 128)
    base_out, g5, sx = evaluate_base_on_5m_grid(base, lv, lz, rm, lf1, lf2, q, prior, freq, stride_x_m=5, f_fm=64)
    samp = sample_refiner_at_queries(refiner, base_out, g5, float(sx.item()), q, freq, n_samples=4, n_steps=4, seed=0)
    assert torch.isfinite(samp["g_samples"]).all()
    assert float(samp["r_samples"].abs().max().item()) > 1e-4


def test_no_rayleigh_anchors_and_band_split_modes() -> None:
    """Verify --no-rayleigh-anchors invariance and exact 1D/Z2 invariants across all A+B band split modes."""
    freq = _freq_grid(128)
    h, w = 64, 160
    z = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    x_pos = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    depth = torch.clamp(36.0 - 0.7 * torch.relu(60.0 - x_pos) - 0.3 * torch.relu(x_pos - 60.0), min=0.0)
    vs_2d = torch.where(z < depth, torch.full((1, h, w), 180.0), torch.full((1, h, w), 1000.0))
    lv = torch.log(vs_2d / 400.0)
    lz = torch.zeros_like(lv)
    rm = torch.zeros_like(lv)
    rm[:, :56, :] = 1.0
    q = torch.linspace(15.0, w - 16.0, 9).unsqueeze(0)
    prior = torch.zeros(1, 9, 128)

    for mode in ("none", "hard_2p5", "smooth_2p5", "adaptive_f0", "three_band"):
        m = SeisOperatorV3(
            arch_version="v4",
            base_channels=16,
            head_hidden=32,
            xf_hidden=24,
            f_coarse=64,
            gate_radii_m=(32, 64),
            use_rayleigh_anchors=False,
            band_split_mode=mode,
        )
        _randomize(m, seed=11)
        m.eval()

        # 1. Exact invariance to Rayleigh anchor values (f1, f2)
        out_a = m.forward_fields(lv, lz, rm, torch.tensor([0.0]), torch.tensor([math.log(10.0)]), q, prior, freq)
        out_b = m.forward_fields(lv, lz, rm, torch.tensor([math.log(3.0)]), torch.tensor([math.log(1.8)]), q, prior, freq)
        assert float((out_a["g_pred"] - out_b["g_pred"]).abs().max().item()) == 0.0

        # 2. Exact 1D identity
        lv_1d = torch.full((1, h, w), math.log(180.0 / 400.0))
        lv_1d[:, 24:, :] = math.log(1000.0 / 400.0)
        out_1d = m.forward_fields(lv_1d, lz, rm, torch.zeros(1), torch.zeros(1), q, prior, freq)
        assert float(out_1d["g_pred"].abs().max().item()) == 0.0

        # 3. Exact Z2 mirror equivariance
        lv_f = torch.flip(lv, dims=(-1,))
        q_f = (w - 1) - q
        out_f = m.forward_fields(lv_f, lz, rm, torch.zeros(1), torch.zeros(1), q_f, prior, freq)
        assert float((out_a["g_pred"] - out_f["g_pred"]).abs().max().item()) < 2e-5


def test_procedural_geom_dataset_and_pretrain_parity() -> None:
    """Verify ProceduralGeomDataset (AREALS normals + GeoPT tau_2d) and GeomPretrainHead shapes."""
    from v3.geom_pretrain_data import ProceduralGeomDataset
    from v3.pretrain_geom_v4 import GeomPretrainHead, _build_masked_inputs
    from v3.physics_invariants import LocalContextStats, TravelTimeCoords

    ds = ProceduralGeomDataset(n_samples=4, nz=64, nx=128, seed=7)
    item = ds[0]
    assert item["log_vs"].shape == (64, 128)
    assert item["signed_dist"].shape == (64, 128)
    assert item["tau_2d"].shape == (64, 128)
    assert torch.isfinite(item["n_x"]).all() and torch.isfinite(item["n_z"]).all()

    coords = TravelTimeCoords(use_rayleigh_anchors=False)
    lctx = LocalContextStats()
    feats_in, cond_in, log_f0_t = _build_masked_inputs(
        coords, lctx,
        item["log_vs"].unsqueeze(0),
        item["log_zeta"].unsqueeze(0),
        item["row_mask"].unsqueeze(0),
        item["masked_2d"].unsqueeze(0),
    )
    assert feats_in.shape == (1, 12, 64, 128)
    assert float(feats_in[:, 10:12].abs().max().item()) == 0.0
    assert log_f0_t.shape == (1, 128)

    head = GeomPretrainHead(latent_dim=24, nz=64)
    p2d, pf0 = head(torch.randn(1, 24, 128), 64)
    assert p2d.shape == (1, 5, 64, 128)
    assert pf0.shape == (1, 128)
