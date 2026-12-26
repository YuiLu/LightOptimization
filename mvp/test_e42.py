"""Unit & archive-consistency tests for E42-O Material-Free Proxy, Solver, and Defect-GN."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'mvp'))

from e42_proxy import (
    N_RAMP, RAMP_KNOTS, SmoothVisibility, eval_matfree_brdf, fit_per_pixel_matfree,
    ramp_basis, stylized_point_response_exact,
)
from e42_solver import asym_huber_censored_log_loss, make_censored_target, solve_projected_bb_asym_huber


def test_ramp_basis_nonnegative_and_zero_anchored():
    mu = torch.linspace(0.0, 1.0, 21)[None, :]
    phi = ramp_basis(mu, 0.03)
    assert phi.shape == (1, 21, N_RAMP)
    assert float(phi.min()) >= 0.0
    assert float(phi[0, 0].abs().max()) == 0.0  # back-facing lights strictly 0


def test_matfree_brdf_fits_stylized_toon_zero_ringing():
    rng = np.random.default_rng(123)
    m, q = 32, 256
    ng = torch.from_numpy(rng.normal(size=(m, 3)).astype(np.float32))
    ng = ng / ng.norm(dim=-1, keepdim=True)
    wo = ng.clone()  # front-facing + tilted mix
    wo[:16] = torch.from_numpy(rng.normal(size=(16, 3)).astype(np.float32))
    wo = wo / wo.norm(dim=-1, keepdim=True)
    om = torch.from_numpy(rng.normal(size=(m, q, 3)).astype(np.float32))
    om = om / om.norm(dim=-1, keepdim=True)
    bcol = torch.from_numpy(rng.uniform(0.4, 0.9, size=(m, 3)).astype(np.float32))
    y = stylized_point_response_exact(om, wo, ng, bcol)

    mf = fit_per_pixel_matfree(om, y, ng, wo, refine_steps=25, chunk=32)
    pred = eval_matfree_brdf(om, wo, mf['ns'], mf['w_lin'], mf['w_ramp'], mf['tau_r'],
                             mf['cs'], mf['alp'], mf['cg'], mf['ug'], mf['kap'], knots=mf['knots'])
    assert float(pred.min()) >= 0.0
    rel = float((pred - y).square().sum().sqrt() / y.square().sum().sqrt())
    assert rel < 0.12, f'Stylized fit rel-L2 too high: {rel}'


def test_asym_huber_c2_gradient_matches_finite_diff():
    pred = torch.tensor([[0.05, 0.5, 2.0]], dtype=torch.float32, requires_grad=True)
    lt = torch.tensor([[0.6, 0.4, 0.8]], dtype=torch.float32)
    un = torch.tensor([[True, True, False]])
    dn = torch.tensor([[0.04, 0.12, 0.25]])
    loss = asym_huber_censored_log_loss(pred, lt, un, tau=0.1, delta_pos=0.25, delta_neg=dn)
    loss.backward()
    g_auto = pred.grad.clone()
    eps = 1e-4
    g_fd = torch.zeros_like(pred)
    for c in range(3):
        p1 = pred.detach().clone(); p1[0, c] += eps
        p2 = pred.detach().clone(); p2[0, c] -= eps
        l1 = asym_huber_censored_log_loss(p1, lt, un, tau=0.1, delta_pos=0.25, delta_neg=dn)
        l2 = asym_huber_censored_log_loss(p2, lt, un, tau=0.1, delta_pos=0.25, delta_neg=dn)
        g_fd[0, c] = (l1 - l2) / (2 * eps)
    assert torch.allclose(g_auto, g_fd, atol=2e-3, rtol=2e-2), f'grad mismatch: {g_auto} vs {g_fd}'


def test_projected_bb_convex_deconvolution_recovers_sparse_weights():
    torch.manual_seed(0)
    c_mat = torch.rand((20, 600), dtype=torch.float32) * 0.5
    d_vec = torch.full((600,), 0.01, dtype=torch.float32)
    w_true = torch.zeros((20,), dtype=torch.float32)
    w_true[[3, 11, 17]] = torch.tensor([1.2, 2.5, 0.8])
    y_lin = d_vec + w_true @ c_mat
    lt = torch.log1p(y_lin / 0.1)
    un = torch.ones_like(lt, dtype=torch.bool)
    w_est, _ = solve_projected_bb_asym_huber(c_mat, d_vec, lt, un, torch.full((20,), 1e-5), torch.full((20,), 0.1), iters=120)
    assert float((w_est - w_true).abs().max()) < 0.05


def test_smooth_visibility_nonzero_radial_gradient():
    cubes = torch.full((1, 6, 8, 8), 2.0, dtype=torch.float32)
    sv = SmoothVisibility(cubes, nearest=8)
    u = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32)
    dist = torch.tensor([[2.02]], dtype=torch.float32, requires_grad=True)
    v = sv(u, dist, sigma_deg=4.0, tau_r=0.05)
    v.backward()
    assert float(dist.grad) < -1.0, f'Expected strong negative dV/dd across occluder, got {dist.grad}'


def test_e42_archive_hashes_and_gates():
    arch = ROOT / 'docs/blackbox-e42-o'
    if not arch.exists():
        return
    gates = json.loads((arch / 'gates.json').read_text())
    assert len(gates) == 5
    for k, g in gates.items():
        assert g['all_e40_gates_passed'], f'Gate failed for {k}: {g}'
        assert g['severe_regressions'] == 0
    for line in (arch / 'hashes.txt').read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split('  ', 1)
        actual = hashlib.sha256((arch / rel).read_bytes()).hexdigest()
        assert actual == digest, f'Hash mismatch for {rel}'


if __name__ == '__main__':
    test_ramp_basis_nonnegative_and_zero_anchored()
    test_matfree_brdf_fits_stylized_toon_zero_ringing()
    test_asym_huber_c2_gradient_matches_finite_diff()
    test_projected_bb_convex_deconvolution_recovers_sparse_weights()
    test_smooth_visibility_nonzero_radial_gradient()
    test_e42_archive_hashes_and_gates()
    print('ALL E42-O TESTS PASSED!')
