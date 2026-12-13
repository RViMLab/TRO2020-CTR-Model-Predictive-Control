"""Sanity checks of the CTR model against closed-form cases. Run: python -m pytest tests"""
import numpy as np

from ctr import CTRModel, MPCConfig, NMPC, Tube, paper_tubes


def test_straight_tube_is_straight():
    m = CTRModel([Tube(0.3, 0.1, 0.4e-3, 0.5e-3, 60e9, 23e9, 0.0)])
    tip, u3e = m.integrate([-0.2, 0.3], [0.0])
    assert np.allclose(tip[0], [0, 0, 0.1], atol=1e-12)


def test_single_curved_tube_is_circular_arc():
    k, Lc, phi = 10.0, 0.08, -0.15
    m = CTRModel([Tube(0.3, Lc, 0.4e-3, 0.5e-3, 60e9, 23e9, k)])
    tip, _ = m.integrate([phi, 0.0], [0.0])
    straight = 0.3 + phi - Lc
    a = k * Lc  # bending about local x: r = (0, (cos a - 1)/k, sin a / k)
    expected = [0.0, (np.cos(a) - 1) / k, straight + np.sin(a) / k]
    assert np.allclose(tip[0], expected, atol=1e-8)


def test_base_rotation_rotates_shape():
    m = CTRModel([Tube(0.3, 0.08, 0.4e-3, 0.5e-3, 60e9, 23e9, 10.0)])
    t0, _ = m.integrate([-0.15, 0.0], [0.0])
    t1, _ = m.integrate([-0.15, np.pi / 2], [0.0])
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert np.allclose(t1[0], Rz @ t0[0], atol=1e-10)


def test_bvp_satisfies_distal_boundary_condition():
    m = CTRModel(paper_tubes())
    q = np.array([-0.2858, -0.2025, -0.0945, 0.3, 1.2, -0.4])
    tip, psi, ok = m.solve_bvp(q)
    assert ok[0]
    _, u3e = m.integrate(q, psi)
    assert np.max(np.abs(u3e)) < 1e-8


def test_aligned_tubes_have_no_torsion():
    # with all precurvatures aligned there is no torsional moment: psi = 0 solves the BVP
    m = CTRModel(paper_tubes())
    q = np.array([-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0])
    _, u3e = m.integrate(q, np.zeros(3))
    assert np.max(np.abs(u3e)) < 1e-12


def test_mpc_reaches_a_nearby_point():
    model = CTRModel(paper_tubes())
    q = np.array([-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0])
    x, psi, _ = model.forward(q)
    target = 1e3 * x + np.array([1.0, 1.0, 0.5])
    mpc = NMPC(model, MPCConfig())
    for _ in range(8):
        q, _, info = mpc.solve(q, psi, 1e3 * x, 1e3 * x, np.tile(target, (5, 1)))
        x, psi, _ = model.forward(q, psi)
    assert np.linalg.norm(1e3 * x - target) < 0.2
    assert info["ineq_min"] > -1e-6
