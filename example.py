"""Minimal example: steer the Table I robot along a short line with the MPC."""
import numpy as np

from ctr import CTRModel, MPCConfig, NMPC, paper_tubes

model = CTRModel(paper_tubes())
mpc = NMPC(model, MPCConfig(horizon=5, dt=0.15))

q = np.array([-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0])  # [phi_1..3 (m), theta_1..3 (rad)]
x, psi, _ = model.forward(q)
x0 = 1e3 * x
desired = lambda t: x0 + np.array([-4.0, 10.0, 4.0]) * min(t / 5.0, 1.0)  # mm

for k in range(40):
    t = k * mpc.cfg.dt
    xd = np.array([desired(t + mpc.cfg.dt * (j + 1)) for j in range(mpc.cfg.horizon)])
    q, _, info = mpc.solve(q, psi, 1e3 * x, 1e3 * x, xd)
    x, psi, _ = model.forward(q, psi)
    print(f"t={t + mpc.cfg.dt:5.2f}s  error {np.linalg.norm(1e3 * x - desired(t + mpc.cfg.dt)):.3f} mm  "
          f"newton {info['iterations']:2d}  |u3(l)| {info['eq_max']:.1e} 1/m")
