"""Jacobian-based controllers used for comparison in Sec. IV, eq. (19).

    dq_d/dt = J^+ [dx_d/dt + Kp (x_d - x)]

with J^+ the pseudo-inverse (Jacobian-based control) or the damped
least-squares inverse (J^T J + Lambda^2 I)^-1 J^T. Paper values: Kp = 2 I,
Lambda = 0.45. Positions are in mm and translations in mm, rotations in rad.
Neither controller knows about joint limits.
"""
from __future__ import annotations

import numpy as np

from .model import CTRModel


class JacobianController:
    def __init__(self, model: CTRModel, kp: float = 2.0, damping: float | None = None, dt: float = 0.15):
        self.model, self.kp, self.damping, self.dt = model, kp, damping, dt
        N = model.N
        self.scale = np.concatenate([np.full(N, 1e3), np.ones(N)])
        self.h = np.concatenate([np.full(N, 1e-3), np.full(N, 1e-4)])  # FD step, scaled units

    def jacobian(self, q, psi):
        """Tip Jacobian of the nominal model (BVP solution), mm per (mm | rad)."""
        n = q.size
        Q = np.tile(q, (n + 1, 1)) + np.vstack([np.zeros(n), np.diag(self.h / self.scale)])
        tip, psis, _ = self.model.solve_bvp(Q, psi)
        Jac = 1e3 * (tip[1:] - tip[0]).T / self.h
        return Jac, psis[0]

    def step(self, q, psi, x_meas_mm, x_des_mm, xdot_des_mm):
        Jac, psi = self.jacobian(q, psi)
        v = xdot_des_mm + self.kp * (x_des_mm - x_meas_mm)
        if self.damping is None:
            qdot = np.linalg.pinv(Jac) @ v
        else:
            lam2 = self.damping**2
            qdot = np.linalg.solve(Jac.T @ Jac + lam2 * np.eye(Jac.shape[1]), Jac.T @ v)
        return q + self.dt * qdot / self.scale, psi
