"""Kinematic (mechanics) model of an N-tube concentric tube robot.

Implements Sec. II of Khadem et al., "Autonomous Steering of Concentric Tube
Robots via Nonlinear Model Predictive Control", IEEE T-RO 36(5), 2020:

    r1'  = R1 e3                                                   (1a)
    R1'  = R1 hat(u1)                                              (1b)
    u_xy = (sum_j K^j)^-1 sum_j Rz(alpha^j) K^j U^j     (n = 1, 2)  (1c)
    u3i' = (E^i I^i / G^i J^i) (u1^i U2^i - u2^i U1^i)               (1d)
    alpha^i' = u3^i - u3^1                                          (1e)

with base boundary conditions

    r1(0) = 0,  R1(0) = Rz(theta1 - phi1 u3^1(0))                   (2a, 2b)
    alpha^i(0) = theta^i - phi^i u3^i(0)                            (2c)

and the distal boundary condition u3^i(l^i + phi^i) = U3^i = 0 (2d).

Here alpha^i is the twist of tube i *relative to tube 1*, so (2c) is applied as
the difference of the absolute base angles of tube i and tube 1.

Conventions
-----------
* Arc length s = 0 is the entry point (template). Tubes are straight for s < 0.
* Joint vector q = [phi_1..phi_N, theta_1..theta_N]: phi_i is the (signed) base
  position of tube i along z in metres (negative = behind the entry point) and
  theta_i its base rotation in radians. Tube 1 is the innermost tube.
* psi = [u3^1(0) .. u3^N(0)] are the torsional curvatures at the entry point.
  Given q and psi, the model is an initial value problem (IVP). Solving for the
  psi that satisfies (2d) turns it into the boundary value problem (BVP).

All functions are vectorised over a leading batch dimension so that the finite
difference Jacobians used by the controllers cost one integration pass.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Tube:
    """Physical parameters of one precurved tube (SI units)."""

    length: float  # overall length l^i [m]
    curved_length: float  # length of the precurved distal section [m]
    inner_radius: float  # [m]
    outer_radius: float  # [m]
    E: float  # Young's modulus [Pa]
    G: float  # shear modulus [Pa]
    U: float  # precurvature about the tube's local x axis [1/m]

    @property
    def I(self) -> float:  # second moment of area
        return np.pi * (self.outer_radius**4 - self.inner_radius**4) / 4.0

    @property
    def J(self) -> float:  # polar moment of area
        return 2.0 * self.I


def paper_tubes() -> list[Tube]:
    """The three-tube robot of Table I (identified parameters).

    Lengths 431/330/174 mm are the overall tube lengths and 103/113/134 mm the
    precurved distal sections, consistent with the base positions in Fig. 6
    (approx. -300/-200/-50 mm) and the tip positions in Figs. 5 and 9.
    """
    return [
        Tube(431e-3, 103e-3, 0.35e-3, 0.55e-3, 10.25e9, 18.79e9, 21.3),
        Tube(330e-3, 113e-3, 0.70e-3, 0.90e-3, 68.60e9, 11.53e9, 13.1),
        Tube(174e-3, 134e-3, 1.00e-3, 1.20e-3, 16.96e9, 14.25e9, 3.5),
    ]


def perturb_tubes(tubes: list[Tube], dE: np.ndarray, dG: np.ndarray) -> list[Tube]:
    """Scale E and G of each tube by (1 + dE_i), (1 + dG_i)."""
    return [replace(t, E=t.E * (1 + e), G=t.G * (1 + g)) for t, e, g in zip(tubes, dE, dG)]


class CTRModel:
    """IVP / BVP solver of the CTR mechanics model of eq. (1)-(2)."""

    def __init__(self, tubes: list[Tube], steps_per_segment: int = 20):
        self.tubes = list(tubes)
        self.N = len(tubes)
        self.L = np.array([t.length for t in tubes])
        self.Lc = np.array([t.curved_length for t in tubes])
        self.EI = np.array([t.E * t.I for t in tubes])
        self.GJ = np.array([t.G * t.J for t in tubes])
        self.U = np.array([t.U for t in tubes])
        self.M = int(steps_per_segment)

    # ------------------------------------------------------------------ IVP
    def _rhs(self, y, EI, ratio, Ux, present):
        N = self.N
        B = y.shape[0]
        u3 = y[:, 0:N]
        al = y[:, N:2 * N]
        R = y[:, 2 * N + 3:].reshape(B, 3, 3)
        c, s = np.cos(al), np.sin(al)
        sEI = EI.sum(axis=1)
        # (1c): bending curvature of tube 1 in its own frame, Rz(alpha) [U,0,0] = U [c, s, 0]
        ux = (EI * c * Ux).sum(axis=1) / sEI
        uy = (EI * s * Ux).sum(axis=1) / sEI
        # curvature of tube j in its own frame: Rz(alpha_j)^T [ux, uy]
        ujy = -s * ux[:, None] + c * uy[:, None]
        # (1d) with U2 = 0: u3' = (EI/GJ) (u1 U2 - u2 U1) = -(EI/GJ) u2 U1
        du3 = -ratio * ujy * Ux
        # (1e)
        dal = (u3 - u3[:, :1]) * present
        # (1a), (1b)
        dr = R[:, :, 2]
        w = u3[:, 0]
        H = np.zeros((B, 3, 3))
        H[:, 0, 1], H[:, 0, 2] = -w, uy
        H[:, 1, 0], H[:, 1, 2] = w, -ux
        H[:, 2, 0], H[:, 2, 1] = -uy, ux
        dR = R @ H
        return np.concatenate([du3, dal, dr, dR.reshape(B, 9)], axis=1)

    def integrate(self, q, psi, backbone: bool = False):
        """Solve eq. (1) as an IVP.

        Parameters
        ----------
        q : (B, 2N) or (2N,) joint values [phi, theta].
        psi : (B, N) or (N,) torsional curvatures at the entry point.
        backbone : also return the sampled backbone (only sensible for B small).

        Returns
        -------
        tip : (B, 3) tip position of tube 1 [m].
        u3_end : (B, N) torsion u3^i at the distal end of each tube (the
                 left-hand side of (2d)).
        pts : list of (B, 3) backbone samples, if ``backbone``.
        """
        q = np.atleast_2d(np.asarray(q, dtype=float))
        psi = np.atleast_2d(np.asarray(psi, dtype=float))
        B, N = q.shape[0], self.N
        if psi.shape[0] != B:
            psi = np.broadcast_to(psi, (B, N))
        phi, theta = q[:, :N], q[:, N:]
        tip = self.L + phi  # distal end of each tube, measured from s = 0
        bend = tip - self.Lc  # start of each precurved section
        end = tip[:, :1]
        # transition points (Fig. 2): curvature starts and tube ends, clipped to [0, l1 + phi1]
        pts = np.concatenate(
            [np.zeros((B, 1)), np.clip(bend, 0.0, end), np.clip(tip[:, 1:], 0.0, end), end], axis=1
        )
        pts.sort(axis=1)

        # base boundary conditions (2b), (2c): absolute twist angle at s = 0
        ang0 = theta - phi * psi
        y = np.zeros((B, 2 * N + 12))
        y[:, 0:N] = psi
        y[:, N:2 * N] = ang0 - ang0[:, :1]
        c, s = np.cos(ang0[:, 0]), np.sin(ang0[:, 0])
        R0 = np.zeros((B, 3, 3))
        R0[:, 0, 0], R0[:, 0, 1] = c, -s
        R0[:, 1, 0], R0[:, 1, 1] = s, c
        R0[:, 2, 2] = 1.0
        y[:, 2 * N + 3:] = R0.reshape(B, 9)

        ratio_all = self.EI / self.GJ
        samples = [y[:, 2 * N:2 * N + 3].copy()] if backbone else None
        for k in range(pts.shape[1] - 1):
            a, b = pts[:, k], pts[:, k + 1]
            mid = 0.5 * (a + b)
            present = mid[:, None] < tip
            present[:, 0] = True
            curved = mid[:, None] >= bend
            EI = self.EI * present
            ratio = ratio_all * present
            Ux = self.U * (curved & present)
            pres_f = present.astype(float)
            h = ((b - a) / self.M)[:, None]
            for _ in range(self.M):  # classical RK4, fixed number of steps per segment
                k1 = self._rhs(y, EI, ratio, Ux, pres_f)
                k2 = self._rhs(y + 0.5 * h * k1, EI, ratio, Ux, pres_f)
                k3 = self._rhs(y + 0.5 * h * k2, EI, ratio, Ux, pres_f)
                k4 = self._rhs(y + h * k3, EI, ratio, Ux, pres_f)
                y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                if backbone:
                    samples.append(y[:, 2 * N:2 * N + 3].copy())
        tip_pos = y[:, 2 * N:2 * N + 3]
        u3_end = y[:, 0:N]  # u3^i is frozen once tube i has ended, so this is u3^i(l^i + phi^i)
        if backbone:
            return tip_pos, u3_end, np.stack(samples, axis=1)
        return tip_pos, u3_end

    # ------------------------------------------------------------------ BVP
    def solve_bvp(self, q, psi0=None, tol: float = 1e-9, max_iter: int = 30, h: float = 1e-6):
        """Shooting: find psi such that u3^i(l^i + phi^i) = 0 for every tube (2d).

        Vectorised over a batch of configurations. Returns (tip, psi, converged).
        """
        q = np.atleast_2d(np.asarray(q, dtype=float))
        B, N = q.shape[0], self.N
        psi = np.zeros((B, N)) if psi0 is None else np.array(np.broadcast_to(psi0, (B, N)), dtype=float)
        eye = np.eye(N) * h
        qq = np.repeat(q, N + 1, axis=0)
        converged = np.zeros(B, dtype=bool)
        for _ in range(max_iter):
            batch = (psi[:, None, :] + np.vstack([np.zeros(N), eye])[None]).reshape(B * (N + 1), N)
            _, u3e = self.integrate(qq, batch)
            u3e = u3e.reshape(B, N + 1, N)
            res = u3e[:, 0, :]
            converged = np.max(np.abs(res), axis=1) < tol
            if converged.all():
                break
            Jac = np.transpose((u3e[:, 1:, :] - res[:, None, :]) / h, (0, 2, 1))  # (B, N, N)
            step = np.linalg.solve(Jac, -res[..., None])[..., 0]
            step[converged] = 0.0
            # limit the Newton step to keep the iteration on the current (path-dependent) branch
            scale = np.minimum(1.0, 5.0 / np.maximum(np.max(np.abs(step), axis=1), 1e-12))
            psi = psi + scale[:, None] * step
        tip, _ = self.integrate(q, psi)
        return tip, psi, converged

    def forward(self, q, psi0=None):
        """Tip position and entry torsion for one configuration (BVP solution)."""
        tip, psi, ok = self.solve_bvp(q, psi0)
        return tip[0], psi[0], bool(ok[0])

    def backbone(self, q, psi):
        _, _, pts = self.integrate(q, psi, backbone=True)
        return pts[0]
