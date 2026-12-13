// Jacobian-based and damped least-squares controllers of eq. (19), C++ port of ctr/baselines.py.
#pragma once

#include "ctr/linalg.hpp"
#include "ctr/model.hpp"

namespace ctr {

class JacobianController {
public:
    // damping < 0: pseudo-inverse (Jacobian-based); otherwise damped least squares with Lambda = damping.
    JacobianController(const Model& model, double kp = 2.0, double damping = -1.0, double dt = 0.15)
        : model_(model), kp_(kp), damping_(damping), dt_(dt) {}

    // Updates q (SI) and psi (warm start of the nominal BVP) in place.
    void step(Vec& q, Vec& psi, const double* x_meas_mm, const double* x_des_mm, const double* xdot_des_mm) const {
        const int n = 2 * model_.N;
        auto scale = [&](int j) { return j < model_.N ? 1e3 : 1.0; };  // mm, rad
        auto hstep = [&](int j) { return j < model_.N ? 1e-3 : 1e-4; };
        double tip0[3], tip[3];
        model_.solve_bvp(q.data(), psi.data(), tip0);
        Mat J(3, n);
        for (int j = 0; j < n; ++j) {
            Vec q2 = q, p2 = psi;
            q2[j] += hstep(j) / scale(j);
            model_.solve_bvp(q2.data(), p2.data(), tip);
            for (int i = 0; i < 3; ++i) J(i, j) = 1e3 * (tip[i] - tip0[i]) / hstep(j);
        }
        Vec v(3);
        for (int i = 0; i < 3; ++i) v[i] = xdot_des_mm[i] + kp_ * (x_des_mm[i] - x_meas_mm[i]);
        Vec qdot;
        if (damping_ < 0.0) {  // J^+ = J^T (J J^T)^-1
            Mat JJt(3, 3);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    double s = 0.0;
                    for (int j = 0; j < n; ++j) s += J(a, j) * J(b, j);
                    JJt(a, b) = s;
                }
            Vec w = v;
            solve(JJt, w);
            qdot = mulT(J, w);
        } else {  // (J^T J + Lambda^2 I)^-1 J^T v
            Mat M(n, n);
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b) {
                    double s = 0.0;
                    for (int i = 0; i < 3; ++i) s += J(i, a) * J(i, b);
                    M(a, b) = s + (a == b ? damping_ * damping_ : 0.0);
                }
            qdot = mulT(J, v);
            solve(M, qdot);
        }
        for (int j = 0; j < n; ++j) q[j] += dt_ * qdot[j] / scale(j);
    }

private:
    const Model& model_;
    double kp_, damping_, dt_;
};

}  // namespace ctr
