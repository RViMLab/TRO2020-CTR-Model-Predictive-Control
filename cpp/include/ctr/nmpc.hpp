// Nonlinear MPC of Sec. III (Algorithms 1-3), C++ port of ctr/mpc.py.
#pragma once

#include <vector>

#include "ctr/linalg.hpp"
#include "ctr/model.hpp"

namespace ctr {

struct MPCConfig {
    int horizon = 5;        // K
    double dt = 0.15;       // sampling time [s]
    double mu0 = 0.1;       // perturbation parameter
    double sigma1 = 0.1;    // Hessian damping in (18)
    double sigma2 = 0.1;    // equality-constraint damping in (18)
    double tol = 1e-7;      // termination on ||kappa||_inf (C)
    double eps_mu = 0.2;    // mu <- eps_mu * mu
    int max_newton = 25;    // Newton iterations per sample
    double base_gap = 5e-3; // eps in (14b) [m]
    double tip_gap = 1e-3;  // tube ordering margin [m]
    double phi_max = 0.40;  // [m]
    double v_max = 10e-3;   // translation speed limit [m/s]
    double w_max = 1.0;     // rotation speed limit [rad/s]
};

struct MPCInfo {
    int iterations = 0;
    double kkt = 0.0;
    double cost = 0.0;
    double eq_max = 0.0;    // max |u3^i(l^i + phi^i)| over the horizon [1/m]
    double ineq_min = 0.0;  // min I(z)
};

class NMPC {
public:
    NMPC(const Model& model, MPCConfig cfg = {});

    // One MPC step. q_prev: applied joints (2N, SI). psi_prev: nominal-model entry torsion
    // at q_prev. x_meas_mm / x_model_mm: measured tip and nominal-model tip at q_prev [mm].
    // x_des_mm: K x 3 desired tips at t1..tK [mm]. Writes the next joints into q_out and
    // the matching entry torsion into psi_out.
    MPCInfo solve(const Vec& q_prev, const Vec& psi_prev, const double* x_meas_mm, const double* x_model_mm,
                  const std::vector<Point>& x_des_mm, Vec& q_out, Vec& psi_out);

    void reset() { z_.clear(); }
    const MPCConfig& config() const { return cfg_; }

private:
    const Model& model_;
    MPCConfig cfg_;
    int N_, nv_;
    Vec scale_, fd_;
    Vec z_;  // warm start

    struct Eval {
        std::vector<Point> x;  // predicted tips [mm]
        Vec E, I;
        double F = 0.0;
        Vec gF;
        Mat H, GE;
    };
    void build_inequalities(const Vec& q_prev, Mat& A, Vec& b) const;
    Eval evaluate(const Vec& z, const double* offset, const std::vector<Point>& xd, const Mat& A, const Vec& b,
                  bool jac) const;
};

}  // namespace ctr
