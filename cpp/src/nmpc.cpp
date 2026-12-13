#include "ctr/nmpc.hpp"

#include <algorithm>
#include <cmath>

namespace ctr {

namespace {
double max_step(const Vec& v, const Vec& dv, double tau = 0.995) {
    double t = 1.0;
    for (std::size_t i = 0; i < v.size(); ++i)
        if (dv[i] < 0.0) t = std::min(t, -tau * v[i] / dv[i]);
    return t;
}
}  // namespace

NMPC::NMPC(const Model& model, MPCConfig cfg) : model_(model), cfg_(cfg), N_(model.N), nv_(3 * model.N) {
    // scaled variables: translations in mm, rotations in rad, psi in 1/m
    for (int i = 0; i < N_; ++i) scale_.push_back(1e3), fd_.push_back(1e-4);
    for (int i = 0; i < N_; ++i) scale_.push_back(1.0), fd_.push_back(1e-6);
    for (int i = 0; i < N_; ++i) scale_.push_back(1.0), fd_.push_back(1e-5);
}

void NMPC::build_inequalities(const Vec& q_prev, Mat& A, Vec& b) const {
    const int K = cfg_.horizon, N = N_, nv = nv_;
    const double gap = cfg_.base_gap * 1e3, tgap = cfg_.tip_gap * 1e3, phimax = cfg_.phi_max * 1e3;
    std::vector<Vec> rows;
    Vec rhs;
    auto row = [&](std::vector<std::pair<int, double>> coeffs, double c) {
        Vec a(K * nv, 0.0);
        for (auto& [idx, v] : coeffs) a[idx] += v;
        rows.push_back(a);
        rhs.push_back(c);
    };
    for (int k = 0; k < K; ++k) {
        const int o = k * nv;
        row({{o + N - 1, -1.0}}, -gap);                                     // -phi^N - eps >= 0
        for (int i = 0; i + 1 < N; ++i) row({{o + i, -1.0}, {o + i + 1, 1.0}}, -gap);  // bases
        row({{o, 1.0}}, phimax);                                            // phi^1 + phi_max >= 0
        for (int i = 0; i + 1 < N; ++i)                                     // tube ordering
            row({{o + i, 1.0}, {o + i + 1, -1.0}}, 1e3 * (model_.L[i] - model_.L[i + 1]) - tgap);
        for (int j = 0; j < 2 * N; ++j) {                                   // rate limits
            const double dmax = j < N ? cfg_.v_max * 1e3 * cfg_.dt : cfg_.w_max * cfg_.dt;
            if (k == 0) {
                const double qp = q_prev[j] * scale_[j];
                row({{o + j, -1.0}}, dmax + qp);
                row({{o + j, 1.0}}, dmax - qp);
            } else {
                row({{o + j, -1.0}, {o - nv + j, 1.0}}, dmax);
                row({{o + j, 1.0}, {o - nv + j, -1.0}}, dmax);
            }
        }
    }
    A = Mat(static_cast<int>(rows.size()), K * nv);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j) A(i, j) = rows[i][j];
    b = rhs;
}

NMPC::Eval NMPC::evaluate(const Vec& z, const double* offset, const std::vector<Point>& xd, const Mat& A,
                          const Vec& b, bool jac) const {
    const int K = cfg_.horizon, N = N_, nv = nv_, nz = K * nv, ne = K * N;
    Eval ev;
    ev.x.resize(K);
    ev.E.assign(ne, 0.0);
    if (jac) {
        ev.gF.assign(nz, 0.0);
        ev.H = Mat(nz, nz);
        ev.GE = Mat(ne, nz);
    }
    double qs[2 * NMAX], ps[NMAX], tip[3], u3e[NMAX], tip2[3], u3e2[NMAX];
    double Jx[3][3 * NMAX];
    for (int k = 0; k < K; ++k) {
        const double* zk = z.data() + k * nv;
        for (int i = 0; i < 2 * N; ++i) qs[i] = zk[i] / scale_[i];
        for (int i = 0; i < N; ++i) ps[i] = zk[2 * N + i];
        model_.integrate(qs, ps, tip, u3e);
        double e[3];
        for (int i = 0; i < 3; ++i) {
            ev.x[k][i] = 1e3 * tip[i] + offset[i];
            e[i] = ev.x[k][i] - xd[k][i];
            ev.F += e[i] * e[i];  // W = I
        }
        for (int i = 0; i < N; ++i) ev.E[k * N + i] = u3e[i];  // U3 = 0
        if (!jac) continue;
        for (int v = 0; v < nv; ++v) {
            double q2[2 * NMAX], p2[NMAX];
            std::copy(qs, qs + 2 * N, q2);
            std::copy(ps, ps + N, p2);
            if (v < 2 * N) q2[v] += fd_[v] / scale_[v];
            else p2[v - 2 * N] += fd_[v];
            model_.integrate(q2, p2, tip2, u3e2);
            for (int i = 0; i < 3; ++i) Jx[i][v] = 1e3 * (tip2[i] - tip[i]) / fd_[v];
            for (int i = 0; i < N; ++i) ev.GE(k * N + i, k * nv + v) = (u3e2[i] - u3e[i]) / fd_[v];
        }
        for (int a = 0; a < nv; ++a) {
            double g = 0.0;
            for (int i = 0; i < 3; ++i) g += Jx[i][a] * e[i];
            ev.gF[k * nv + a] = 2.0 * g;
            for (int c = 0; c < nv; ++c) {
                double h = 0.0;
                for (int i = 0; i < 3; ++i) h += Jx[i][a] * Jx[i][c];
                ev.H(k * nv + a, k * nv + c) = 2.0 * h;  // Gauss-Newton
            }
        }
    }
    ev.I = mul(A, z);
    for (std::size_t i = 0; i < ev.I.size(); ++i) ev.I[i] += b[i];
    return ev;
}

MPCInfo NMPC::solve(const Vec& q_prev, const Vec& psi_prev, const double* x_meas_mm, const double* x_model_mm,
                    const std::vector<Point>& x_des_mm, Vec& q_out, Vec& psi_out) {
    const int K = cfg_.horizon, N = N_, nv = nv_, nz = K * nv, ne = K * N;
    double offset[3];
    for (int i = 0; i < 3; ++i) offset[i] = x_meas_mm[i] - x_model_mm[i];  // x_p(t0) = x(t0)
    Mat A;
    Vec b;
    build_inequalities(q_prev, A, b);
    const int m = A.rows;

    Vec z(nz);
    if (static_cast<int>(z_.size()) != nz) {
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < 2 * N; ++i) z[k * nv + i] = q_prev[i] * scale_[i];
            for (int i = 0; i < N; ++i) z[k * nv + 2 * N + i] = psi_prev[i];
        }
    } else {  // shift previous solution
        for (int k = 0; k < K; ++k) {
            const int src = std::min(k + 1, K - 1);
            for (int i = 0; i < nv; ++i) z[k * nv + i] = z_[src * nv + i];
        }
    }

    auto kkt = [&](const Eval& ev, double mu, const Vec& gam, const Vec& lam1, const Vec& lam2) {  // (17)
        Vec kap(nz + m + ne + m);
        Vec g1 = mulT(ev.GE, lam1), g2 = mulT(A, lam2);
        for (int i = 0; i < nz; ++i) kap[i] = ev.gF[i] - g1[i] - g2[i];
        for (int i = 0; i < m; ++i) kap[nz + i] = lam2[i] - mu / gam[i];
        for (int i = 0; i < ne; ++i) kap[nz + m + i] = ev.E[i];
        for (int i = 0; i < m; ++i) kap[nz + m + ne + i] = ev.I[i] - gam[i];
        return kap;
    };
    auto merit = [&](const Eval& ev, double mu, const Vec& gam, double rho) {
        double s = ev.F, pen = 0.0, lg = 0.0;
        for (double e : ev.E) pen += std::abs(e);
        for (int i = 0; i < m; ++i) pen += std::abs(ev.I[i] - gam[i]), lg += std::log(gam[i]);
        return s + rho * pen - mu * lg;
    };

    // Algorithm 3, steps 1-2
    double mu = cfg_.mu0;
    Eval ev = evaluate(z, offset, x_des_mm, A, b, true);
    Vec gam(m), lam2(m), lam1(ne, 0.0);
    for (int i = 0; i < m; ++i) gam[i] = std::max(ev.I[i], 1e-2), lam2[i] = mu / gam[i];
    {  // least-squares multipliers: (GE GE^T) lam1 = GE (gF - A^T lam2)
        Vec r = mulT(A, lam2);
        for (int i = 0; i < nz; ++i) r[i] = ev.gF[i] - r[i];
        Vec rhs = mul(ev.GE, r);
        Mat G(ne, ne);
        for (int i = 0; i < ne; ++i)
            for (int j = 0; j < ne; ++j) {
                double s = 0.0;
                for (int c = 0; c < nz; ++c) s += ev.GE(i, c) * ev.GE(j, c);
                G(i, j) = s + (i == j ? 1e-12 : 0.0);
            }
        if (ctr::solve(G, rhs)) lam1 = rhs;
    }
    Vec kap = kkt(ev, mu, gam, lam1, lam2);
    double C = max_abs(kap), C0 = C;
    int it = 0;
    const int nt = nz + m + ne + m, i1 = nz, i2 = nz + m, i3 = nz + m + ne;
    while (true) {
        while (C > mu && it < cfg_.max_newton) {
            Mat Mx(nt, nt);  // Newton system (18), unknowns (dz, dgam, -dlam1, -dlam2)
            for (int i = 0; i < nz; ++i) {
                for (int j = 0; j < nz; ++j) Mx(i, j) = ev.H(i, j);
                Mx(i, i) += cfg_.sigma1;
                for (int j = 0; j < ne; ++j) Mx(i, i2 + j) = ev.GE(j, i);
                for (int j = 0; j < m; ++j) Mx(i, i3 + j) = A(j, i);
            }
            for (int i = 0; i < m; ++i) {
                Mx(i1 + i, i1 + i) = lam2[i] / gam[i];  // Sigma
                Mx(i1 + i, i3 + i) = -1.0;
                for (int j = 0; j < nz; ++j) Mx(i3 + i, j) = A(i, j);
                Mx(i3 + i, i1 + i) = -1.0;
            }
            for (int i = 0; i < ne; ++i) {
                for (int j = 0; j < nz; ++j) Mx(i2 + i, j) = ev.GE(i, j);
                Mx(i2 + i, i2 + i) = -cfg_.sigma2;
            }
            Vec sol(nt);
            for (int i = 0; i < nt; ++i) sol[i] = -kap[i];
            if (!ctr::solve(Mx, sol)) break;
            Vec dz(sol.begin(), sol.begin() + i1), dgam(sol.begin() + i1, sol.begin() + i2);
            Vec dlam1(ne), dlam2(m);
            for (int i = 0; i < ne; ++i) dlam1[i] = -sol[i2 + i];
            for (int i = 0; i < m; ++i) dlam2[i] = -sol[i3 + i];
            double Theta = max_step(gam, dgam);    // step 6 (slacks)
            const double Theta_d = max_step(lam2, dlam2);  // dual step, keeps lam2 > 0
            double rho = 10.0;
            for (double v : lam1) rho = std::max(rho, 10.0 + std::abs(v));
            for (double v : lam2) rho = std::max(rho, 10.0 + std::abs(v));
            const double m0 = merit(ev, mu, gam, rho);
            for (int ls = 0; ls < 6; ++ls) {  // safeguard: backtracking on a merit function
                Vec zt(nz), gt(m);
                for (int i = 0; i < nz; ++i) zt[i] = z[i] + Theta * dz[i];
                for (int i = 0; i < m; ++i) gt[i] = gam[i] + Theta * dgam[i];
                Eval tr = evaluate(zt, offset, x_des_mm, A, b, false);
                if (merit(tr, mu, gt, rho) <= m0) break;
                Theta *= 0.5;
            }
            for (int i = 0; i < nz; ++i) z[i] += Theta * dz[i];  // step 7
            for (int i = 0; i < m; ++i) {
                gam[i] += Theta * dgam[i];
                lam2[i] = std::max(lam2[i] + Theta_d * dlam2[i], 1e-12);
            }
            for (int i = 0; i < ne; ++i) lam1[i] += Theta_d * dlam1[i];
            ev = evaluate(z, offset, x_des_mm, A, b, true);
            kap = kkt(ev, mu, gam, lam1, lam2);
            C = max_abs(kap);
            ++it;
        }
        Vec k0 = kkt(ev, 0.0, gam, lam1, lam2);
        C0 = 0.0;
        for (int i = 0; i < nt; ++i)
            if (i < i1 || i >= i2) C0 = std::max(C0, std::abs(k0[i]));
        if (C0 <= cfg_.tol || it >= cfg_.max_newton) break;
        mu *= cfg_.eps_mu;  // step 10
        kap = kkt(ev, mu, gam, lam1, lam2);
        C = max_abs(kap);
    }
    z_ = z;
    q_out.assign(2 * N, 0.0);
    psi_out.assign(N, 0.0);
    for (int i = 0; i < 2 * N; ++i) q_out[i] = z[i] / scale_[i];
    for (int i = 0; i < N; ++i) psi_out[i] = z[2 * N + i];
    MPCInfo info;
    info.iterations = it;
    info.kkt = C0;
    info.cost = ev.F;
    info.eq_max = max_abs(ev.E);
    info.ineq_min = *std::min_element(ev.I.begin(), ev.I.end());
    return info;
}

}  // namespace ctr
