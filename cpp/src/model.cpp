#include "ctr/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "ctr/linalg.hpp"

namespace ctr {

double Tube::I() const {
    return M_PI * (std::pow(outer_radius, 4) - std::pow(inner_radius, 4)) / 4.0;
}

std::vector<Tube> paper_tubes() {
    return {
        {431e-3, 103e-3, 0.35e-3, 0.55e-3, 10.25e9, 18.79e9, 21.3},
        {330e-3, 113e-3, 0.70e-3, 0.90e-3, 68.60e9, 11.53e9, 13.1},
        {174e-3, 134e-3, 1.00e-3, 1.20e-3, 16.96e9, 14.25e9, 3.5},
    };
}

std::vector<Tube> perturb_tubes(const std::vector<Tube>& t, const std::vector<double>& dE,
                                const std::vector<double>& dG) {
    std::vector<Tube> out = t;
    for (std::size_t i = 0; i < t.size(); ++i) {
        out[i].E *= 1.0 + dE[i];
        out[i].G *= 1.0 + dG[i];
    }
    return out;
}

Model::Model(const std::vector<Tube>& tubes, int steps_per_segment)
    : N(static_cast<int>(tubes.size())), M(steps_per_segment) {
    if (N < 1 || N > NMAX) throw std::invalid_argument("1..NMAX tubes supported");
    for (int i = 0; i < N; ++i) {
        L[i] = tubes[i].length;
        Lc[i] = tubes[i].curved_length;
        EI[i] = tubes[i].E * tubes[i].I();
        GJ[i] = tubes[i].G * tubes[i].J();
        U[i] = tubes[i].U;
    }
}

void Model::rhs(const double* y, double* dy, const double* EIe, const double* ratio, const double* Ux,
                const double* present) const {
    const double* u3 = y;
    const double* al = y + N;
    const double* R = y + 2 * N + 3;
    double c[NMAX], s[NMAX], sEI = 0.0, ux = 0.0, uy = 0.0;
    for (int j = 0; j < N; ++j) {
        c[j] = std::cos(al[j]);
        s[j] = std::sin(al[j]);
        sEI += EIe[j];
        ux += EIe[j] * c[j] * Ux[j];  // (1c): Rz(alpha_j) K_j U_j
        uy += EIe[j] * s[j] * Ux[j];
    }
    ux /= sEI;
    uy /= sEI;
    for (int j = 0; j < N; ++j) {
        const double ujy = -s[j] * ux + c[j] * uy;    // tube j curvature in its own frame
        dy[j] = -ratio[j] * ujy * Ux[j];               // (1d) with U2 = 0
        dy[N + j] = (u3[j] - u3[0]) * present[j];      // (1e)
    }
    dy[2 * N + 0] = R[2];  // (1a): r' = R e3
    dy[2 * N + 1] = R[5];
    dy[2 * N + 2] = R[8];
    const double w = u3[0];
    const double H[9] = {0, -w, uy, w, 0, -ux, -uy, ux, 0};  // hat(u1)
    double* dR = dy + 2 * N + 3;                             // (1b): R' = R hat(u1)
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            dR[3 * i + j] = R[3 * i] * H[j] + R[3 * i + 1] * H[3 + j] + R[3 * i + 2] * H[6 + j];
}

void Model::integrate(const double* q, const double* psi, double* tip, double* u3_end,
                      std::vector<Point>* backbone) const {
    const double* phi = q;
    const double* theta = q + N;
    double tipd[NMAX], bend[NMAX];
    for (int i = 0; i < N; ++i) {
        tipd[i] = L[i] + phi[i];
        bend[i] = tipd[i] - Lc[i];
    }
    const double end = tipd[0];
    // transition points: start of curvature and end of every tube, clipped to [0, l1 + phi1]
    double pts[2 * NMAX + 1];
    int np = 0;
    pts[np++] = 0.0;
    for (int i = 0; i < N; ++i) pts[np++] = std::clamp(bend[i], 0.0, end);
    for (int i = 1; i < N; ++i) pts[np++] = std::clamp(tipd[i], 0.0, end);
    pts[np++] = end;
    std::sort(pts, pts + np);

    const int S = 2 * N + 12;
    double y[2 * NMAX + 12], k1[2 * NMAX + 12], k2[2 * NMAX + 12], k3[2 * NMAX + 12], k4[2 * NMAX + 12],
        tmp[2 * NMAX + 12];
    double ang0[NMAX];
    for (int i = 0; i < N; ++i) ang0[i] = theta[i] - phi[i] * psi[i];  // (2b), (2c)
    for (int i = 0; i < N; ++i) {
        y[i] = psi[i];
        y[N + i] = ang0[i] - ang0[0];
    }
    y[2 * N] = y[2 * N + 1] = y[2 * N + 2] = 0.0;  // (2a)
    const double c0 = std::cos(ang0[0]), s0 = std::sin(ang0[0]);
    const double R0[9] = {c0, -s0, 0, s0, c0, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i) y[2 * N + 3 + i] = R0[i];
    if (backbone) backbone->push_back({y[2 * N], y[2 * N + 1], y[2 * N + 2]});

    double EIe[NMAX], ratio[NMAX], Ux[NMAX], pres[NMAX];
    for (int k = 0; k + 1 < np; ++k) {
        const double a = pts[k], b = pts[k + 1], mid = 0.5 * (a + b);
        for (int i = 0; i < N; ++i) {
            const bool present = (i == 0) || mid < tipd[i];
            const bool curved = mid >= bend[i];
            EIe[i] = present ? EI[i] : 0.0;
            ratio[i] = present ? EI[i] / GJ[i] : 0.0;
            Ux[i] = (present && curved) ? U[i] : 0.0;
            pres[i] = present ? 1.0 : 0.0;
        }
        const double h = (b - a) / M;
        if (h <= 0.0) continue;
        for (int step = 0; step < M; ++step) {  // classical RK4
            rhs(y, k1, EIe, ratio, Ux, pres);
            for (int i = 0; i < S; ++i) tmp[i] = y[i] + 0.5 * h * k1[i];
            rhs(tmp, k2, EIe, ratio, Ux, pres);
            for (int i = 0; i < S; ++i) tmp[i] = y[i] + 0.5 * h * k2[i];
            rhs(tmp, k3, EIe, ratio, Ux, pres);
            for (int i = 0; i < S; ++i) tmp[i] = y[i] + h * k3[i];
            rhs(tmp, k4, EIe, ratio, Ux, pres);
            for (int i = 0; i < S; ++i) y[i] += (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            if (backbone) backbone->push_back({y[2 * N], y[2 * N + 1], y[2 * N + 2]});
        }
    }
    for (int i = 0; i < 3; ++i) tip[i] = y[2 * N + i];
    for (int i = 0; i < N; ++i) u3_end[i] = y[i];  // frozen after tube i ends
}

bool Model::solve_bvp(const double* q, double* psi, double* tip, double tol, int max_iter) const {
    const double h = 1e-6;
    double res[NMAX], r2[NMAX], p2[NMAX];
    bool ok = false;
    for (int it = 0; it < max_iter; ++it) {
        integrate(q, psi, tip, res);
        double m = 0.0;
        for (int i = 0; i < N; ++i) m = std::max(m, std::abs(res[i]));
        if (m < tol) {
            ok = true;
            break;
        }
        Mat Jac(N, N);
        for (int j = 0; j < N; ++j) {
            std::copy(psi, psi + N, p2);
            p2[j] += h;
            double t2[3];
            integrate(q, p2, t2, r2);
            for (int i = 0; i < N; ++i) Jac(i, j) = (r2[i] - res[i]) / h;
        }
        Vec step(res, res + N);
        for (double& v : step) v = -v;
        if (!solve(Jac, step)) break;
        const double sm = max_abs(step);
        const double scale = sm > 5.0 ? 5.0 / sm : 1.0;  // stay on the current branch
        for (int i = 0; i < N; ++i) psi[i] += scale * step[i];
    }
    if (!ok) {
        integrate(q, psi, tip, res);
        double m = 0.0;
        for (int i = 0; i < N; ++i) m = std::max(m, std::abs(res[i]));
        ok = m < tol;
    }
    return ok;
}

}  // namespace ctr
