// Same closed-form checks as tests/test_model.py.
#include <cmath>
#include <cstdio>

#include "ctr/model.hpp"
#include "ctr/nmpc.hpp"

using namespace ctr;

static int failures = 0;
#define CHECK(cond, msg)                                     \
    do {                                                     \
        if (!(cond)) {                                       \
            std::printf("FAIL: %s\n", msg);                  \
            ++failures;                                      \
        } else {                                             \
            std::printf("ok:   %s\n", msg);                  \
        }                                                    \
    } while (0)

int main() {
    {
        Model m({{0.3, 0.1, 0.4e-3, 0.5e-3, 60e9, 23e9, 0.0}});
        double q[2] = {-0.2, 0.3}, psi[1] = {0.0}, tip[3], u3[1];
        m.integrate(q, psi, tip, u3);
        CHECK(std::abs(tip[0]) < 1e-12 && std::abs(tip[1]) < 1e-12 && std::abs(tip[2] - 0.1) < 1e-12,
              "straight tube is straight");
    }
    {
        const double k = 10.0, Lc = 0.08, phi = -0.15;
        Model m({{0.3, Lc, 0.4e-3, 0.5e-3, 60e9, 23e9, k}});
        double q[2] = {phi, 0.0}, psi[1] = {0.0}, tip[3], u3[1];
        m.integrate(q, psi, tip, u3);
        const double a = k * Lc;
        const double ey = (std::cos(a) - 1) / k, ez = 0.3 + phi - Lc + std::sin(a) / k;
        CHECK(std::abs(tip[0]) < 1e-8 && std::abs(tip[1] - ey) < 1e-8 && std::abs(tip[2] - ez) < 1e-8,
              "single curved tube is a circular arc");
    }
    {
        Model m(paper_tubes());
        double q[6] = {-0.2858, -0.2025, -0.0945, 0.3, 1.2, -0.4}, psi[3] = {0, 0, 0}, tip[3], u3[3];
        const bool ok = m.solve_bvp(q, psi, tip);
        m.integrate(q, psi, tip, u3);
        CHECK(ok && std::abs(u3[0]) < 1e-8 && std::abs(u3[1]) < 1e-8 && std::abs(u3[2]) < 1e-8,
              "BVP satisfies the distal boundary condition (2d)");
    }
    {
        Model model(paper_tubes());
        Vec q = {-0.2858, -0.2025, -0.0945, 0, 0, 0}, psi = {0, 0, 0};
        double x[3];
        model.solve_bvp(q.data(), psi.data(), x);
        const Point target = {1e3 * x[0] + 1.0, 1e3 * x[1] + 1.0, 1e3 * x[2] + 0.5};
        NMPC mpc(model);
        MPCInfo info;
        for (int i = 0; i < 8; ++i) {
            const double xm[3] = {1e3 * x[0], 1e3 * x[1], 1e3 * x[2]};
            Vec qn, pn;
            info = mpc.solve(q, psi, xm, xm, std::vector<Point>(5, target), qn, pn);
            q = qn;
            model.solve_bvp(q.data(), psi.data(), x);
        }
        const double err = std::hypot(1e3 * x[0] - target[0], 1e3 * x[1] - target[1], 1e3 * x[2] - target[2]);
        std::printf("      MPC point error %.4f mm, KKT %.1e, %d Newton iterations in last solve\n", err, info.kkt,
                    info.iterations);
        CHECK(err < 0.2 && info.ineq_min > -1e-6, "MPC reaches a nearby point within constraints");
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures != 0;
}
