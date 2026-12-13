// Closed-loop simulations of Sec. IV (C++ version of simulate.py).
//
//   ctr_simulate [--quick] [--only NAME] [--out DIR]
//
// Writes DIR/<scenario>_<controller>.csv and DIR/metrics.json. Plot with
//   python plot_results.py DIR
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "ctr/baselines.hpp"
#include "ctr/model.hpp"
#include "ctr/nmpc.hpp"

using namespace ctr;

namespace {

constexpr double DT = 0.15;
const Vec Q0 = {-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0};
const std::vector<double> DE = {+0.10, -0.10, +0.10};  // +-10 % model error (Sec. IV)
const std::vector<double> DG = {-0.10, +0.10, -0.10};

using Traj = std::function<Point(double)>;

Traj line(Point x0, double T, Point d) {
    return [=](double t) {
        const double s = std::clamp(t / T, 0.0, 1.0);
        return Point{x0[0] + s * d[0], x0[1] + s * d[1], x0[2] + s * d[2]};
    };
}

Traj circle(Point x0, double T, double r, double tilt_deg) {
    const double a = tilt_deg * M_PI / 180.0, w = 2 * M_PI / T;
    return [=](double t) {
        const double c = std::cos(w * t), s = std::sin(w * t);
        return Point{x0[0] - r + r * c, x0[1] + r * s * std::cos(a), x0[2] + r * s * std::sin(a)};
    };
}

struct Scenario {
    std::string name;
    Traj traj;
    double T;
    std::vector<std::string> controllers;
};

double joint_violation(const Model& model, const Vec& q, const MPCConfig& cfg) {
    const int N = model.N;
    double v = q[N - 1] + cfg.base_gap;
    for (int i = 0; i + 1 < N; ++i) v = std::max(v, q[i] - q[i + 1] + cfg.base_gap);
    v = std::max(v, -q[0] - cfg.phi_max);
    for (int i = 0; i + 1 < N; ++i) v = std::max(v, (model.L[i + 1] + q[i + 1]) - (model.L[i] + q[i]));
    return std::max(0.0, v);
}

struct Row {
    double t;
    Point x, xd;
    Vec q;
    double viol, eu;
    int iters;
    double solve_time;
};

struct Result {
    std::vector<Row> rows;
    std::string status = "completed";
};

Result run(const std::string& ctrl, const Model& model, const Model& plant, const Traj& traj, double T,
           const MPCConfig& base) {
    const int n = static_cast<int>(std::lround(T / DT));
    Vec q = Q0, psi_plant(model.N, 0.0), psi_nom(model.N, 0.0);
    double xp[3], xn[3];
    plant.solve_bvp(q.data(), psi_plant.data(), xp);
    model.solve_bvp(q.data(), psi_nom.data(), xn);
    const bool is_mpc = ctrl.rfind("mpc", 0) == 0;
    MPCConfig cfg = base;
    if (is_mpc) cfg.horizon = std::stoi(ctrl.substr(3));
    NMPC mpc(model, cfg);
    JacobianController jc(model, 2.0, ctrl == "dls" ? 0.45 : -1.0, DT);
    Result res;
    for (int k = 0;; ++k) {
        const double t = k * DT;
        Row r;
        r.t = t;
        r.x = {1e3 * xp[0], 1e3 * xp[1], 1e3 * xp[2]};
        r.xd = traj(t);
        r.q = q;
        r.viol = joint_violation(model, q, cfg);
        r.eu = 0.0;
        r.iters = 0;
        r.solve_time = 0.0;
        if (k == n) {
            res.rows.push_back(r);
            break;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (is_mpc) {
            std::vector<Point> xd(cfg.horizon);
            for (int j = 0; j < cfg.horizon; ++j) xd[j] = traj(t + DT * (j + 1));
            const double xnm[3] = {1e3 * xn[0], 1e3 * xn[1], 1e3 * xn[2]};
            Vec qn, pn;
            MPCInfo info = mpc.solve(q, psi_nom, r.x.data(), xnm, xd, qn, pn);
            q = qn;
            r.eu = info.eq_max;
            r.iters = info.iterations;
        } else {
            const Point a = traj(t), b2 = traj(t + DT);
            const double xdot[3] = {(b2[0] - a[0]) / DT, (b2[1] - a[1]) / DT, (b2[2] - a[2]) / DT};
            jc.step(q, psi_nom, r.x.data(), a.data(), xdot);
        }
        r.solve_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        res.rows.push_back(r);
        double xnew[3];
        const bool ok = plant.solve_bvp(q.data(), psi_plant.data(), xnew);
        const double jump = 1e3 * std::hypot(xnew[0] - xp[0], xnew[1] - xp[1], xnew[2] - xp[2]);
        std::copy(xnew, xnew + 3, xp);
        model.solve_bvp(q.data(), psi_nom.data(), xn);
        if (!ok || jump > 10.0) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "plant instability (snap) at t=%.2fs, jump %.1f mm", t + DT, jump);
            res.status = buf;
            Row last{t + DT, {1e3 * xp[0], 1e3 * xp[1], 1e3 * xp[2]}, traj(t + DT), q, joint_violation(model, q, cfg),
                     0.0, 0, 0.0};
            res.rows.push_back(last);
            break;
        }
    }
    return res;
}

void write_csv(const std::filesystem::path& p, const Result& r) {
    std::ofstream f(p);
    f << "t,x,y,z,xd,yd,zd";
    for (std::size_t i = 0; i < r.rows[0].q.size(); ++i) f << ",q" << i;
    f << ",viol,eu,iters,solve_time\n";
    f.precision(10);
    for (const Row& w : r.rows) {
        f << w.t << ',' << w.x[0] << ',' << w.x[1] << ',' << w.x[2] << ',' << w.xd[0] << ',' << w.xd[1] << ','
          << w.xd[2];
        for (double v : w.q) f << ',' << v;
        f << ',' << w.viol << ',' << w.eu << ',' << w.iters << ',' << w.solve_time << '\n';
    }
}

std::string metrics_json(const Result& r, bool is_mpc) {
    double sum = 0, sum2 = 0, mx = 0, eumax = 0, eu2 = 0, st = 0, it = 0;
    int viol = 0, nsteps = 0;
    for (const Row& w : r.rows) {
        const double e = std::hypot(w.x[0] - w.xd[0], w.x[1] - w.xd[1], w.x[2] - w.xd[2]);
        sum += e, sum2 += e * e, mx = std::max(mx, e);
        viol += w.viol > 1e-6;
    }
    for (std::size_t i = 0; i + 1 < r.rows.size(); ++i) {
        const Row& w = r.rows[i];
        st += w.solve_time, it += w.iters, eumax = std::max(eumax, w.eu), eu2 += w.eu * w.eu, ++nsteps;
    }
    const double n = static_cast<double>(r.rows.size());
    const double mean = sum / n;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"status\": \"%s\", \"mean_error_mm\": %.6f, \"rmse_mm\": %.6f, \"max_error_mm\": %.6f, "
                  "\"std_mm\": %.6f, \"joint_limit_violations\": %d, \"mean_solve_time_s\": %.6f",
                  r.status.c_str(), mean, std::sqrt(sum2 / n), mx, std::sqrt(std::max(0.0, sum2 / n - mean * mean)),
                  viol, nsteps ? st / nsteps : 0.0);
    std::string s = buf;
    if (is_mpc && nsteps) {
        std::snprintf(buf, sizeof buf, ", \"eu_max_per_m\": %.3e, \"rmse_u_per_m\": %.3e, \"mean_newton_iters\": %.2f",
                      eumax, std::sqrt(eu2 / nsteps), it / nsteps);
        s += buf;
    }
    return s + "}";
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    std::string only, out = "results/cpp";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    }
    std::filesystem::create_directories(out);

    const auto tubes = paper_tubes();
    Model model(tubes), plant(perturb_tubes(tubes, DE, DG));
    MPCConfig cfg;
    Vec psi(3, 0.0);
    double x0m[3];
    if (!plant.solve_bvp(Q0.data(), psi.data(), x0m)) {
        std::fprintf(stderr, "initial configuration has no BVP solution\n");
        return 1;
    }
    const Point x0 = {1e3 * x0m[0], 1e3 * x0m[1], 1e3 * x0m[2]};
    std::printf("initial tip (plant) [mm]: %.2f %.2f %.2f\n", x0[0], x0[1], x0[2]);

    const std::vector<std::string> all = {"mpc5", "mpc2", "jacobian", "dls"};
    std::vector<Scenario> scenarios = {
        {"line", line(x0, quick ? 5.0 : 10.0, {-4.0, 10.0, 4.0}), quick ? 5.0 : 10.0, all},
        {"circle", circle(x0, quick ? 6.0 : 20.0, 12.0, 0.0), quick ? 6.0 : 20.0, all},
        {"circle3d", circle(x0, quick ? 6.0 : 20.0, 12.0, 45.0), quick ? 6.0 : 20.0, {"mpc5", "dls"}},
        {"circle_fast", circle(x0, 6.0, 12.0, 0.0), 6.0, all},
        {"extend", line(x0, quick ? 6.0 : 10.0, {0.0, 0.0, 40.0}), quick ? 6.0 : 10.0, all},
    };

    std::map<std::string, std::map<std::string, std::string>> metrics;
    for (const Scenario& sc : scenarios) {
        if (!only.empty() && sc.name != only) continue;
        for (const std::string& c : sc.controllers) {
            const auto t0 = std::chrono::steady_clock::now();
            Result r = run(c, model, plant, sc.traj, sc.T, cfg);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            write_csv(std::filesystem::path(out) / (sc.name + "_" + c + ".csv"), r);
            metrics[sc.name][c] = metrics_json(r, c.rfind("mpc", 0) == 0);
            double sum2 = 0, mx = 0;
            int viol = 0;
            for (const Row& w : r.rows) {
                const double e = std::hypot(w.x[0] - w.xd[0], w.x[1] - w.xd[1], w.x[2] - w.xd[2]);
                sum2 += e * e, mx = std::max(mx, e), viol += w.viol > 1e-6;
            }
            std::printf("[%-9s] %-9s RMSE %7.3f mm  max %6.2f mm  joint-limit violations %3d  %s  (%.1f s)\n",
                        sc.name.c_str(), c.c_str(), std::sqrt(sum2 / r.rows.size()), mx, viol, r.status.c_str(), wall);
            std::fflush(stdout);
        }
    }
    std::ofstream f(std::filesystem::path(out) / "metrics.json");
    f << "{\n";
    bool first_s = true;
    for (auto& [s, cs] : metrics) {
        f << (first_s ? "" : ",\n") << "  \"" << s << "\": {\n";
        first_s = false;
        bool first_c = true;
        for (auto& [c, j] : cs) {
            f << (first_c ? "" : ",\n") << "    \"" << c << "\": " << j;
            first_c = false;
        }
        f << "\n  }";
    }
    f << "\n}\n";
    std::printf("wrote %s/metrics.json\n", out.c_str());
    return 0;
}
