// CTR mechanics model, Sec. II of Khadem et al., IEEE T-RO 2020 (eq. (1)-(2)).
// Same conventions as ctr/model.py:
//   q   = [phi_1..phi_N, theta_1..theta_N]  base positions [m] (negative = behind the
//         entry point) and base rotations [rad]; tube 1 is the innermost tube.
//   psi = [u3^1(0) .. u3^N(0)]               torsional curvatures at the entry point.
#pragma once

#include <array>
#include <vector>

namespace ctr {

constexpr int NMAX = 4;  // maximum number of tubes

struct Tube {
    double length;         // overall length [m]
    double curved_length;  // precurved distal section [m]
    double inner_radius;   // [m]
    double outer_radius;   // [m]
    double E;              // Young's modulus [Pa]
    double G;              // shear modulus [Pa]
    double U;              // precurvature about the local x axis [1/m]
    double I() const;
    double J() const { return 2.0 * I(); }
};

// Table I of the paper (identified parameters of the three-tube robot).
std::vector<Tube> paper_tubes();
std::vector<Tube> perturb_tubes(const std::vector<Tube>& t, const std::vector<double>& dE,
                                const std::vector<double>& dG);

using Point = std::array<double, 3>;

class Model {
public:
    explicit Model(const std::vector<Tube>& tubes, int steps_per_segment = 20);

    int N;
    double L[NMAX], Lc[NMAX], EI[NMAX], GJ[NMAX], U[NMAX];

    // Eq. (1) as an initial value problem. tip: tip of tube 1 [m]; u3_end: u3^i at the
    // distal end of each tube (left-hand side of (2d)); backbone: optional samples.
    void integrate(const double* q, const double* psi, double* tip, double* u3_end,
                   std::vector<Point>* backbone = nullptr) const;

    // Shooting on psi so that u3^i(l^i + phi^i) = 0 (2d). psi is the warm start and the result.
    bool solve_bvp(const double* q, double* psi, double* tip, double tol = 1e-9, int max_iter = 30) const;

private:
    int M;
    void rhs(const double* y, double* dy, const double* EIe, const double* ratio, const double* Ux,
             const double* present) const;
};

}  // namespace ctr
