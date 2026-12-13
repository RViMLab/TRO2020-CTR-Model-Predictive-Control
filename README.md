# Model Predictive Control of Concentric Tube Robots

Nonlinear model predictive control (MPC) for autonomous steering of concentric tube robots (CTRs), in Python and C++. The repository implements:

> M. Khadem, J. O'Neill, Z. Mitros, L. da Cruz and C. Bergeles, "Autonomous Steering of Concentric Tube Robots via Nonlinear Model Predictive Control," *IEEE Transactions on Robotics*, vol. 36, no. 5, pp. 1595–1602, 2020. [doi:10.1109/TRO.2020.2991651](https://doi.org/10.1109/TRO.2020.2991651)

The controller predicts the robot's motion over a finite horizon with the CTR mechanics model. It optimises the tube rotations and translations so that the tip follows a desired trajectory while respecting joint limits and the tubes' boundary conditions. Because it looks ahead, it steers the robot away from configurations a local controller cannot recover from, such as snapping.

## Results

Closed-loop tracking in simulation. The robot is the three-tube CTR of Table I in the paper. The simulated robot (plant) has ±10 % error in the tubes' Young's and shear moduli relative to the model used by the controllers. The sampling time is 150 ms. The MPC (horizons K = 5 and K = 2) is compared with Jacobian-based and damped least-squares controllers.

![Tracking results](results/cpp/tracking_summary.png)

Root-mean-square tip error [mm]:

| Trajectory | MPC, K = 5 | MPC, K = 2 | Jacobian-based | Damped least-squares |
|---|---|---|---|---|
| Linear, 11.5 mm in 10 s | **0.009** | 0.009 | 0.076 | 0.096 |
| Circular, r = 12 mm, 20 s | **0.013** | 0.014 | 0.357 | 0.503 |
| 3D circular (45° plane), r = 12 mm, 20 s | **0.024** | – | – | 0.412 |
| Fast circular, r = 12 mm, 6 s | **0.301** | 0.402 | 1.159 | 1.801 |
| Insertion, 40 mm in 10 s | **0.036** | 0.036 | robot snaps at 7.8 s | robot snaps at 5.4 s |

The MPC respects all joint constraints in every run. The distal boundary conditions hold to within 1 × 10⁻³ m⁻¹. With K = 5 one control step takes 8–19 ms in C++, well within the 150 ms sampling time.

### Insertion near snapping configurations

To extend the robot, the Jacobian-based controllers rotate the tubes towards opposing curvatures (a relative rotation close to π). The robot then snaps. The MPC predicts this and reaches the target by coordinated insertion of the tubes.

![Insertion trajectory](results/cpp/extend.png)

### Fast circular trajectory

When the trajectory demands joint speeds close to the actuator limits, the longer horizon pays off: K = 5 reduces the error of K = 2 by 25 %.

![Fast circular trajectory](results/cpp/circle_fast.png)

More figures: [linear](results/cpp/line.png), [circular](results/cpp/circle.png), [3D circular](results/cpp/circle3d.png). Numbers are in [results/cpp/metrics.json](results/cpp/metrics.json).

## Repository structure

```
ctr/                 Python package
  model.py           CTR mechanics model: IVP and BVP solvers, Table I robot
  mpc.py             nonlinear MPC with an interior-point solver
  baselines.py       Jacobian-based and damped least-squares controllers
  plotting.py        figures
cpp/                 C++17 implementation (no dependencies)
  include/ctr/       model.hpp, nmpc.hpp, baselines.hpp, linalg.hpp
  src/               model.cpp, nmpc.cpp, simulate.cpp
  tests/             unit tests
tests/               Python unit tests
simulate.py          closed-loop simulations (Python)
plot_results.py      figures and table from the C++ simulator output
example.py           minimal MPC example
results/cpp/         figures and metrics shown above
```

## Getting started

### Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest                          # unit tests
python example.py               # MPC on a short linear trajectory
python simulate.py              # all simulations -> results/
```

Minimal use:

```python
import numpy as np
from ctr import CTRModel, NMPC, MPCConfig, paper_tubes

model = CTRModel(paper_tubes())
mpc = NMPC(model, MPCConfig(horizon=5, dt=0.15))
q = np.array([-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0])  # base positions [m], rotations [rad]
x, psi, _ = model.forward(q)                               # tip position [m], entry torsion
x_des = 1e3 * x + np.array([[0.0, 1.0, 0.5]] * 5)           # desired tip over the horizon [mm]
q_next, psi_next, info = mpc.solve(q, psi, 1e3 * x, 1e3 * x, x_des)
```

### C++

```bash
cd cpp
./build.sh                      # or: cmake -B build && cmake --build build
./build/ctr_tests
cd .. && cpp/build/ctr_simulate --out results/cpp     # all simulations, a few seconds
python plot_results.py results/cpp                    # figures and table
```

`build.sh` uses `$CXX` or the system compiler. Without one, `pip install ziglang` provides a compiler.

## Method

### Robot model

Each tube is modelled as a Cosserat rod. The robot is split into segments at the points where tubes start to curve or end. Along the arc length s, the curvature u, twist angles α, position r and orientation R follow eq. (1) of the paper:

- r′ = R e₃ and R′ = R û (1a, 1b)
- bending curvature from the moment balance of all tubes (1c)
- torsion uᵢ,₃′ = (EᵢIᵢ / GᵢJᵢ)(uᵢ,₁ Uᵢ,₂ − uᵢ,₂ Uᵢ,₁) (1d)
- twist αᵢ′ = uᵢ,₃ − u₁,₃ (1e)

The boundary conditions (2) fix the base pose and require zero torsion at each tube's distal end. `CTRModel.integrate` solves the model as an initial value problem (4th-order Runge–Kutta, vectorised over a batch of configurations). `CTRModel.solve_bvp` solves the full boundary value problem by shooting.

Joint vector: q = [φ₁, φ₂, φ₃, θ₁, θ₂, θ₃], the base translations [m] and rotations [rad] of the tubes, innermost first. ψ = [u₁,₃(0), u₂,₃(0), u₃,₃(0)] are the torsional curvatures at the entry point.

### Controller

At every sampling time the MPC solves

- **decision variables** (13): z = {q(t₀), ψ(t₀), …, q(t_{K−1}), ψ(t_{K−1})}. The base torsions are optimised together with the joints (shooting discretisation), so only the initial value problem is integrated.
- **cost**: Σₖ (x_p(tₖ) − x_d(tₖ))ᵀ W (x_p(tₖ) − x_d(tₖ)) over the horizon.
- **equality constraints** (14a): uᵢ,₃(ℓᵢ + φᵢ) = 0 for every tube and step, and the prediction starts from the measured tip position.
- **inequality constraints** (14b): the outer tube stays behind the entry point, tube bases keep a minimum separation, the inner tube stays within φ_max, the tube tips stay ordered, and the joint speeds are bounded (10 mm/s, 1 rad/s).

The problem is solved with the primal-dual interior-point method of eqs. (15)–(18) and Algorithm 3 (µ₀ = 0.1, σ₁ = σ₂ = 0.1, tolerance 10⁻⁷). The solver uses:

- a Gauss–Newton Hessian built from finite-difference Jacobians of the model;
- fraction-to-boundary steps for the slack and dual variables;
- a backtracking line search on a merit function.

Only the first control of the optimal sequence is applied, and the solution is shifted to warm-start the next step.

### Comparison controllers

Jacobian-based control q̇ = J⁺(ẋ_d + K_p(x_d − x)) (eq. 19) with K_p = 2I. The damped least-squares variant replaces J⁺ with (JᵀJ + Λ²I)⁻¹Jᵀ, Λ = 0.45. J is computed from the boundary value solution of the model.

### Robot parameters (Table I)

| Tube | Inner radius [mm] | Outer radius [mm] | Length [mm] | Curved length [mm] | U [m⁻¹] | E [GPa] | G [GPa] |
|---|---|---|---|---|---|---|---|
| 1 | 0.35 | 0.55 | 431 | 103 | 21.3 | 10.25 | 18.79 |
| 2 | 0.70 | 0.90 | 330 | 113 | 13.1 | 68.60 | 11.53 |
| 3 | 1.00 | 1.20 | 174 | 134 | 3.5 | 16.96 | 14.25 |

## Citation

```bibtex
@article{khadem2020mpc,
  author  = {Khadem, Mohsen and O'Neill, John and Mitros, Zisos and da Cruz, Lyndon and Bergeles, Christos},
  title   = {Autonomous Steering of Concentric Tube Robots via Nonlinear Model Predictive Control},
  journal = {IEEE Transactions on Robotics},
  volume  = {36},
  number  = {5},
  pages   = {1595--1602},
  year    = {2020},
  doi     = {10.1109/TRO.2020.2991651}
}
```

## Licence

GPL-3.0, see [LICENSE](LICENSE).
