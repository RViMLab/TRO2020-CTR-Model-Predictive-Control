// Minimal dense linear algebra used by the controller (no external dependency).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ctr {

using Vec = std::vector<double>;

struct Mat {
    int rows = 0, cols = 0;
    std::vector<double> d;
    Mat() = default;
    Mat(int r, int c, double v = 0.0) : rows(r), cols(c), d(static_cast<std::size_t>(r) * c, v) {}
    double& operator()(int i, int j) { return d[static_cast<std::size_t>(i) * cols + j]; }
    double operator()(int i, int j) const { return d[static_cast<std::size_t>(i) * cols + j]; }
    static Mat eye(int n) {
        Mat m(n, n);
        for (int i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }
};

// y = A x
inline Vec mul(const Mat& A, const Vec& x) {
    Vec y(A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        double s = 0.0;
        for (int j = 0; j < A.cols; ++j) s += A(i, j) * x[j];
        y[i] = s;
    }
    return y;
}

// y = A^T x
inline Vec mulT(const Mat& A, const Vec& x) {
    Vec y(A.cols, 0.0);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j) y[j] += A(i, j) * x[i];
    return y;
}

// Solve A x = b by LU with partial pivoting; b is overwritten with x. Returns false if singular.
inline bool solve(Mat A, Vec& b) {
    const int n = A.rows;
    for (int k = 0; k < n; ++k) {
        int p = k;
        double best = std::abs(A(k, k));
        for (int i = k + 1; i < n; ++i)
            if (std::abs(A(i, k)) > best) best = std::abs(A(i, k)), p = i;
        if (best < 1e-300) return false;
        if (p != k) {
            for (int j = 0; j < n; ++j) std::swap(A(k, j), A(p, j));
            std::swap(b[k], b[p]);
        }
        const double inv = 1.0 / A(k, k);
        for (int i = k + 1; i < n; ++i) {
            const double f = A(i, k) * inv;
            if (f == 0.0) continue;
            A(i, k) = 0.0;
            for (int j = k + 1; j < n; ++j) A(i, j) -= f * A(k, j);
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A(i, j) * b[j];
        b[i] = s / A(i, i);
    }
    return true;
}

inline double max_abs(const Vec& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

}  // namespace ctr
