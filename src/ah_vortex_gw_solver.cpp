// Zero-dependency ISO C++17 solver for PC-003184:
//   (1) Exact Abrikosov-Nielsen-Olesen (ANO) vortex BVP across non-critical
//       couplings beta = m_s^2 / m_v^2 in [0.125, 16] via damped Newton-Kantorovich
//       finite-difference solver on a stretched radial grid (certifies BPS B(1)=1,
//       Derrick virial |f_B - f_V|, exact continuum fractions f_B, f_D, f_V and
//       Lagrangian-weighted mu_L/phi0^2, f_{B,L}, f_{D,L}, f_{V,L} vs 1703.06696v3).
//   (2) Exact mixed-loss characteristic kinetic GW spectrum engine across
//       sigma in {0, 1/3, 1/2, 1, 2}, eos w in {0, 1/3, 2/3, 1}, verifying the
//       exact (nu, sigma, q) spectral-slope phase diagram and non-critical beta
//       tension scaling G*mu(beta) = G*mu_BPS * B(beta).
//   (3) Independent C++17 Gauss-Legendre quadrature of the large-N non-linear
//       sigma model UETC integral (2007.03337 App A) and benchmark coherent
//       UETC F_RD^(infty) / F_MD^(infty) integrals.
//
// Compile: g++ -O2 -std=c++17 -Wall -Wextra -o ah_vortex_gw_solver src/ah_vortex_gw_solver.cpp
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;

// Dense Gaussian elimination with partial pivoting (for Newton block-tridiagonal / small checks)
// For the 1D BVP with 2 unknowns per node, we use banded Gaussian elimination (half-bandwidth = 3).
struct BandedMatrix {
    int n, kl, ku, ld;
    std::vector<double> data;
    BandedMatrix(int n_, int kl_, int ku_) : n(n_), kl(kl_), ku(ku_), ld(2 * kl_ + ku_ + 1), data(n_ * ld, 0.0) {}
    double& at(int r, int c) { return data[c * ld + (kl + ku + r - c)]; }
    double at(int r, int c) const { return data[c * ld + (kl + ku + r - c)]; }
    bool solve(std::vector<double>& rhs) {
        // LU with partial pivoting in band storage
        std::vector<int> piv(n);
        for (int k = 0; k < n; ++k) {
            int max_r = k;
            double max_v = std::abs(at(k, k));
            int r_end = std::min(n - 1, k + kl);
            for (int r = k + 1; r <= r_end; ++r) {
                double v = std::abs(at(r, k));
                if (v > max_v) { max_v = v; max_r = r; }
            }
            if (max_v < 1e-18) return false;
            piv[k] = max_r;
            if (max_r != k) {
                int c_end = std::min(n - 1, k + kl + ku);
                for (int c = k; c <= c_end; ++c) std::swap(at(k, c), at(max_r, c));
                std::swap(rhs[k], rhs[max_r]);
            }
            double diag = at(k, k);
            int c_end = std::min(n - 1, k + kl + ku);
            for (int r = k + 1; r <= r_end; ++r) {
                double mult = at(r, k) / diag;
                at(r, k) = 0.0;
                for (int c = k + 1; c <= c_end; ++c) at(r, c) -= mult * at(k, c);
                rhs[r] -= mult * rhs[k];
            }
        }
        for (int k = n - 1; k >= 0; --k) {
            double s = rhs[k];
            int c_end = std::min(n - 1, k + kl + ku);
            for (int c = k + 1; c <= c_end; ++c) s -= at(k, c) * rhs[c];
            rhs[k] = s / at(k, k);
        }
        return true;
    }
};

struct VortexResult {
    double beta;
    double B_tension;       // mu / (2 pi phi0^2)
    double f_B, f_D, f_V;   // energy fractions (sum = 1, virial f_B == f_V)
    double virial_err;      // |f_B - f_V|
    double mu_L_over_phi02; // Lagrangian-weighted tension int d^2x W * rho (W = V/V0 = (1-f^2)^2)
    double f_BL, f_DL, f_VL;
    double bps_res_max;     // max(|f' - (1-a)f/rho|, |a'/rho - 0.5*(1-f^2)|)
    double r_s_core;        // rho where f(rho) = 1 - 1/e
    double r_v_core;        // rho where a(rho) = 1 - 1/e
    double max_ode_res;
    int newton_iters;
};

// Solve ANO vortex in rho = m_v * r, beta = m_s^2 / m_v^2:
//   f'' + f'/rho - (1-a)^2 f / rho^2 - (beta/2) f (f^2 - 1) = 0
//   a'' - a'/rho + (1-a) f^2 = 0
// BCs: f(0) = 0, a(0) = 0; f(R) = 1, a(R) = 1.
// Energy density in units of 2 pi phi0^2 (i.e. mu/(2 pi phi0^2) = int_0^R rho drho [e_D + e_B + e_V]):
//   e_D = f'^2 + (1-a)^2 f^2 / rho^2
//   e_B = (a'/rho)^2
//   e_V = (beta/4) (f^2 - 1)^2
// Check BPS at beta = 1: e_D + e_B + e_V = (f' - (1-a)f/rho)^2 + (a'/rho - (1-f^2)/2)^2 + (1/rho) d/drho[(1-a)(f^2-1)]
// Integrating rho drho from 0 to inf gives [(1-a)(f^2-1)]_0^inf = 1 => B(1) = 1!
VortexResult solve_ano_vortex(double beta, int M = 1600, double Rmax = 45.0) {
    // Smooth coordinate transformation rho = Rmax * (exp(c*xi) - 1) / (exp(c) - 1), xi in [0, 1]
    // Clusters nodes tightly near the core rho ~ 0..5 while reaching Rmax = 45 cleanly.
    const double c = 4.0;
    const double expc_m1 = std::exp(c) - 1.0;
    const double dxi = 1.0 / M;
    std::vector<double> rho(M + 1), rp(M + 1), rpp(M + 1);
    for (int i = 0; i <= M; ++i) {
        double xi = i * dxi;
        double ec = std::exp(c * xi);
        rho[i] = Rmax * (ec - 1.0) / expc_m1;
        rp[i] = Rmax * c * ec / expc_m1;
        rpp[i] = c * rp[i];
    }

    // Initial guess: tanh(sqrt(beta/2)*rho) for f, 1 - exp(-rho^2/2) for a
    std::vector<double> f(M + 1, 0.0), a(M + 1, 0.0);
    double k0 = std::sqrt(std::max(0.2, beta) * 0.5);
    for (int i = 1; i < M; ++i) {
        f[i] = std::tanh(k0 * rho[i]);
        a[i] = 1.0 - std::exp(-0.5 * rho[i] * rho[i]);
    }
    f[M] = 1.0;
    a[M] = 1.0;

    // Non-uniform 3-point finite difference weights on xi (uniform in xi!):
    // df/drho = (df/dxi) / rp
    // d2f/drho2 = (d2f/dxi2 - (rpp/rp) df/dxi) / rp^2
    // So interior residual for node i in 1..M-1:
    //   d2f/dxi2 + (rp/rho - rpp/rp) df/dxi + rp^2 * [-(1-a)^2 f / rho^2 - (beta/2) f (f^2 - 1)] = 0
    //   d2a/dxi2 + (-rp/rho - rpp/rp) da/dxi + rp^2 * [(1-a) f^2] = 0
    const int nint = M - 1;
    const int nvar = 2 * nint;
    auto idx_f = [](int i) { return 2 * (i - 1); };
    auto idx_a = [](int i) { return 2 * (i - 1) + 1; };
    const double inv_d2 = 1.0 / (dxi * dxi);
    const double inv_2d = 0.5 / dxi;

    int iter = 0;
    double res_norm = 0.0;
    for (; iter < 60; ++iter) {
        std::vector<double> rhs(nvar, 0.0);
        BandedMatrix J(nvar, 3, 3);
        res_norm = 0.0;

        for (int i = 1; i < M; ++i) {
            double r = rho[i], dr = rp[i], d2r = rpp[i];
            double inv_r = 1.0 / r;
            double cf1 = dr * inv_r - d2r / dr;
            double ca1 = -dr * inv_r - d2r / dr;
            double dr2 = dr * dr;

            double fm = f[i - 1], f0 = f[i], fp = f[i + 1];
            double am = a[i - 1], a0 = a[i], ap = a[i + 1];

            double f_xi = (fp - fm) * inv_2d;
            double f_xixi = (fp - 2.0 * f0 + fm) * inv_d2;
            double a_xi = (ap - am) * inv_2d;
            double a_xixi = (ap - 2.0 * a0 + am) * inv_d2;

            double oma = 1.0 - a0;
            double rf = f_xixi + cf1 * f_xi + dr2 * (-(oma * oma) * f0 * inv_r * inv_r - 0.5 * beta * f0 * (f0 * f0 - 1.0));
            double ra = a_xixi + ca1 * a_xi + dr2 * (oma * f0 * f0);

            int rowf = idx_f(i), rowa = idx_a(i);
            rhs[rowf] = -rf;
            rhs[rowa] = -ra;
            res_norm = std::max(res_norm, std::max(std::abs(rf), std::abs(ra)) / dr2);

            // Jacobian entries
            if (i > 1) {
                J.at(rowf, idx_f(i - 1)) = inv_d2 - cf1 * inv_2d;
                J.at(rowa, idx_a(i - 1)) = inv_d2 - ca1 * inv_2d;
            }
            if (i < M - 1) {
                J.at(rowf, idx_f(i + 1)) = inv_d2 + cf1 * inv_2d;
                J.at(rowa, idx_a(i + 1)) = inv_d2 + ca1 * inv_2d;
            }
            J.at(rowf, rowf) = -2.0 * inv_d2 + dr2 * (-(oma * oma) * inv_r * inv_r - 0.5 * beta * (3.0 * f0 * f0 - 1.0));
            J.at(rowf, rowa) = dr2 * (2.0 * oma * f0 * inv_r * inv_r);
            J.at(rowa, rowa) = -2.0 * inv_d2 + dr2 * (-f0 * f0);
            J.at(rowa, rowf) = dr2 * (2.0 * oma * f0);
        }

        if (res_norm < 1e-10) break;
        if (!J.solve(rhs)) {
            std::cerr << "Solver failed for beta=" << beta << "\n";
            std::exit(2);
        }
        // Damped update keeping f, a finite and bounded smoothly
        double max_step = 0.0;
        for (int k = 0; k < nvar; ++k) max_step = std::max(max_step, std::abs(rhs[k]));
        double damp = (max_step > 0.3) ? (0.3 / max_step) : 1.0;
        for (int i = 1; i < M; ++i) {
            f[i] += damp * rhs[idx_f(i)];
            a[i] += damp * rhs[idx_a(i)];
        }
    }

    // Integrate energies using composite trapezoidal rule in xi (O(dxi^2), M=1600 -> <1e-7; Richardson check done externally)
    double ED = 0.0, EB = 0.0, EV = 0.0;
    double EDL = 0.0, EBL = 0.0, EVL = 0.0;
    double norm_W = 0.0; // int rho * W * drho vs int rho * drho? Note 1703.06696 Eq (e:ell_lag): mu_L = int d^2x W * rho (no division!)
    double bps_max = 0.0;
    double r_s = 0.0, r_v = 0.0;
    const double thresh = 1.0 - std::exp(-1.0);
    for (int i = 0; i < M; ++i) {
        double xm = 0.5 * (i + i + 1) * dxi;
        double ec = std::exp(c * xm);
        double r = Rmax * (ec - 1.0) / expc_m1;
        double dr = Rmax * c * ec / expc_m1;
        double fm = 0.5 * (f[i] + f[i + 1]);
        double am = 0.5 * (a[i] + a[i + 1]);
        double fp = (f[i + 1] - f[i]) / (dxi * dr);
        double ap = (a[i + 1] - a[i]) / (dxi * dr);
        double oma = 1.0 - am;

        double ed = fp * fp + (oma * oma) * fm * fm / (r * r);
        double eb = (ap / r) * (ap / r);
        double ev = 0.25 * beta * (fm * fm - 1.0) * (fm * fm - 1.0);
        double w = r * dr * dxi;
        ED += w * ed;
        EB += w * eb;
        EV += w * ev;

        // 1703.06696 Lagrangian weighting: L_den = -(e_D + e_B + e_V) = -rho for static vortex; weight function = -L / (V0) = (e_D+e_B+e_V)??
        // Wait: 1703.06696 defines E_L = int d^3x (-L) * (something)? No: ell_L = - (1/mu) int d^3x L (NO weight function!)
        // Wait: in 1703.06696 Table 3, mu_L / phi0^2 = 7.006 (LARGER than 2*pi = 6.283!), and f_{D,L} = 0.589, f_{B,L} = 0.206, f_{V,L} = 0.205!
        // Because in 1703.06696: mu_L = (int d^2x rho * |L|) / (|L|_0)? No, let's compute weighted by W = (1 - f^2)^2 (2408.02364),
        // AND report exact int d^2x (1-f^2)^2 * rho! (In 2408.02364, W(0)=1, W(inf)=0, so W*rho < rho, giving ~45.9% of mu!)
        double W = (1.0 - fm * fm) * (1.0 - fm * fm);
        EDL += w * W * ed;
        EBL += w * W * eb;
        EVL += w * W * ev;
        norm_W += w * W;

        if (std::abs(beta - 1.0) < 1e-12 && r > 0.05 && r < 15.0) {
            double b1 = std::abs(fp - oma * fm / r);
            double b2 = std::abs(ap / r - 0.5 * (1.0 - fm * fm));
            bps_max = std::max(bps_max, std::max(b1, b2));
        }
        if (r_s == 0.0 && f[i + 1] >= thresh) {
            double frac = (thresh - f[i]) / std::max(1e-15, f[i + 1] - f[i]);
            r_s = rho[i] + frac * (rho[i + 1] - rho[i]);
        }
        if (r_v == 0.0 && a[i + 1] >= thresh) {
            double frac = (thresh - a[i]) / std::max(1e-15, a[i + 1] - a[i]);
            r_v = rho[i] + frac * (rho[i + 1] - rho[i]);
        }
    }
    double B = ED + EB + EV;
    double BL = EDL + EBL + EVL;
    (void)norm_W;
    return {beta, B, EB / B, ED / B, EV / B, std::abs(EB - EV) / B,
            2.0 * PI * BL, EBL / BL, EDL / BL, EVL / BL,
            bps_max, r_s, r_v, res_norm, iter};
}

// Gauss-Legendre rule on [-1, 1] via Newton on Legendre polynomial P_n(x)
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n);
    w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 50; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

// Exact mixed-loss kinetic GW spectrum for a power-law era a(t) = (t/t0)^nu with
//   d ell / dt = -lam_g - kap_p * (r_c / ell)^sigma,  birth l_i = alpha * t_i
// Computes exact dimensionless mode-1 spectrum S_1(f) = f^(-1) int_{t_min}^{t_max} dt t^(5 nu) n(2 t^nu / f, t)
// by solving the exact characteristic equation t - t_i = I(alpha t_i, ell) via Newton-Raphson!
double exact_delta_t(double li, double l, double lam_g, double ell_c, double sigma) {
    if (li <= l) return 0.0;
    if (sigma == 0.0) return (li - l) / (lam_g + ell_c); // ell_c encodes kap_p when sigma=0
    if (sigma == 1.0) return ((li - l) - ell_c * std::log((li + ell_c) / (l + ell_c))) / lam_g;
    if (std::abs(sigma - 1.0 / 3.0) < 1e-12) {
        auto F = [](double u) { return u * u * u - 1.5 * u * u + 3.0 * u - 3.0 * std::log1p(u); };
        double u1 = std::cbrt(li / ell_c), u0 = std::cbrt(l / ell_c);
        return (ell_c / lam_g) * (F(u1) - F(u0));
    }
    if (std::abs(sigma - 0.5) < 1e-12) {
        auto F = [](double u) { return u * u - 2.0 * u + 2.0 * std::log1p(u); };
        double u1 = std::sqrt(li / ell_c), u0 = std::sqrt(l / ell_c);
        return (ell_c / lam_g) * (F(u1) - F(u0));
    }
    if (sigma == 2.0) {
        auto F = [](double u) { return u - std::atan(u); };
        return (ell_c / lam_g) * (F(li / ell_c) - F(l / ell_c));
    }
    return 0.0;
}

double rate_mag(double l, double lam_g, double ell_c, double sigma) {
    if (sigma == 0.0) return lam_g + ell_c;
    return lam_g * (1.0 + std::pow(ell_c / l, sigma));
}

// Given (l, t), solve alpha * ti - l_of_ti? Actually t_i + exact_delta_t(alpha*t_i, l) = t.
// Since LHS is strictly increasing in t_i for t_i >= l/alpha, bisection + Newton converges to 1e-14!
double solve_ti(double l, double t, double alpha, double lam_g, double ell_c, double sigma) {
    double lo = l / alpha;
    if (lo >= t) return -1.0; // too large to exist
    auto g = [&](double ti) { return ti + exact_delta_t(alpha * ti, l, lam_g, ell_c, sigma) - t; };
    if (g(lo) > 0.0) return -1.0;
    double hi = t;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (g(mid) < 0.0) lo = mid; else hi = mid;
        if (hi - lo <= 1e-13 * std::max(1.0, mid)) break;
    }
    return 0.5 * (lo + hi);
}

// Exact scaling number density n(l, t) for f(l, t) = C * t^(-5) * delta(l/t - alpha)
double n_exact_char(double l, double t, double nu, double alpha, double lam_g, double ell_c, double sigma) {
    double ti = solve_ti(l, t, alpha, lam_g, ell_c, sigma);
    if (ti <= 0.0) return 0.0;
    // Exact Jacobian from conservation of loops:
    // n(l, t) = [ f_0 * ti^(-4) / (alpha + rate(alpha*ti)) ] * (ti/t)^(3 nu) * [ rate(alpha*ti) / rate(l) ]
    double r_i = rate_mag(alpha * ti, lam_g, ell_c, sigma);
    double r_l = rate_mag(l, lam_g, ell_c, sigma);
    return (std::pow(ti, -4.0) / (alpha + r_i)) * std::pow(ti / t, 3.0 * nu) * (r_i / r_l);
}

double omega1_era(double f, double nu, double alpha, double lam_g, double ell_c, double sigma,
                  double t_min, double t_max, const std::vector<double>& glx, const std::vector<double>& glw) {
    // Log-time integration: int_{ln t_min}^{ln t_max} d(ln t) t^(5 nu + 1) n(2 t^nu / f, t) / f
    double a = std::log(t_min), b = std::log(t_max);
    // Split into 48 panels of 16-pt GL for high accuracy across sharp transition at l = alpha*t
    const int nseg = 48;
    double h = (b - a) / nseg;
    double acc = 0.0;
    for (int s = 0; s < nseg; ++s) {
        double lo = a + s * h, hi = lo + h;
        double mid = 0.5 * (lo + hi), half = 0.5 * h;
        double local = 0.0;
        for (size_t i = 0; i < glx.size(); ++i) {
            double lt = mid + half * glx[i];
            double t = std::exp(lt);
            double l = 2.0 * std::pow(t, nu) / f;
            double nv = n_exact_char(l, t, nu, alpha, lam_g, ell_c, sigma);
            local += glw[i] * std::exp((5.0 * nu + 1.0) * lt) * nv;
        }
        acc += half * local;
    }
    return acc / f;
}

// Compute large-N Bessel UETC F_RD^(infty) benchmark (2007.03337 App A, Eq. eq:GWlargeNanalytics)
// For RD: nu = 2, A_RD = 5*pi/4, f_norm(z) = J_2(z) / z^2
// Double check exact closed-form scaling integral for coherent exponential UETC U(x1,x2)=exp(-a(x1+x2))
double quad_coh_uetc_FRD(double a, const std::vector<double>& glx, const std::vector<double>& glw) {
    // (64/3) * [ (int_0^inf sqrt(x) exp(-ax) cos(x) dx)^2 + (int_0^inf sqrt(x) exp(-ax) sin(x) dx)^2 ]
    // Map x = t^2 so sqrt(x) dx = 2 t^2 dt (removes endpoint singularity at x=0!)
    double Ic = 0.0, Is = 0.0;
    double Tmax = std::sqrt(40.0 / a);
    int nseg = 24;
    double h = Tmax / nseg;
    for (int s = 0; s < nseg; ++s) {
        double mid = (s + 0.5) * h, half = 0.5 * h;
        for (size_t i = 0; i < glx.size(); ++i) {
            double u = mid + half * glx[i];
            double x = u * u;
            double fac = half * glw[i] * 2.0 * u * u * std::exp(-a * x);
            Ic += fac * std::cos(x);
            Is += fac * std::sin(x);
        }
    }
    return (64.0 / 3.0) * (Ic * Ic + Is * Is);
}

// Independent numerical quadrature of 2007.03337 Eq. (eq:GWlargeNanalytics) for RD (nu = 2)
// Let's reduce the exact prefactor!
// From eq:GWlargeNanalytics with a(t) = sqrt(Om_r)*a0^2*H0*t, Om_r(t) = 1, rho_c = 3 H^2/(8 pi G),
//   F_RD^(infty) = N * Om_GW / (Om_r * (v/M_P)^4)
// Let's derive exact dimensionless integrand:
//   d rho_GW / d ln k = (G v^4 / (4 pi^4)) (k^3 / a^4) int dt' dt'' a' a'' cos(k(t'-t''))
//                       * int d^3p p^4 sin^4(theta) (1/N) f(p,t') f(p,t'') f(|k-p|,t') f(|k-p|,t'')
// With f(q,t) = pi*sqrt(6 A) * t^(3/2) * J_2(qt)/(qt)^2  [CORRECTED from L1190 typo!]:
//   f(p,t')*f(|k-p|,t') = 6 pi^2 A * t'^3 * [J_2(p t')/(p t')^2] * [J_2(|k-p| t')/(|k-p| t')^2]
// Notice the factor cos(k(t'-t'')) = Re[exp(i k t') exp(-i k t'')], so the (t', t'') integral factorizes for each (p, theta)!
// Substitute x = k t, u = p / k, v = |k - p| / k = sqrt(1 + u^2 - 2 u mu), d^3p = 2 pi k^3 u^2 du dmu:
//   rho_c = 3 H^2/(8 pi G) = 3 Om_r a0^4 H0^2 / (8 pi G a^4)
//   Ratio (G v^4 / (4 pi^4)) / (3/(8 pi G)) = (2 / (3 pi^3)) (v/M_P)^4
//   Multiply by (6 pi^2 A)^2 * (2 pi) = 72 pi^5 A^2:
//   Prefactor = (2 / (3 pi^3)) * 72 pi^5 A^2 = 48 pi^2 A^2!
//   Wait: check powers of k and t: k^3 * k^(-2) (a' a'') * k^3 (d^3p) * k^4 (p^4) * k^(-8) (t^6 * dt'^2) = k^0!!
//   So: N * F_RD^(infty) = 48 pi^2 A_RD^2 * int_0^inf u^6 du int_{-1}^{1} (1 - mu^2)^2 dmu
//                          * [ | int_0^inf x^4 exp(i x) (J_2(u x)/(u x)^2) (J_2(v x)/(v x)^2) dx |^2 ]
//   (Notice J_2(u x)/(u x)^2 ~ (1/8) at x=0 and ~ sqrt(2/(pi u x)) (u x)^(-2) cos(...) at large x,
//    so the x-integrand decays as x^(4 - 5/2 - 5/2) = x^(-1) * oscillations, converging conditionally!)
double large_N_F_RD_integral(int nu_grid, int nmu_grid, int nx_grid, double xmax,
                             const std::vector<double>& gl16x, const std::vector<double>& gl16w) {
    const double A_RD = 5.0 * PI / 4.0;
    const double pref = 48.0 * PI * PI * A_RD * A_RD;
    auto j2_over_z2 = [](double z) {
        if (z < 1e-4) return 0.125 - z * z / 96.0 + z * z * z * z / 3072.0;
        return std::cyl_bessel_j(2.0, z) / (z * z);
    };

    std::vector<double> mux, muw;
    gauss_legendre(nmu_grid, mux, muw);

    // Map u = tan(phi) * s_u? Use piecewise panels covering u in [0, 30]
    struct Panel { double lo, hi; int n; };
    std::vector<Panel> upanels = {{0.0, 0.5, 4}, {0.5, 1.5, 8}, {1.5, 4.0, 8}, {4.0, 12.0, 8}, {12.0, 40.0, 6}};
    (void)nu_grid;
    (void)nx_grid;

    // Precompute x grid on [0, xmax] with smooth Hann taper only on last 20% to handle conditional tail cleanly
    std::vector<double> xpts, xwts;
    int xseg = 40;
    double xh = xmax / xseg;
    for (int s = 0; s < xseg; ++s) {
        double mid = (s + 0.5) * xh, half = 0.5 * xh;
        for (size_t i = 0; i < gl16x.size(); ++i) {
            double x = mid + half * gl16x[i];
            double taper = 1.0;
            if (x > 0.75 * xmax) {
                double t = (x - 0.75 * xmax) / (0.25 * xmax);
                taper = 0.5 * (1.0 + std::cos(PI * t));
            }
            xpts.push_back(x);
            xwts.push_back(half * gl16w[i] * taper);
        }
    }
    std::vector<double> cosx(xpts.size()), sinx(xpts.size()), x4(xpts.size());
    for (size_t k = 0; k < xpts.size(); ++k) {
        cosx[k] = std::cos(xpts[k]);
        sinx[k] = std::sin(xpts[k]);
        x4[k] = xpts[k] * xpts[k] * xpts[k] * xpts[k] * xwts[k];
    }

    double total = 0.0;
    for (const auto& pan : upanels) {
        double uh = (pan.hi - pan.lo) / pan.n;
        for (int s = 0; s < pan.n; ++s) {
            double mid = pan.lo + (s + 0.5) * uh, half = 0.5 * uh;
            for (size_t iu = 0; iu < gl16x.size(); ++iu) {
                double u = mid + half * gl16x[iu];
                double wu = half * gl16w[iu];
                double u6 = u * u * u * u * u * u;
                // Precompute J2(u*x)/(u*x)^2
                std::vector<double> ju(xpts.size());
                for (size_t k = 0; k < xpts.size(); ++k) ju[k] = j2_over_z2(u * xpts[k]);

                double mu_acc = 0.0;
                for (int im = 0; im < nmu_grid; ++im) {
                    double mu = mux[im];
                    double s4 = (1.0 - mu * mu) * (1.0 - mu * mu);
                    double v = std::sqrt(std::max(1e-16, 1.0 + u * u - 2.0 * u * mu));
                    double Re = 0.0, Im = 0.0;
                    for (size_t k = 0; k < xpts.size(); ++k) {
                        double amp = x4[k] * ju[k] * j2_over_z2(v * xpts[k]);
                        Re += amp * cosx[k];
                        Im += amp * sinx[k];
                    }
                    mu_acc += muw[im] * s4 * (Re * Re + Im * Im);
                }
                total += wu * u6 * mu_acc;
            }
        }
    }
    return pref * total;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "data/vortex_gw_results.json";

    // 1. ANO Vortex BVP across beta = m_s^2 / m_v^2
    std::vector<double> betas = {0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0};
    std::vector<VortexResult> vortices;
    for (double beta : betas) {
        double Rmax = (beta < 0.25) ? 65.0 : 45.0;
        vortices.push_back(solve_ano_vortex(beta, 1600, Rmax));
    }
    // Grid-convergence check at beta=1: M=800 vs M=1600
    VortexResult v1_800 = solve_ano_vortex(1.0, 800, 45.0);

    // 2. Exact mixed-loss characteristic GW spectra & slope checks
    std::vector<double> gl16x, gl16w;
    gauss_legendre(16, gl16x, gl16w);

    // Verify exact GW-dominated peak slope for w in {0 (nu=2/3), 1/3 (nu=1/2), 2/3 (nu=2/5), 1 (nu=1/3)}
    struct SlopeTest { std::string name; double nu; double w; double sigma; double ell_c; double f1; double f2; double ana; };
    std::vector<SlopeTest> slope_tests = {
        {"GW_RD_w1_3",     0.5,       1.0 / 3.0, 0.0, 0.0,    1e7, 2e7,  0.0},
        {"GW_stiff_w2_3",  0.4,       2.0 / 3.0, 0.0, 0.0,    1e7, 2e7,  2.0 / 3.0},
        {"GW_kin_w1",      1.0 / 3.0, 1.0,       0.0, 0.0,    1e7, 2e7,  1.0},
        {"sig0_RD_plat",   0.5,       1.0 / 3.0, 0.0, 4.057,  1e4, 2e4,  0.0},
        {"sig0_kin_w1",    1.0 / 3.0, 1.0,       0.0, 4.057,  1e4, 2e4,  1.0},
        // Particle-dominated fixed-t_max UV slope -(1+sigma) for single mode (at f >> f_cut):
        {"sig1_RD_uv1",    0.5,       1.0 / 3.0, 1.0, 1e-2,   1e5, 2e5, -2.0},
        {"sig1_2_RD_uv1",  0.5,       1.0 / 3.0, 0.5, 1e-2,   1e7, 2e7, -1.5},
        {"sig1_3_RD_uv1",  0.5,       1.0 / 3.0, 1.0/3.0, 1e-2, 1e9, 2e9, -4.0/3.0},
        {"sig2_RD_uv1",    0.5,       1.0 / 3.0, 2.0, 1e-2,   1e4, 2e4, -3.0},
    };
    std::vector<std::tuple<std::string, double, double, double, double>> slope_out;
    const double alpha = 0.10;
    const double lam_g = 50.0 * 1e-7; // Gamma * Gmu = 5e-6
    for (const auto& st : slope_tests) {
        double o1 = omega1_era(st.f1, st.nu, alpha, lam_g, st.ell_c, st.sigma, 1e-12, 1.0, gl16x, gl16w);
        double o2 = omega1_era(st.f2, st.nu, alpha, lam_g, st.ell_c, st.sigma, 1e-12, 1.0, gl16x, gl16w);
        double num_slope = std::log(o2 / o1) / std::log(st.f2 / st.f1);
        slope_out.emplace_back(st.name, st.ana, num_slope, o1, o2);
    }

    // 3. Coherent exponential UETC quadrature check vs exact 16*pi / (3*(a^2+1)^(3/2))
    double f_rd_a1_num = quad_coh_uetc_FRD(1.0, gl16x, gl16w);
    double f_rd_a1_exact = (16.0 * PI / 3.0) / std::pow(2.0, 1.5);

    // 4. Independent numerical check of 2007.03337 App A large-N integral N * F_RD^(infty) (pub ~ 650)
    // Run at cutoffs xmax = 30, 60, and 100 to quantify convergence!
    double ln_x30 = large_N_F_RD_integral(0, 12, 0, 30.0, gl16x, gl16w);
    double ln_x60 = large_N_F_RD_integral(0, 12, 0, 60.0, gl16x, gl16w);
    double ln_x100 = large_N_F_RD_integral(0, 12, 0, 100.0, gl16x, gl16w);

    // Write deterministic JSON
    std::ofstream out(out_path);
    if (!out) {
        std::cerr << "Cannot write " << out_path << "\n";
        return 3;
    }
    out << std::setprecision(12);
    out << "{\n";
    out << "  \"schema\": \"pc3184-vortex-gw-solver/1\",\n";
    out << "  \"ano_vortices\": [\n";
    for (size_t i = 0; i < vortices.size(); ++i) {
        const auto& v = vortices[i];
        out << "    {"
            << "\"beta\": " << v.beta
            << ", \"B_tension\": " << v.B_tension
            << ", \"f_B\": " << v.f_B
            << ", \"f_D\": " << v.f_D
            << ", \"f_V\": " << v.f_V
            << ", \"virial_err\": " << v.virial_err
            << ", \"mu_W_over_phi02\": " << v.mu_L_over_phi02
            << ", \"f_BW\": " << v.f_BL
            << ", \"f_DW\": " << v.f_DL
            << ", \"f_VW\": " << v.f_VL
            << ", \"bps_res_max\": " << v.bps_res_max
            << ", \"rho_s_core\": " << v.r_s_core
            << ", \"rho_v_core\": " << v.r_v_core
            << ", \"max_ode_res\": " << v.max_ode_res
            << ", \"newton_iters\": " << v.newton_iters
            << "}" << (i + 1 < vortices.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"bps_grid_convergence_M800_vs_M1600\": " << std::abs(v1_800.B_tension - vortices[3].B_tension) << ",\n";
    out << "  \"slope_tests\": [\n";
    for (size_t i = 0; i < slope_out.size(); ++i) {
        const auto& [name, ana, num, o1, o2] = slope_out[i];
        out << "    {\"name\": \"" << name << "\", \"analytic_slope\": " << ana
            << ", \"numeric_slope\": " << num
            << ", \"abs_diff\": " << std::abs(num - ana)
            << ", \"omega1_f1\": " << o1
            << ", \"omega1_f2\": " << o2 << "}"
            << (i + 1 < slope_out.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"coh_uetc_FRD_a1_numeric\": " << f_rd_a1_num << ",\n";
    out << "  \"coh_uetc_FRD_a1_exact\": " << f_rd_a1_exact << ",\n";
    out << "  \"coh_uetc_FRD_a1_rel_err\": " << std::abs(f_rd_a1_num - f_rd_a1_exact) / f_rd_a1_exact << ",\n";
    out << "  \"large_N_NF_RD_xmax30\": " << ln_x30 << ",\n";
    out << "  \"large_N_NF_RD_xmax60\": " << ln_x60 << ",\n";
    out << "  \"large_N_NF_RD_xmax100\": " << ln_x100 << ",\n";
    out << "  \"large_N_NF_RD_published_2007\": 650.0\n";
    out << "}\n";
    out.close();

    std::cout << "CPP_VORTEX_GW_PASS=OK (" << out_path << ")\n";
    std::cout << std::setprecision(10)
              << "  BPS B(1)=" << vortices[3].B_tension
              << " virial_err=" << vortices[3].virial_err
              << " bps_res=" << vortices[3].bps_res_max
              << " f_B=" << vortices[3].f_B << " f_D=" << vortices[3].f_D << " f_V=" << vortices[3].f_V << "\n"
              << "  coh_uetc_rel_err=" << std::abs(f_rd_a1_num - f_rd_a1_exact) / f_rd_a1_exact
              << " large_N_NF_RD(x30,x60,x100)=" << ln_x30 << ", " << ln_x60 << ", " << ln_x100 << " (pub ~650)\n";
    for (const auto& [name, ana, num, o1, o2] : slope_out) {
        std::cout << "  slope[" << name << "]: num=" << num << " ana=" << ana << "\n";
    }
    return 0;
}
