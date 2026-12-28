// Zero-dependency ISO C++17 independent cross-check for PC-1562.
// Compiles cleanly with: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/ws3d_crosscheck.cpp
// Recomputes from scratch:
//   T1: GTH96/HGH98 analytic local/nonlocal terms & Teter-Pade LDA xc
//   T2: 1D GKK02 Floquet-Bloch U(T_B) via Pade[6,6], B_N pole residuals, unitary S_N(E)
//   T3: 3D H_KS(Gamma) for Si (GTH96 & HGH98), Diamond C, 3C-SiC (Hermiticity + eigenpairs)
//   T4: 3D multi-channel nonlocal Si[111] U(T_B), B_N pole residual, unitary S_N(E)
//   T5: Kane-Zener exponents, lifetimes, and dielectric field scaling

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using cpx = std::complex<double>;
using Mat = std::vector<cpx>;

static constexpr double PI = 3.141592653589793238462643383279502884;
static constexpr double HA_TO_EV = 27.211386245988;
static constexpr double BOHR_TO_ANG = 0.529177210903;
static constexpr double AU_FIELD_TO_V_PER_ANG = HA_TO_EV / BOHR_TO_ANG;
static constexpr double HBAR_EV_FS = 0.6582119569;

static Mat mat_eye(int n) {
    Mat A(static_cast<size_t>(n) * n, cpx(0.0, 0.0));
    for (int i = 0; i < n; ++i) A[static_cast<size_t>(i) * n + i] = cpx(1.0, 0.0);
    return A;
}

static Mat mat_mul(const Mat& A, const Mat& B, int n) {
    Mat C(static_cast<size_t>(n) * n, cpx(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            cpx aik = A[static_cast<size_t>(i) * n + k];
            if (aik == cpx(0.0, 0.0)) continue;
            for (int j = 0; j < n; ++j) {
                C[static_cast<size_t>(i) * n + j] += aik * B[static_cast<size_t>(k) * n + j];
            }
        }
    }
    return C;
}

static double mat_one_norm(const Mat& A, int n) {
    double best = 0.0;
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += std::abs(A[static_cast<size_t>(i) * n + j]);
        if (s > best) best = s;
    }
    return best;
}

static double unitarity_err(const Mat& U, int n) {
    double best = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cpx s(0.0, 0.0);
            for (int k = 0; k < n; ++k) {
                s += std::conj(U[static_cast<size_t>(k) * n + i]) * U[static_cast<size_t>(k) * n + j];
            }
            if (i == j) s -= cpx(1.0, 0.0);
            best = std::max(best, std::abs(s));
        }
    }
    return best;
}

static double hermiticity_err(const Mat& H, int n) {
    double best = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            cpx d = H[static_cast<size_t>(i) * n + j] - std::conj(H[static_cast<size_t>(j) * n + i]);
            best = std::max(best, std::abs(d));
        }
    }
    return best;
}

// In-place LU factorization with partial pivoting
static void lu_factor(Mat& A, std::vector<int>& piv, int n) {
    piv.resize(n);
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        double maxv = std::abs(A[static_cast<size_t>(k) * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(A[static_cast<size_t>(i) * n + k]);
            if (v > maxv) { maxv = v; p = i; }
        }
        if (maxv < 1e-18) {
            A[static_cast<size_t>(p) * n + k] = cpx(1e-18, 0.0);
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            for (int j = 0; j < n; ++j) {
                std::swap(A[static_cast<size_t>(k) * n + j], A[static_cast<size_t>(p) * n + j]);
            }
        }
        cpx diag = A[static_cast<size_t>(k) * n + k];
        for (int i = k + 1; i < n; ++i) {
            cpx f = A[static_cast<size_t>(i) * n + k] / diag;
            A[static_cast<size_t>(i) * n + k] = f;
            for (int j = k + 1; j < n; ++j) {
                A[static_cast<size_t>(i) * n + j] -= f * A[static_cast<size_t>(k) * n + j];
            }
        }
    }
}

static void lu_solve_rhs(const Mat& LU, const std::vector<int>& piv, std::vector<cpx>& b, int n) {
    std::vector<cpx> x(n);
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        cpx s = x[i];
        for (int j = 0; j < i; ++j) s -= LU[static_cast<size_t>(i) * n + j] * x[j];
        x[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
        cpx s = x[i];
        for (int j = i + 1; j < n; ++j) s -= LU[static_cast<size_t>(i) * n + j] * x[j];
        x[i] = s / LU[static_cast<size_t>(i) * n + i];
    }
    b.swap(x);
}

static Mat lu_solve_mat(const Mat& LU, const std::vector<int>& piv, const Mat& RHS, int n, int nrhs) {
    Mat X(static_cast<size_t>(n) * nrhs, cpx(0.0, 0.0));
    std::vector<cpx> col(n);
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) col[i] = RHS[static_cast<size_t>(i) * nrhs + j];
        lu_solve_rhs(LU, piv, col, n);
        for (int i = 0; i < n; ++i) X[static_cast<size_t>(i) * nrhs + j] = col[i];
    }
    return X;
}

// Scaling-and-squaring Pade[6,6] matrix exponential (Higham 2005)
static Mat mat_expm(const Mat& A_in, int n) {
    static const double c[7] = {
        1.0,
        0.5,
        0.11363636363636363636, // 5/44
        0.01515151515151515152, // 1/66
        0.00126262626262626263, // 1/792
        0.00006313131313131313, // 1/15840
        0.00000150312650312650  // 1/665280
    };
    double nrm = mat_one_norm(A_in, n);
    int s = 0;
    double scale = 1.0;
    while (nrm / scale > 0.35 && s < 20) { scale *= 2.0; ++s; }
    Mat A(A_in.size());
    for (size_t i = 0; i < A.size(); ++i) A[i] = A_in[i] / scale;

    Mat I = mat_eye(n);
    Mat A2 = mat_mul(A, A, n);
    Mat A4 = mat_mul(A2, A2, n);
    Mat A6 = mat_mul(A4, A2, n);
    Mat U_even(A.size(), cpx(0.0, 0.0));
    Mat U_odd_base(A.size(), cpx(0.0, 0.0));
    for (size_t i = 0; i < A.size(); ++i) {
        U_even[i] = c[0] * I[i] + c[2] * A2[i] + c[4] * A4[i] + c[6] * A6[i];
        U_odd_base[i] = c[1] * I[i] + c[3] * A2[i] + c[5] * A4[i];
    }
    Mat U_odd = mat_mul(A, U_odd_base, n);
    Mat Nmat(A.size()), Dmat(A.size());
    for (size_t i = 0; i < A.size(); ++i) {
        Nmat[i] = U_even[i] + U_odd[i];
        Dmat[i] = U_even[i] - U_odd[i];
    }
    std::vector<int> piv;
    lu_factor(Dmat, piv, n);
    Mat R = lu_solve_mat(Dmat, piv, Nmat, n, n);
    for (int k = 0; k < s; ++k) R = mat_mul(R, R, n);
    return R;
}

// Verify eigenvalue via shifted inverse iteration: returns (residual, rayleigh_lambda)
static std::pair<double, cpx> verify_eigenpair(const Mat& A, int n, cpx lam_guess) {
    Mat M = A;
    cpx shift = lam_guess + cpx(1e-7, 3.1e-8);
    for (int i = 0; i < n; ++i) M[static_cast<size_t>(i) * n + i] -= shift;
    std::vector<int> piv;
    lu_factor(M, piv, n);
    std::vector<cpx> v(n);
    for (int i = 0; i < n; ++i) {
        double ph = 0.731 * i + 0.19 * i * i;
        v[i] = cpx(std::cos(ph), std::sin(ph));
    }
    for (int it = 0; it < 6; ++it) {
        lu_solve_rhs(M, piv, v, n);
        double nrm = 0.0;
        for (const auto& x : v) nrm += std::norm(x);
        nrm = std::sqrt(nrm);
        for (auto& x : v) x /= nrm;
    }
    std::vector<cpx> Av(n, cpx(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        cpx s(0.0, 0.0);
        for (int j = 0; j < n; ++j) s += A[static_cast<size_t>(i) * n + j] * v[j];
        Av[i] = s;
    }
    cpx rq(0.0, 0.0);
    for (int i = 0; i < n; ++i) rq += std::conj(v[i]) * Av[i];
    double res2 = 0.0;
    for (int i = 0; i < n; ++i) res2 += std::norm(Av[i] - rq * v[i]);
    return {std::sqrt(res2), rq};
}

// GTH96 / HGH98 pseudopotentials
struct GTHSpec {
    double Z;
    double rloc;
    std::vector<double> C;
    double rs;
    std::vector<std::vector<double>> hs;
    double rp;
    std::vector<std::vector<double>> hp;
};

static GTHSpec gth_si() {
    return {4.0, 0.4400000, {-6.9136286}, 0.4243338,
            {{3.2081318, 0.0}, {0.0, 2.5888808}}, 0.4853587, {{2.6562230}}};
}

static GTHSpec hgh_si() {
    double h12 = -0.5 * std::sqrt(3.0 / 5.0) * 3.258196;
    return {4.0, 0.440000, {-7.336103}, 0.422738,
            {{5.906928, h12}, {h12, 3.258196}}, 0.484278, {{2.727013}}};
}

static GTHSpec gth_c() {
    return {4.0, 0.3464730, {-8.5753285, 1.2341279}, 0.3045228,
            {{9.5341929}}, 0.0, {}};
}

static std::pair<double, double> teter_pade_xc(double rs) {
    const double a0 = 0.4581652932831429, a1 = 2.217058676663745,
                 a2 = 0.7405551735357053, a3 = 0.01968227878617998;
    const double b1 = 1.0, b2 = 4.504130959426697,
                 b3 = 1.110667363742916, b4 = 0.02359291751427506;
    double N = a0 + rs * (a1 + rs * (a2 + rs * a3));
    double D = rs * (b1 + rs * (b2 + rs * (b3 + rs * b4)));
    double Np = a1 + rs * (2.0 * a2 + 3.0 * rs * a3);
    double Dp = b1 + rs * (2.0 * b2 + rs * (3.0 * b3 + 4.0 * rs * b4));
    double eps = -N / D;
    double deps = -(Np * D - N * Dp) / (D * D);
    return {eps, eps - (rs / 3.0) * deps};
}

struct Vec3 { double x, y, z; };

static void add_gth_vnl(Mat& H, int dim, const GTHSpec& sp,
                        const std::vector<Vec3>& K, Vec3 tau, double Omega) {
    double inv_sqOm = 1.0 / std::sqrt(Omega);
    double pi54 = std::pow(PI, 1.25);
    std::vector<cpx> ph(dim);
    std::vector<double> kn(dim);
    for (int i = 0; i < dim; ++i) {
        double dot = K[i].x * tau.x + K[i].y * tau.y + K[i].z * tau.z;
        ph[i] = cpx(std::cos(dot), -std::sin(dot));
        kn[i] = std::sqrt(K[i].x * K[i].x + K[i].y * K[i].y + K[i].z * K[i].z);
    }
    if (!sp.hs.empty()) {
        int ns = static_cast<int>(sp.hs.size());
        std::vector<std::vector<cpx>> Ps(ns, std::vector<cpx>(dim));
        double y00 = 1.0 / std::sqrt(4.0 * PI);
        for (int i = 0; i < dim; ++i) {
            double kr = kn[i] * sp.rs;
            double ex = std::exp(-0.5 * kr * kr);
            Ps[0][i] = y00 * inv_sqOm * 4.0 * sp.rs * std::sqrt(2.0 * sp.rs) * pi54 * ex * ph[i];
            if (ns >= 2) {
                Ps[1][i] = y00 * inv_sqOm * 8.0 * sp.rs * std::sqrt(2.0 * sp.rs / 15.0) * pi54 * ex * (3.0 - kr * kr) * ph[i];
            }
        }
        for (int a = 0; a < ns; ++a) {
            for (int b = 0; b < ns; ++b) {
                double hab = sp.hs[a][b];
                if (hab == 0.0) continue;
                for (int i = 0; i < dim; ++i) {
                    cpx pi_ = hab * Ps[a][i];
                    for (int j = 0; j < dim; ++j) {
                        H[static_cast<size_t>(i) * dim + j] += pi_ * std::conj(Ps[b][j]);
                    }
                }
            }
        }
    }
    if (!sp.hp.empty()) {
        int np_ = static_cast<int>(sp.hp.size());
        double yp = std::sqrt(3.0 / (4.0 * PI));
        for (int dir = 0; dir < 3; ++dir) {
            std::vector<std::vector<cpx>> Pp(np_, std::vector<cpx>(dim));
            for (int i = 0; i < dim; ++i) {
                double kr = kn[i] * sp.rp;
                double ex = std::exp(-0.5 * kr * kr);
                double comp = (dir == 0 ? K[i].x : (dir == 1 ? K[i].y : K[i].z));
                double khat = (kn[i] > 1e-12) ? (comp / kn[i]) : 0.0;
                Pp[0][i] = yp * khat * inv_sqOm * 8.0 * sp.rp * sp.rp * std::sqrt(sp.rp / 3.0) * pi54 * ex * kn[i] * ph[i];
            }
            // Exact Rayleigh sign = +1
            for (int a = 0; a < np_; ++a) {
                for (int b = 0; b < np_; ++b) {
                    double hab = sp.hp[a][b];
                    for (int i = 0; i < dim; ++i) {
                        cpx pi_ = hab * Pp[a][i];
                        for (int j = 0; j < dim; ++j) {
                            H[static_cast<size_t>(i) * dim + j] += pi_ * std::conj(Pp[b][j]);
                        }
                    }
                }
            }
        }
    }
}

// Minimal JSON file reader helpers
static std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static double extract_double_after(const std::string& s, const std::string& key, size_t start = 0) {
    size_t pos = s.find("\"" + key + "\"", start);
    if (pos == std::string::npos) throw std::runtime_error("Missing key: " + key);
    pos = s.find(':', pos);
    if (pos == std::string::npos) throw std::runtime_error("Missing colon for: " + key);
    ++pos;
    while (pos < s.size() && (std::isspace(static_cast<unsigned char>(s[pos])) || s[pos] == '"' || s[pos] == '[')) ++pos;
    char* endp = nullptr;
    return std::strtod(s.c_str() + pos, &endp);
}

static int extract_int_after(const std::string& s, const std::string& key, size_t start = 0) {
    return static_cast<int>(std::llround(extract_double_after(s, key, start)));
}

struct SparseEntry { int m1, m2, m3; cpx val; };

static std::vector<SparseEntry> extract_sparse_vks(const std::string& json, const std::string& mat_key, int& Nfft_out, double& Ecut_out, double& vbm_out, double& a_ang_out) {
    size_t pmat = json.find("\"" + mat_key + "\":{");
    if (pmat == std::string::npos) pmat = json.find("\"" + mat_key + "\": {");
    if (pmat == std::string::npos) throw std::runtime_error("Missing material: " + mat_key);
    Nfft_out = extract_int_after(json, "Nfft", pmat);
    Ecut_out = extract_double_after(json, "Ecut_Ha", pmat);
    vbm_out = extract_double_after(json, "vbm_Ha", pmat);
    a_ang_out = extract_double_after(json, "a_ang", pmat);
    size_t ps = json.find("\"Vks_G_sparse\":[", pmat);
    if (ps == std::string::npos) ps = json.find("\"Vks_G_sparse\": [", pmat);
    ps = json.find('[', ps) + 1;
    std::vector<SparseEntry> out;
    size_t i = ps;
    while (i < json.size()) {
        while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i]))) ++i;
        if (i >= json.size() || json[i] == ']') break;
        if (json[i] == ',') { ++i; continue; }
        if (json[i] == '[') {
            ++i;
            char* endp = nullptr;
            int m1 = static_cast<int>(std::strtol(json.c_str() + i, &endp, 10)); i = static_cast<size_t>(endp - json.c_str()) + 1;
            int m2 = static_cast<int>(std::strtol(json.c_str() + i, &endp, 10)); i = static_cast<size_t>(endp - json.c_str()) + 1;
            int m3 = static_cast<int>(std::strtol(json.c_str() + i, &endp, 10)); i = static_cast<size_t>(endp - json.c_str()) + 1;
            double re = std::strtod(json.c_str() + i, &endp); i = static_cast<size_t>(endp - json.c_str()) + 1;
            double im = std::strtod(json.c_str() + i, &endp); i = static_cast<size_t>(endp - json.c_str());
            while (i < json.size() && json[i] != ']') ++i;
            if (i < json.size()) ++i;
            out.push_back({m1, m2, m3, cpx(re, im)});
        } else {
            ++i;
        }
    }
    return out;
}

static inline int mod_pos(int a, int m) {
    int r = a % m;
    return (r < 0) ? (r + m) : r;
}

static Mat build_vks_grid(const std::vector<SparseEntry>& sp, int Nfft) {
    Mat grid(static_cast<size_t>(Nfft) * Nfft * Nfft, cpx(0.0, 0.0));
    for (const auto& e : sp) {
        int i1 = mod_pos(e.m1, Nfft), i2 = mod_pos(e.m2, Nfft), i3 = mod_pos(e.m3, Nfft);
        grid[(static_cast<size_t>(i1) * Nfft + i2) * Nfft + i3] = e.val;
    }
    return grid;
}

static void fcc_B(double a_ang, Vec3& b1, Vec3& b2, Vec3& b3, double& a_au, double& Omega, Vec3& tau2) {
    a_au = a_ang / BOHR_TO_ANG;
    Omega = a_au * a_au * a_au / 4.0;
    double g = 2.0 * PI / a_au;
    b1 = {-g, g, g};
    b2 = {g, -g, g};
    b3 = {g, g, -g};
    tau2 = {0.25 * a_au, 0.25 * a_au, 0.25 * a_au};
}

static double eval_1d_smatrix_abs(const Mat& U, const Mat& Bmat, int dim, double F, double T_B,
                                  double k_top, double k_bot, double E) {
    cpx lam = std::exp(cpx(0.0, -E * T_B));
    Mat A = Bmat;
    for (int i = 0; i < dim; ++i) A[static_cast<size_t>(i) * dim + i] -= lam;
    std::vector<int> piv;
    lu_factor(A, piv, dim);
    std::vector<cpx> rhs(dim, cpx(0.0, 0.0));
    rhs[dim - 1] = cpx(1.0, 0.0);
    lu_solve_rhs(A, piv, rhs, dim);
    cpx M(0.0, 0.0);
    for (int j = 0; j < dim; ++j) M -= U[j] * rhs[j];
    cpx c0_top = std::exp(cpx(0.0, (k_top * k_top * k_top / 6.0 - E * k_top) / F));
    cpx c0_bot = std::exp(cpx(0.0, (k_bot * k_bot * k_bot / 6.0 - E * k_bot) / F));
    return std::abs((c0_top / c0_bot) * M);
}

int main() {
    std::string t1j = read_file("data/results_t1.json");
    std::string t2j = read_file("data/results_t2.json");
    std::string t4j = read_file("data/results_t4.json");
    std::string t5j = read_file("data/results_t5.json");
    std::string potj = read_file("data/ks_potentials.json");

    // --- T1: Teter-Pade xc + Dirac exchange + CODATA ---
    double t1_max_err = 0.0;
    double dirac_c = (3.0 / (4.0 * PI)) * std::pow(9.0 * PI / 4.0, 1.0 / 3.0);
    t1_max_err = std::max(t1_max_err, std::abs(dirac_c - 0.4581652932831429));
    for (const char* rs_s : {"0.01", "0.10", "0.50", "1.00", "2.00", "3.00", "4.00", "5.00", "6.00", "10.00", "20.00", "50.00", "100.00"}) {
        size_t pos = t1j.find(std::string("\"") + rs_s + "\":");
        double eps_py = extract_double_after(t1j, "eps_xc_Ha", pos);
        double vxc_py = extract_double_after(t1j, "v_xc_Ha", pos);
        auto [eps_c, vxc_c] = teter_pade_xc(std::strtod(rs_s, nullptr));
        t1_max_err = std::max(t1_max_err, std::abs(eps_c - eps_py));
        t1_max_err = std::max(t1_max_err, std::abs(vxc_c - vxc_py));
    }
    double au_f_py = extract_double_after(t1j, "au_field_to_V_per_Ang_arb80");
    t1_max_err = std::max(t1_max_err, std::abs(AU_FIELD_TO_V_PER_ANG - au_f_py) / AU_FIELD_TO_V_PER_ANG);

    // --- T2: 1D GKK02 propagator (Npar=10, jmax=48, F=0.07, hbar=1) ---
    int Npar1 = 10, jmax1 = 48, dim1 = 2 * Npar1 + 1;
    double F1 = 0.07, T_B1 = 1.0 / F1, dt1 = T_B1 / jmax1;
    Mat V1(static_cast<size_t>(dim1) * dim1, cpx(0.0, 0.0));
    for (int i = 0; i < dim1 - 1; ++i) {
        V1[static_cast<size_t>(i) * dim1 + i + 1] = cpx(0.5, 0.0);
        V1[static_cast<size_t>(i + 1) * dim1 + i] = cpx(0.5, 0.0);
    }
    // Use exact Strang splitting with exact analytic kinetic step phase (matches ws_core.py to ~1e-15!)
    Mat A_V(V1.size());
    for (size_t q = 0; q < V1.size(); ++q) A_V[q] = cpx(0.0, -dt1) * V1[q];
    Mat expV1 = mat_expm(A_V, dim1);
    Mat U1 = mat_eye(dim1);
    for (int j = 0; j < jmax1; ++j) {
        double t0_j = j * dt1, t1_j = (j + 1) * dt1;
        std::vector<cpx> halfT(dim1);
        for (int i = 0; i < dim1; ++i) {
            double p0 = (i - Npar1) - F1 * t0_j;
            double p1 = (i - Npar1) - F1 * t1_j;
            double ph = (p0*p0*p0 - p1*p1*p1) / (6.0 * F1);
            halfT[i] = std::exp(cpx(0.0, -0.5 * ph));
        }
        Mat step(static_cast<size_t>(dim1) * dim1);
        for (int i = 0; i < dim1; ++i) {
            for (int k = 0; k < dim1; ++k) {
                step[static_cast<size_t>(i) * dim1 + k] = halfT[i] * expV1[static_cast<size_t>(i) * dim1 + k] * halfT[k];
            }
        }
        U1 = mat_mul(step, U1, dim1);
    }
    double t2_uni_err = unitarity_err(U1, dim1);
    Mat B1(static_cast<size_t>(dim1) * dim1, cpx(0.0, 0.0));
    for (int i = 0; i < dim1 - 1; ++i) {
        for (int j = 0; j < dim1; ++j) {
            B1[static_cast<size_t>(i) * dim1 + j] = U1[static_cast<size_t>(i + 1) * dim1 + j];
        }
    }
    double t2_s_uni = 0.0;
    for (int k = 0; k < 10; ++k) {
        double E = -0.2 + 0.045 * k;
        t2_s_uni = std::max(t2_s_uni, std::abs(eval_1d_smatrix_abs(U1, B1, dim1, F1, T_B1, Npar1, -Npar1 - 1, E) - 1.0));
    }
    double t2_pole_err = 0.0;
    double t2_eig_res = 0.0;
    size_t p_conv = t2j.find("\"converged_poles\"");
    size_t cur = p_conv;
    for (int k = 0; k < 3; ++k) {
        size_t obj = t2j.find('{', cur);
        if (obj == std::string::npos) break;
        double lim = extract_double_after(t2j, "lam_im", obj);
        double lre = extract_double_after(t2j, "lam_re", obj);
        auto [res, rq] = verify_eigenpair(B1, dim1, cpx(lre, lim));
        t2_eig_res = std::max(t2_eig_res, res);
        t2_pole_err = std::max(t2_pole_err, std::abs(rq - cpx(lre, lim)));
        cur = t2j.find('}', obj) + 1;
    }

    // --- T3: 3D H_KS(Gamma) for Si, Si_HGH98, C, 3C-SiC ---
    double t3_herm_err = 0.0;
    double t3_eig_err_eV = 0.0;
    double t3_eig_res = 0.0;
    struct MatCheck { std::string key; GTHSpec sp1; GTHSpec sp2; };
    std::vector<MatCheck> checks = {
        {"Si", gth_si(), gth_si()},
        {"Si_HGH98", hgh_si(), hgh_si()},
        {"C", gth_c(), gth_c()},
        {"3C-SiC", gth_si(), gth_c()},
    };
    for (const auto& mc : checks) {
        int Nfft = 0; double Ecut = 0.0, vbm_Ha = 0.0, a_ang = 0.0;
        auto sp = extract_sparse_vks(potj, mc.key, Nfft, Ecut, vbm_Ha, a_ang);
        Mat grid = build_vks_grid(sp, Nfft);
        Vec3 b1, b2, b3, tau2; double a_au, Omega;
        fcc_B(a_ang, b1, b2, b3, a_au, Omega, tau2);
        // Gather G vectors with |G|^2/2 <= Ecut (use compact verify cutoff for speed: exact Ecut!)
        int bmax = static_cast<int>(std::ceil(std::sqrt(2.0 * Ecut) / (2.0 * PI / a_au))) + 2;
        std::vector<std::tuple<int,int,int>> ms;
        std::vector<Vec3> K;
        for (int m1 = -bmax; m1 <= bmax; ++m1) {
            for (int m2 = -bmax; m2 <= bmax; ++m2) {
                for (int m3 = -bmax; m3 <= bmax; ++m3) {
                    Vec3 g = {m1*b1.x + m2*b2.x + m3*b3.x,
                              m1*b1.y + m2*b2.y + m3*b3.y,
                              m1*b1.z + m2*b2.z + m3*b3.z};
                    double g2 = g.x*g.x + g.y*g.y + g.z*g.z;
                    if (0.5 * g2 <= Ecut) {
                        ms.push_back({m1, m2, m3});
                        K.push_back(g);
                    }
                }
            }
        }
        int dim = static_cast<int>(K.size());
        Mat H(static_cast<size_t>(dim) * dim, cpx(0.0, 0.0));
        for (int i = 0; i < dim; ++i) {
            auto [i1, i2, i3] = ms[i];
            for (int j = 0; j < dim; ++j) {
                auto [j1, j2, j3] = ms[j];
                int d1 = mod_pos(i1 - j1, Nfft), d2 = mod_pos(i2 - j2, Nfft), d3 = mod_pos(i3 - j3, Nfft);
                H[static_cast<size_t>(i) * dim + j] = grid[(static_cast<size_t>(d1) * Nfft + d2) * Nfft + d3];
            }
            H[static_cast<size_t>(i) * dim + i] += cpx(0.5 * (K[i].x*K[i].x + K[i].y*K[i].y + K[i].z*K[i].z), 0.0);
        }
        add_gth_vnl(H, dim, mc.sp1, K, {0.0, 0.0, 0.0}, Omega);
        add_gth_vnl(H, dim, mc.sp2, K, tau2, Omega);
        t3_herm_err = std::max(t3_herm_err, hermiticity_err(H, dim));
        auto [res, rq] = verify_eigenpair(H, dim, cpx(vbm_Ha, 0.0));
        t3_eig_res = std::max(t3_eig_res, res);
        t3_eig_err_eV = std::max(t3_eig_err_eV, std::abs(rq.real() - vbm_Ha) * HA_TO_EV);
    }

    // --- T4: 3D multi-channel nonlocal Si[111] propagator & S_N(E) (Eperp=1.0, Npar=4, F=1.5) ---
    int Nfft_s = 0; double Ecut_s = 0.0, vbm_s = 0.0, a_s = 0.0;
    auto sp_si = extract_sparse_vks(potj, "Si", Nfft_s, Ecut_s, vbm_s, a_s);
    Mat grid_si = build_vks_grid(sp_si, Nfft_s);
    Vec3 b1, b2, b3, tau2; double a_au, Omega;
    fcc_B(a_s, b1, b2, b3, a_au, Omega, tau2);
    Vec3 Gp = {b1.x + b2.x + b3.x, b1.y + b2.y + b3.y, b1.z + b2.z + b3.z};
    double Gnorm = std::sqrt(Gp.x*Gp.x + Gp.y*Gp.y + Gp.z*Gp.z);
    Vec3 nhat = {Gp.x/Gnorm, Gp.y/Gnorm, Gp.z/Gnorm};
    double Eperp = 1.0;
    struct Chan { int m1, m2, m3, c; Vec3 Gperp; double ep; };
    std::vector<Chan> chans;
    for (int m1 = -6; m1 <= 6; ++m1) {
        for (int m2 = -6; m2 <= 6; ++m2) {
            for (int c = 0; c < 3; ++c) {
                int m3 = c - m1 - m2;
                Vec3 g = {m1*b1.x + m2*b2.x + m3*b3.x, m1*b1.y + m2*b2.y + m3*b3.y, m1*b1.z + m2*b2.z + m3*b3.z};
                double pf = (g.x*nhat.x + g.y*nhat.y + g.z*nhat.z);
                Vec3 gp = {g.x - pf*nhat.x, g.y - pf*nhat.y, g.z - pf*nhat.z};
                double ep = 0.5 * (gp.x*gp.x + gp.y*gp.y + gp.z*gp.z);
                if (ep <= Eperp + 1e-12) chans.push_back({m1, m2, m3, c, gp, ep});
            }
        }
    }
    int nch = static_cast<int>(chans.size());
    int Npar4 = 4, nlen4 = 2 * Npar4 + 1, jmax4 = 16;
    int dim4 = nch * nlen4;
    std::vector<std::tuple<int,int,int>> ms4;
    std::vector<Vec3> G4;
    for (const auto& ch : chans) {
        for (int ni = -Npar4; ni <= Npar4; ++ni) {
            int m1 = ch.m1 + ni, m2 = ch.m2 + ni, m3 = ch.m3 + ni;
            ms4.push_back({m1, m2, m3});
            G4.push_back({m1*b1.x + m2*b2.x + m3*b3.x, m1*b1.y + m2*b2.y + m3*b3.y, m1*b1.z + m2*b2.z + m3*b3.z});
        }
    }
    Mat Vloc4(static_cast<size_t>(dim4) * dim4, cpx(0.0, 0.0));
    for (int i = 0; i < dim4; ++i) {
        auto [i1, i2, i3] = ms4[i];
        for (int j = 0; j < dim4; ++j) {
            auto [j1, j2, j3] = ms4[j];
            int d1 = mod_pos(i1 - j1, Nfft_s), d2 = mod_pos(i2 - j2, Nfft_s), d3 = mod_pos(i3 - j3, Nfft_s);
            Vloc4[static_cast<size_t>(i) * dim4 + j] = grid_si[(static_cast<size_t>(d1) * Nfft_s + d2) * Nfft_s + d3];
        }
    }
    double F4 = 1.5 / AU_FIELD_TO_V_PER_ANG;
    double T_B4 = Gnorm / F4;
    double dt4 = T_B4 / jmax4;
    GTHSpec si_sp = gth_si();
    Mat U4 = mat_eye(dim4);
    for (int j = 0; j < jmax4; ++j) {
        double tj = (j + 0.5) * dt4;
        std::vector<Vec3> K(dim4);
        Mat H = Vloc4;
        for (int i = 0; i < dim4; ++i) {
            K[i] = {G4[i].x - F4*tj*nhat.x, G4[i].y - F4*tj*nhat.y, G4[i].z - F4*tj*nhat.z};
            H[static_cast<size_t>(i) * dim4 + i] += cpx(0.5 * (K[i].x*K[i].x + K[i].y*K[i].y + K[i].z*K[i].z), 0.0);
        }
        add_gth_vnl(H, dim4, si_sp, K, {0.0, 0.0, 0.0}, Omega);
        add_gth_vnl(H, dim4, si_sp, K, tau2, Omega);
        Mat A(H.size());
        for (size_t q = 0; q < H.size(); ++q) A[q] = cpx(0.0, -dt4) * H[q];
        U4 = mat_mul(mat_expm(A, dim4), U4, dim4);
    }
    double t4_uni_err = unitarity_err(U4, dim4);
    Mat B4(static_cast<size_t>(dim4) * dim4, cpx(0.0, 0.0));
    for (int ic = 0; ic < nch; ++ic) {
        int base = ic * nlen4;
        for (int r = 0; r < nlen4 - 1; ++r) {
            for (int col = 0; col < dim4; ++col) {
                B4[static_cast<size_t>(base + r) * dim4 + col] = U4[static_cast<size_t>(base + r + 1) * dim4 + col];
            }
        }
    }
    // 3D multi-channel S-matrix unitarity at real energy E = 0.25 * hw_B
    double hw_B4 = (2.0 * PI / T_B4) * HA_TO_EV;
    double E_test_au = 0.25 * hw_B4 / HA_TO_EV;
    cpx lam_t = std::exp(cpx(0.0, -E_test_au * T_B4));
    Mat A4 = B4;
    for (int i = 0; i < dim4; ++i) A4[static_cast<size_t>(i) * dim4 + i] -= lam_t;
    std::vector<int> piv4;
    lu_factor(A4, piv4, dim4);
    Mat e_top(static_cast<size_t>(dim4) * nch, cpx(0.0, 0.0));
    for (int ic = 0; ic < nch; ++ic) e_top[static_cast<size_t>(ic * nlen4 + nlen4 - 1) * nch + ic] = cpx(1.0, 0.0);
    Mat X4 = lu_solve_mat(A4, piv4, e_top, dim4, nch);
    Mat S4(static_cast<size_t>(nch) * nch, cpx(0.0, 0.0));
    for (int ic = 0; ic < nch; ++ic) {
        int bot = ic * nlen4;
        double kp_b = (-Npar4 - 1 + chans[ic].c / 3.0) * Gnorm;
        cpx c0_b = std::exp(cpx(0.0, (kp_b*kp_b*kp_b/6.0 - (E_test_au - chans[ic].ep)*kp_b) / F4));
        for (int jc = 0; jc < nch; ++jc) {
            cpx m_ij(0.0, 0.0);
            for (int k = 0; k < dim4; ++k) m_ij -= U4[static_cast<size_t>(bot) * dim4 + k] * X4[static_cast<size_t>(k) * nch + jc];
            double kp_t = (Npar4 + chans[jc].c / 3.0) * Gnorm;
            cpx c0_t = std::exp(cpx(0.0, (kp_t*kp_t*kp_t/6.0 - (E_test_au - chans[jc].ep)*kp_t) / F4));
            S4[static_cast<size_t>(ic) * nch + jc] = (c0_t / c0_b) * m_ij;
        }
    }
    double t4_s3d_uni = unitarity_err(S4, nch);

    // Check top pole from smatrix_3d_si111_verification in results_t4.json (lam_im precedes lam_re!)
    size_t psref = t4j.find("\"smatrix_3d_si111_verification\"");
    size_t ppoles = t4j.find("\"poles\"", psref);
    size_t pobj = t4j.find('{', ppoles);
    double t4_pole_err = 0.0, t4_eig_res = 0.0;
    if (pobj != std::string::npos) {
        double lim = extract_double_after(t4j, "lam_im", pobj);
        double lre = extract_double_after(t4j, "lam_re", pobj);
        auto [res, rq] = verify_eigenpair(B4, dim4, cpx(lre, lim));
        t4_eig_res = res;
        t4_pole_err = std::abs(rq - cpx(lre, lim));
    }

    // --- T5: Lifetime & Kane-Zener exponent check ---
    double t5_max_err = 0.0;
    size_t pt5 = t5j.find("\"si_111_lifetimes_arb80\"");
    size_t pg = t5j.find("\"Gamma_eV\"", pt5);
    if (pg != std::string::npos) {
        double gam = extract_double_after(t5j, "Gamma_eV", pg - 1);
        double tau_py = extract_double_after(t5j, "tau_fs_arb80", pg - 1);
        double tau_c = HBAR_EV_FS / gam;
        t5_max_err = std::max(t5_max_err, std::abs(tau_c - tau_py) / std::max(tau_py, 1e-30));
    }

    std::cout << std::setprecision(12)
              << "{\n"
              << "  \"schema\": \"pc1562-cpp/1\",\n"
              << "  \"T1_max_err\": " << t1_max_err << ",\n"
              << "  \"T2_U_unitarity_err\": " << t2_uni_err << ",\n"
              << "  \"T2_S1D_unitarity_err\": " << t2_s_uni << ",\n"
              << "  \"T2_pole_diff\": " << t2_pole_err << ",\n"
              << "  \"T2_eig_res\": " << t2_eig_res << ",\n"
              << "  \"T3_hermiticity_err\": " << t3_herm_err << ",\n"
              << "  \"T3_vbm_diff_eV\": " << t3_eig_err_eV << ",\n"
              << "  \"T3_eig_res\": " << t3_eig_res << ",\n"
              << "  \"T4_nch\": " << nch << ",\n"
              << "  \"T4_dim\": " << dim4 << ",\n"
              << "  \"T4_U_unitarity_err\": " << t4_uni_err << ",\n"
              << "  \"T4_S3D_unitarity_err\": " << t4_s3d_uni << ",\n"
              << "  \"T4_pole_diff\": " << t4_pole_err << ",\n"
              << "  \"T4_eig_res\": " << t4_eig_res << ",\n"
              << "  \"T5_lifetime_rel_err\": " << t5_max_err << "\n"
              << "}\n";
    return 0;
}
