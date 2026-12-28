// Light sink (light_sink.hh).  The direct ring follows LightHit's compiled
// kernel step by step: lighthit._ring_strings_numba (the candidate OMs),
// lighthit._direct_ring_numba (sharp steps) and lighthit._spread_cone_numba
// (steps with a spread direction).  The cell keys and sums are those of
// lighthit.emission_cells, the earliest arrival that of
// lighthit.basis_response.earliest_element_arrival.
#include "light_sink.hh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace lhg4 {

namespace {

constexpr double C_M_PER_NS = 0.299792458;
constexpr double PI = 3.141592653589793;

double lorentz(double beta)
{
  return 1.0 / std::sqrt(std::max((1.0 - beta) * (1.0 + beta), 1e-300));
}

// where the cone's direction density is sampled for its peak, in spread sigmas about the cone
// (lighthit._spread_cone_numba.PEAK_SAMPLES_SIGMA)
constexpr double PEAK_SAMPLES_SIGMA[7] = {-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};

// Spread of the direction inside a step, as lighthit.g4_source.StepSpread (its numbers come
// with the plan): 1 - r' = f(u) u, u = 1 - s/t, f = base + slope clip(log10(u/onset)/decades, 0, 1)
double step_spread(double chord_over_path, const SinkPlan& p)
{
  const double u = std::min(std::max(1.0 - chord_over_path, 0.0), 1.0);
  if (!(u > 0)) return 0.0;
  const double x = std::min(std::max(std::log10(u / p.spread_onset) / p.spread_decades, 0.0), 1.0);
  return (p.spread_base + p.spread_slope * x) * u;
}

// kappa of the von Mises-Fisher distribution with mean resultant 1 - spread, as
// lighthit.vmf.kappa_of_spread (the same Newton iterations; inf for zero spread)
double vmf_kappa(double spread)
{
  constexpr double rtol = 1e-13;
  constexpr int max_iterations = 100;
  if (!(spread > 0)) return std::numeric_limits<double>::infinity();
  const double r = 1.0 - spread;
  double k = r * (3.0 - r * r) / (spread * (1.0 + r));
  for (int i = 0; i < max_iterations; ++i) {
    const double e = std::exp(-2.0 * k), em = std::expm1(-2.0 * k);
    const double g = 1.0 / k - 2.0 * e / -em - spread;
    const double dg = -1.0 / (k * k) + 4.0 * e / (em * em);
    const double step = g / dg;
    k = std::max(k - step, 0.5 * k);
    if (std::abs(step) <= rtol * k) return k;
  }
  throw std::runtime_error("vmf_kappa did not converge");
}

// mean resultant and transverse second moment of vMF(kappa), as lighthit.vmf.moments
void vmf_moments(double kappa, double& r, double& b)
{
  if (!std::isfinite(kappa)) {
    r = 1.0;
    b = 0.0;
    return;
  }
  r = 1.0 / std::tanh(kappa) - 1.0 / kappa;
  b = r / kappa;
}

// Frank-Tamm light of a step, as lighthit.g4_source.step_light: gamma linear in the true
// path between the vertices, radiating while beta * n > 1. Sets the radiating path and the
// mean of 1/beta^2 over it (path 0 and mean 1 when the whole step is below the threshold).
// The integral of 1/beta^2 over gamma from g0 (the faster end) to ge is closed:
// mean = 1 + atanh(z) / z / (g0 ge - 1), z = (g0 - ge) / (g0 ge - 1).
void step_light(double beta_before, double beta_after, double true_path, double n, double& path,
                double& mean)
{
  const double before = lorentz(beta_before), after = lorentz(beta_after);
  const double g0 = std::max(before, after), g1 = std::min(before, after);
  const double gs = 1.0 / std::sqrt(1.0 - 1.0 / (n * n));
  const double frac = g0 <= gs ? 0.0 : (g1 >= gs ? 1.0 : (g0 - gs) / (g0 - g1));
  path = true_path * frac;
  mean = 1.0;
  if (!(path > 0)) return;
  const double ge = std::max(g1, gs);
  const double product = g0 * ge - 1.0;
  const double z = (g0 - ge) / product;
  mean = 1.0 + (z > 0 ? std::atanh(z) / z : 1.0) / product;
}

double lambda_of_n(const std::vector<double>& n_t, double lam0, double dlam, double value)
{
  if (value >= n_t[0]) return lam0;
  const std::int64_t m = std::int64_t(n_t.size()) - 1;
  if (value <= n_t[m]) return lam0 + double(m) * dlam;
  std::int64_t lo = 0, hi = m;
  while (hi - lo > 1) {
    const std::int64_t mid = (lo + hi) >> 1;
    if (n_t[mid] > value) lo = mid;
    else hi = mid;
  }
  return lam0 + (double(lo) + (n_t[lo] - value) / (n_t[lo] - n_t[hi])) * dlam;
}

int add_range(const SinkPlan& p, std::int64_t i0, std::int64_t m, double z0, double z1,
              std::int64_t* cand, int nc)
{
  std::int64_t lo = i0, hi = i0 + m;
  while (lo < hi) {
    const std::int64_t mid = (lo + hi) >> 1;
    if (p.om_z[mid] < z0) lo = mid + 1;
    else hi = mid;
  }
  for (std::int64_t t = lo; t < i0 + m && p.om_z[t] <= z1; ++t) cand[nc++] = p.om_order[t];
  return nc;
}

// margin of the height search on a string, m (lighthit._ring_strings_numba.STRING_MARGIN_M)
constexpr double STRING_MARGIN_M = 1.0;

// OMs of the strings crossed by the cone band [th_min, th_max] (widened per string), each once
// (lighthit._ring_strings_numba.candidate_oms)
int candidates(const SinkPlan& p, double sx, double sy, double sz, double dx, double dy, double dz,
               double th_min, double th_max, std::int64_t* cand,
               double r_cut = std::numeric_limits<double>::infinity())
{
  const double R = p.R;
  const bool cut = r_cut < std::numeric_limits<double>::infinity();
  int nc = 0;
  double pts[6];
  for (std::size_t s = 0; s < p.s_cx.size(); ++s) {
    const std::int64_t i0 = p.s_start[s], m = p.s_count[s];
    const double a = p.s_cx[s] - sx, b = p.s_cy[s] - sy;
    const double h = std::sqrt(a * a + b * b);
    const double dev = p.s_dev[s];
    if (cut && h - dev > r_cut) continue;
    if (h <= dev + R + STRING_MARGIN_M) {
      if (cut) {
        nc = add_range(p, i0, m, sz - r_cut, sz + r_cut, cand, nc);
      } else {
        for (std::int64_t t = 0; t < m; ++t) cand[nc++] = p.om_order[i0 + t];
      }
      continue;
    }
    const double delta = std::asin(std::min(1.0, (R + dev) / (h - dev)));
    const double c_hi = std::cos(std::max(th_min - delta, 0.0));
    const double c_lo = std::cos(std::min(th_max + delta, PI));
    const double k = a * dx + b * dy;
    double zlo = p.om_z[i0] - sz - STRING_MARGIN_M;
    double zhi = p.om_z[i0 + m - 1] - sz + STRING_MARGIN_M;
    if (cut) {
      zlo = std::max(zlo, -r_cut);
      zhi = std::min(zhi, r_cut);
      if (zhi <= zlo) continue;
    }
    int npt = 2;
    pts[0] = zlo;
    pts[1] = zhi;
    for (int ci = 0; ci < 2; ++ci) {
      const double c = ci == 0 ? c_lo : c_hi;
      const double A = dz * dz - c * c;
      const double B = 2.0 * k * dz;
      const double C = k * k - c * c * h * h;
      if (std::abs(A) < 1e-14) {
        if (B != 0.0) {
          const double z = -C / B;
          if (zlo < z && z < zhi) pts[npt++] = z;
        }
      } else {
        const double disc = B * B - 4.0 * A * C;
        if (disc >= 0.0) {
          const double sq = std::sqrt(disc);
          double z = (-B - sq) / (2.0 * A);
          if (zlo < z && z < zhi) pts[npt++] = z;
          z = (-B + sq) / (2.0 * A);
          if (zlo < z && z < zhi) pts[npt++] = z;
        }
      }
    }
    for (int x = 1; x < npt; ++x) {
      const double value = pts[x];
      int y = x - 1;
      while (y >= 0 && pts[y] > value) {
        pts[y + 1] = pts[y];
        --y;
      }
      pts[y + 1] = value;
    }
    // intervals inside the band, widened by the margin. Two of them whose widened ranges
    // overlap are one: an OM in both ranges must be read once
    auto add_interval = [&](double low, double high) {
      nc = add_range(p, i0, m, sz + low - STRING_MARGIN_M, sz + high + STRING_MARGIN_M, cand, nc);
    };
    double u_keep = 0.0, v_keep = 0.0;
    bool have = false;
    for (int q = 0; q < npt - 1; ++q) {
      const double u = pts[q], v = pts[q + 1];
      if (v <= u) continue;
      const double mid = 0.5 * (u + v);
      const double f = (k + mid * dz) / std::sqrt(h * h + mid * mid);
      if (c_lo <= f && f <= c_hi) {
        if (have && u - STRING_MARGIN_M <= v_keep + STRING_MARGIN_M) {
          v_keep = v;
        } else {
          if (have) add_interval(u_keep, v_keep);
          u_keep = u;
          v_keep = v;
          have = true;
        }
      }
    }
    if (have) add_interval(u_keep, v_keep);
  }
  return nc;
}

// exp(-z) I0(z), z >= 0 (lighthit._spread_cone_numba.bessel_i0_scaled)
double i0e(double z)
{
  if (z <= 15.0) {
    double term = 1.0, total = 1.0;
    const double q = 0.25 * z * z;
    for (int k = 1;; ++k) {
      term *= q / (double(k) * double(k));
      total += term;
      if (term < 1e-17 * total) break;
    }
    return total * std::exp(-z);
  }
  double a = 1.0, total = 1.0;
  for (int k = 1; k < 12; ++k) {
    a *= (2.0 * k - 1.0) * (2.0 * k - 1.0) / (8.0 * k * z);
    total += a;
  }
  return total / std::sqrt(2.0 * PI * z);
}

// photon direction density of a cone theta about a vMF(kappa) direction, at angle alpha
double vmf_ring(double kappa, double alpha, double theta)
{
  const double z = kappa * std::sin(alpha) * std::sin(theta);
  const double lead = kappa / (2.0 * PI * (-std::expm1(-2.0 * kappa)));
  return lead * std::exp(-kappa * (1.0 - std::cos(alpha - theta))) * i0e(z);
}

// mean of vmf_ring over the cap of angular radius rho (lighthit._spread_cone_numba.spread_cone_cap_mean)
double vmf_ring_cap(double kappa, double alpha, double theta, double rho, const std::vector<double>& cap_x,
                    const std::vector<double>& cap_w)
{
  const std::size_t m = cap_x.size();
  if (m == 0) return vmf_ring(kappa, alpha, theta);
  const double ca = std::cos(alpha), sa = std::sin(alpha);
  double total = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    const double a = rho * std::sqrt(0.5 * (cap_x[i] + 1.0));
    const double cos_a = std::cos(a), sin_a = std::sin(a);
    for (std::size_t jb = 0; jb < 2 * m; ++jb) {
      const double b = 2.0 * PI * (double(jb) + 0.5) / double(2 * m);
      const double cpsi = std::min(std::max(ca * cos_a + sa * sin_a * std::cos(b), -1.0), 1.0);
      total += 0.5 * cap_w[i] / double(2 * m) * vmf_ring(kappa, std::acos(cpsi), theta);
    }
  }
  return total;
}

// the semicircle convolved with a Gaussian, from the band table (smeared_chord)
double semi_band(const SinkPlan& p, double x, double y)
{
  x = std::abs(x);
  if (y < p.band_y0) return x < 1.0 ? std::sqrt(1.0 - x * x) : 0.0;
  const int rows = int(p.band.size()) / p.band_cols, cols = p.band_cols;
  const double fr = std::log(y / p.band_y0) / p.band_dly;
  const int i = std::min(int(fr), rows - 2);
  const double u = std::min(fr - double(i), 1.0);
  double out = 0.0;
  for (int k = 0; k < 2; ++k) {
    const double yk = p.band_y0 * std::exp(double(i + k) * p.band_dly);
    const double fc = x / (1.0 + p.band_xo * yk) * double(cols - 1);
    const int j = int(fc);
    if (j >= cols - 1) continue;
    const double v = fc - double(j);
    const double* row = p.band.data() + std::size_t(i + k) * cols;
    const double val = row[j] + v * (row[j + 1] - row[j]);
    out += val * (k == 1 ? u : 1.0 - u);
  }
  return out;
}

// row k of a table on the grid j dr, linear in r (0 beyond its end) (lighthit._ring_light_numba.distance_table)
double sub_table(const std::vector<double>& table, int cols, double dr, double r, int k)
{
  const double f = r / dr;
  const int j = int(f);
  if (j >= cols - 1) return 0.0;
  const double u = f - double(j);
  const double* row = table.data() + std::size_t(k) * cols;
  return row[j] + u * (row[j + 1] - row[j]);
}

// the time bins of one contribution (the light enters the sphere at depth 2s/R^2)
inline void add_bins(const SinkPlan& p, double* row, double val, double te, double r, double vg, std::int64_t j)
{
  const double t_c = te + r / vg - p.origins[j] - p.edge0;
  const std::int64_t ib = std::int64_t(std::floor(t_c / p.bin_w));
  double early = 0.0;
  if (t_c - p.R / vg < double(ib) * p.bin_w) {
    const double s_e = (t_c - double(ib) * p.bin_w) * vg / p.R;
    early = 1.0 - s_e * s_e;
  }
  if (0 <= ib && ib < p.n_bins) row[ib] += val * (1.0 - early);
  if (0 <= ib - 1 && ib - 1 < p.n_bins) row[ib - 1] += val * early;
}

// one step piece with a spread direction at one OM (spread_pair); 1 when evaluated
int smeared_pair(const SinkPlan& p, std::int64_t j, double r, double alpha, double rho, double pref,
                 double b, double sg, double kap, double w0, double w2, double te, double p_max,
                 double* q, double* row, double* skipped)
{
  const std::int64_t last = std::int64_t(p.n.size()) - 2;
  const double y = sg / rho;
  const bool wide = y >= p.spread_switch, mid = y >= p.cap_mid_y;
  const std::vector<double>& cap_x = wide ? p.cap0_x : (mid ? p.cap2_x : p.cap6_x);
  const std::vector<double>& cap_w = wide ? p.cap0_w : (mid ? p.cap2_w : p.cap6_w);
  const int nsub = int(p.sub_n.size());
  if ((sg > p.band_sigma || y >= p.band_y1) && b * p.n_min > 1.0) {
    const double light0 = sub_table(p.sub_ln0, p.sub_cols, p.sub_dr, r, nsub);
    const double th_lo = std::acos(1.0 / (b * p.sub_n[0]));
    const double th_hi = std::acos(1.0 / (b * p.sub_n[nsub - 1]));
    if (p.pair_tol > 0.0) {
      // angle from the cap to the nearest cone of the band (sub_band_pair_bound): the angle to
      // the middle cone would put the bound below the charge near the band edges
      const double th_mid = 0.5 * (th_lo + th_hi);
      const double gap = std::max(std::abs(alpha - th_mid) - 0.5 * std::abs(th_hi - th_lo) - rho, 0.0);
      const double lead = kap / (2.0 * PI * (-std::expm1(-2.0 * kap)));
      const double p_up = std::min(lead * std::exp(-kap * (1.0 - std::cos(gap))), p_max);
      const double bound = pref * PI * PI * rho * rho * p_up * (w0 + std::max(w2, 0.0)) * light0;
      if (bound < p.pair_tol) {
        skipped[j] += bound;
        return 0;
      }
    }
    const bool shared = sg > p.spread_shared_ratio * std::abs(th_hi - th_lo);
    double pshared = 0.0;
    if (shared) pshared = vmf_ring_cap(kap, alpha, 0.5 * (th_lo + th_hi), rho, cap_x, cap_w);
    double total = 0.0;
    for (int k = 0; k < nsub; ++k) {
      const double pbar = shared ? pshared
                                 : vmf_ring_cap(kap, alpha, std::acos(1.0 / (b * p.sub_n[k])), rho, cap_x, cap_w);
      const double val = pref * PI * PI * rho * rho * pbar
                         * (w0 * sub_table(p.sub_ln0, p.sub_cols, p.sub_dr, r, k)
                            + w2 * sub_table(p.sub_ln2, p.sub_cols, p.sub_dr, r, k));
      if (val <= 0.0) continue;
      total += val;
      add_bins(p, row, val, te, r, p.sub_vg[k], j);
    }
    q[j] += total;
    return 1;
  }
  const bool exact = sg > p.band_sigma || y >= p.band_y1;
  double la, lb;
  std::vector<double> brk;
  brk.reserve(p.knots.size() + 6);
  if (exact) {
    la = p.lam0;
    lb = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / b);
    if (lb <= la) return 0;
    if (p.pair_tol > 0.0) {
      const double bound = pref * PI * PI * rho * rho * p_max * w0 * p.spec_max * std::exp(-p.mu_min * r) * (lb - la);
      if (bound < p.pair_tol) {
        skipped[j] += bound;
        return 0;
      }
    }
    brk.push_back(la);
  } else {
    const double a_hi = std::min(alpha + rho + p.spread_sigmas * sg, 0.5 * PI - 1e-9);
    const double a_lo = std::max(alpha - rho - p.spread_sigmas * sg, 0.0);
    la = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(a_hi)));
    lb = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(a_lo)));
    if (lb <= la) return 0;
    if (p.pair_tol > 0.0) {
      const double bound = pref * rho * w0 * p.spec_max * std::exp(-p.mu_min * r) / std::sin(std::max(a_lo, 1e-3))
                           * (lb - la);
      if (bound < p.pair_tol) {
        skipped[j] += bound;
        return 0;
      }
    }
    brk.push_back(la);
    for (double edge : {alpha - rho, alpha + rho}) {
      if (0.0 < edge && edge < 0.5 * PI) {
        const double le = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(edge)));
        if (la < le && le < lb) brk.push_back(le);
      }
    }
  }
  for (double knot : p.knots)
    if (la < knot && knot < lb) brk.push_back(knot);
  brk.push_back(lb);
  for (std::size_t x = 1; x < brk.size(); ++x) {   // insertion sort, as the numba kernel
    const double v = brk[x];
    std::size_t z = x;
    while (z > 0 && brk[z - 1] > v) {
      brk[z] = brk[z - 1];
      --z;
    }
    brk[z] = v;
  }
  double total = 0.0;
  for (std::size_t piece = 0; piece + 1 < brk.size(); ++piece) {
    const double p0 = brk[piece], p1 = brk[piece + 1], span = p1 - p0;
    if (span <= 0.0) continue;
    const std::size_t nk = exact ? p.spread_x.size() : p.end_x.size();
    for (std::size_t k = 0; k < nk; ++k) {
      double lam, jac;
      if (exact) {
        lam = p0 + span * 0.5 * (p.spread_x[k] + 1.0);
        jac = span * 0.5 * p.spread_w[k];
      } else {
        const double s = 0.5 * (p.end_x[k] + 1.0);
        lam = p0 + span * 0.5 * (1.0 - std::cos(PI * s));
        jac = span * 0.25 * PI * std::sin(PI * s) * p.end_w[k];
      }
      const double fi = (lam - p.lam0) / p.dlam;
      const std::int64_t ii = std::min(std::int64_t(fi), last);
      const double tt = fi - double(ii);
      const double n = p.n[ii] + tt * (p.n[ii + 1] - p.n[ii]);
      const double cth = 1.0 / (b * n);
      if (cth >= 1.0) continue;
      const double theta = std::acos(cth);
      const double shape = exact ? PI * PI * rho * rho * vmf_ring_cap(kap, alpha, theta, rho, cap_x, cap_w)
                                 : rho * semi_band(p, (theta - alpha) / rho, y) / std::sqrt(1.0 - cth * cth);
      if (shape <= 0.0) continue;
      const double mu = p.mu[ii] + tt * (p.mu[ii + 1] - p.mu[ii]);
      const double eg = p.eg[ii] + tt * (p.eg[ii + 1] - p.eg[ii]);
      const double val = (w0 + w2 / (n * n)) / (lam * lam) * eg * std::exp(-mu * r) * shape * jac * pref;
      total += val;
      add_bins(p, row, val, te, r, C_M_PER_NS / (p.ng[ii] + tt * (p.ng[ii + 1] - p.ng[ii])), j);
    }
  }
  q[j] += total;
  return 1;
}

// ---------------------------------------------------------------------------
// A pair close to the sphere, ray by ray (lighthit._near_ring_numba: the formulas and names)
// ---------------------------------------------------------------------------

// the pair in the axes d, e1 (across the step, towards the OM), e2 (arc_frame)
struct ArcFrame {
  double r, R, cos_alpha, sin_alpha, cos_rho, facing_d, facing_1, facing_2;
};

struct Ray {
  double path, response;
};

ArcFrame arc_frame(const double* w, const double* d, const double* o, double r, double R)
{
  const double cos_alpha = std::min(std::max(w[0] * d[0] + w[1] * d[1] + w[2] * d[2], -1.0), 1.0);
  double a[3] = {w[0] - cos_alpha * d[0], w[1] - cos_alpha * d[1], w[2] - cos_alpha * d[2]};
  const double sin_alpha = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  double norm = sin_alpha;
  if (norm == 0.0) {
    int k = 0;
    for (int i = 1; i < 3; ++i)
      if (std::abs(d[i]) < std::abs(d[k])) k = i;
    for (int i = 0; i < 3; ++i) a[i] = -d[k] * d[i];
    a[k] += 1.0;
    norm = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  }
  for (double& x : a) x /= norm;
  const double b[3] = {d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]};
  return {r, R, cos_alpha, sin_alpha, std::sqrt(std::max(1.0 - (R / r) * (R / r), 0.0)),
          -(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]), -(o[0] * a[0] + o[1] * a[1] + o[2] * a[2]),
          -(o[0] * b[0] + o[1] * b[1] + o[2] * b[2])};
}

// half of the arc of the cone psi inside the sphere (arc_half_angle)
double arc_half_angle(double cos_psi, double sin_psi, const ArcFrame& f)
{
  const double across = sin_psi * f.sin_alpha, rest = f.cos_rho - cos_psi * f.cos_alpha;
  if (rest <= -across) return PI;
  if (rest >= across) return 0.0;
  return std::acos(rest / across);
}

// path to the entry point and response of the ray phi = half sin(pi x / 2) (ray_of_arc)
Ray ray_of_arc(const SinkPlan& p, double cos_psi, double sin_psi, double half, double x, double weight,
               const ArcFrame& f)
{
  const double phi = half * std::sin(0.5 * PI * x);
  const double share = half * 0.5 * PI * std::cos(0.5 * PI * x) * weight / (2.0 * PI);
  const double cos_phi = std::cos(phi), sin_phi = std::sin(phi);
  const double cos_gamma = cos_psi * f.cos_alpha + sin_psi * f.sin_alpha * cos_phi;
  const double along = f.r * cos_gamma;
  const double path = along - std::sqrt(std::max(f.R * f.R - (f.r * f.r - along * along), 0.0));
  double facing = cos_psi * f.facing_d + sin_psi * (cos_phi * f.facing_1 + sin_phi * f.facing_2);
  facing = std::min(std::max(facing, -1.0), 1.0);
  const double fa = (facing + 1.0) / (2.0 / double(p.acc.size() - 1));
  const std::int64_t ia = std::min(std::max(std::int64_t(fa), std::int64_t(0)), std::int64_t(p.acc.size()) - 2);
  return {path, share * (p.acc[ia] + (fa - double(ia)) * (p.acc[ia + 1] - p.acc[ia]))};
}

inline void add_ray(const SinkPlan& p, double* row, double light, double arrival, std::int64_t j)
{
  const std::int64_t ib = std::int64_t(std::floor((arrival - p.origins[j] - p.edge0) / p.bin_w));
  if (0 <= ib && ib < p.n_bins) row[ib] += light;
}

// entry factor of the ring tables (lighthit.direct_ring.entry_factor)
inline double entry_gain(double x) { return 2.0 / (x * x) * ((x - 1.0) * std::exp(x) + 1.0); }

// medium and light of one wavelength, per unit of w0 + w2 / n^2 and of the response
struct SpectralNode {
  double theta, mu, speed, light;
};

bool spectral_node(const SinkPlan& p, double lam, double jac, double b, double w0, double w2, SpectralNode& out)
{
  const std::int64_t last = std::int64_t(p.n.size()) - 2;
  const double fi = (lam - p.lam0) / p.dlam;
  const std::int64_t ii = std::min(std::int64_t(fi), last);
  const double tt = fi - double(ii);
  const double n = p.n[ii] + tt * (p.n[ii + 1] - p.n[ii]);
  const double cth = 1.0 / (b * n);
  if (cth >= 1.0) return false;
  out.theta = std::acos(cth);
  out.mu = p.mu[ii] + tt * (p.mu[ii + 1] - p.mu[ii]);
  const double efficiency = (p.eg[ii] + tt * (p.eg[ii + 1] - p.eg[ii])) / entry_gain(out.mu * p.R);
  out.speed = C_M_PER_NS / (p.ng[ii] + tt * (p.ng[ii + 1] - p.ng[ii]));
  out.light = jac * (w0 + w2 / (n * n)) / (lam * lam) * efficiency;
  return true;
}

// a sharp cone displaced by shift and weighted by share (near_sharp)
void near_sharp(const SinkPlan& p, std::int64_t j, const ArcFrame& f, double alpha, double rho, double shift,
                double share, double b, double w0, double w2, double te, double* q, double* row)
{
  const double a_hi = std::min(alpha - shift + rho, 0.5 * PI - 1e-9);
  const double la = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(a_hi)));
  const double lb = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(std::max(alpha - shift - rho, 0.0))));
  if (lb <= la) return;
  const double prefactor = share * p.area[j] / (PI * p.R * p.R);
  double total = 0.0, p0 = la;
  std::size_t kk = 0;
  while (kk < p.knots.size() && p.knots[kk] <= la) ++kk;
  while (p0 < lb) {
    double p1 = lb;
    if (kk < p.knots.size() && p.knots[kk] < lb) p1 = p.knots[kk++];
    const double span = p1 - p0;
    const bool end_piece = (p0 == la) || (p1 == lb);
    const std::vector<double>& x = end_piece ? p.end_x : p.inner_x;
    const std::vector<double>& w = end_piece ? p.end_w : p.inner_w;
    for (std::size_t k = 0; k < x.size(); ++k) {
      double lam, jac;
      if (end_piece) {
        const double s = 0.5 * (x[k] + 1.0);
        lam = p0 + span * 0.5 * (1.0 - std::cos(PI * s));
        jac = span * 0.25 * PI * std::sin(PI * s) * w[k];
      } else {
        lam = p0 + span * 0.5 * (x[k] + 1.0);
        jac = span * 0.5 * w[k];
      }
      SpectralNode node;
      if (!spectral_node(p, lam, jac, b, w0, w2, node)) continue;
      const double psi = node.theta + shift, cos_psi = std::cos(psi), sin_psi = std::sin(psi);
      const double half = arc_half_angle(cos_psi, sin_psi, f);
      if (half <= 0.0) continue;
      for (std::size_t m = 0; m < p.near_x.size(); ++m) {
        const Ray ray = ray_of_arc(p, cos_psi, sin_psi, half, p.near_x[m], p.near_w[m], f);
        const double val = prefactor * node.light * ray.response * std::exp(-node.mu * ray.path);
        total += val;
        add_ray(p, row, val, te + ray.path / node.speed, j);
      }
    }
    p0 = p1;
  }
  q[j] += total;
}

// a widely spread cone (near_spread)
void near_spread(const SinkPlan& p, std::int64_t j, const ArcFrame& f, double alpha, double rho, double b,
                 double sg, double kap, double w0, double w2, double te, double* q, double* row)
{
  const double th_hi = std::acos(1.0 / (b * p.n_max)), th_lo = std::acos(std::min(1.0 / (b * p.n_min), 1.0));
  const double low = std::max({alpha - rho, th_lo - p.spread_sigmas * sg, 0.0});
  const double high = std::min({alpha + rho, th_hi + p.spread_sigmas * sg, PI});
  if (high <= low) return;
  const double prefactor = p.area[j] / (PI * p.R * p.R), shift = 2.0 / 3.0 * p.R;
  const std::size_t rays = p.near_x.size();
  // the wavelengths of a partial band
  std::vector<SpectralNode> nodes;
  const int nsub = int(p.sub_n.size());
  const bool whole = b * p.n_min > 1.0;
  if (!whole) {
    const double end = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / b);
    double p0 = p.lam0;
    std::size_t kk = 0;
    while (p0 < end) {
      double p1 = end;
      if (kk < p.knots.size() && p.knots[kk] < end) p1 = p.knots[kk++];
      for (std::size_t k = 0; k < p.spread_x.size(); ++k) {
        SpectralNode node;
        if (spectral_node(p, p0 + (p1 - p0) * 0.5 * (p.spread_x[k] + 1.0), (p1 - p0) * 0.5 * p.spread_w[k], b, w0,
                          w2, node))
          nodes.push_back(node);
      }
      p0 = p1;
    }
  }
  std::vector<Ray> arc(rays);
  double total = 0.0;
  for (std::size_t i = 0; i < p.near_polar_x.size(); ++i) {
    const double x = p.near_polar_x[i];
    const double psi = 0.5 * (low + high) + 0.5 * (high - low) * std::sin(0.5 * PI * x);
    const double d_psi = 0.5 * (high - low) * 0.5 * PI * std::cos(0.5 * PI * x) * p.near_polar_w[i];
    const double cos_psi = std::cos(psi), sin_psi = std::sin(psi);
    const double half = arc_half_angle(cos_psi, sin_psi, f);
    if (half <= 0.0) continue;
    for (std::size_t m = 0; m < rays; ++m)
      arc[m] = ray_of_arc(p, cos_psi, sin_psi, half, p.near_x[m], p.near_w[m], f);
    const double ring = prefactor * 2.0 * PI * sin_psi * d_psi;
    if (whole) {
      for (int k = 0; k < nsub; ++k) {
        const double density = ring * vmf_ring(kap, psi, std::acos(1.0 / (b * p.sub_n[k])));
        for (const Ray& ray : arc) {
          const double val = density * ray.response
                             * (w0 * sub_table(p.sub_ln0, p.sub_cols, p.sub_dr, ray.path + shift, k)
                                + w2 * sub_table(p.sub_ln2, p.sub_cols, p.sub_dr, ray.path + shift, k));
          total += val;
          add_ray(p, row, val, te + ray.path / p.sub_vg[k], j);
        }
      }
      continue;
    }
    for (const SpectralNode& node : nodes) {
      const double density = ring * vmf_ring(kap, psi, node.theta) * node.light;
      for (const Ray& ray : arc) {
        const double val = density * ray.response * std::exp(-node.mu * ray.path);
        total += val;
        add_ray(p, row, val, te + ray.path / node.speed, j);
      }
    }
  }
  q[j] += total;
}

// one piece at an OM closer than near_radii sphere radii; w is the unit vector to its centre
void near_pair(const SinkPlan& p, std::int64_t j, const double* w, const double* d, double r, double alpha,
               double rho, double b, double sg, double kap, double w0, double w2, double te, double* q, double* row)
{
  const ArcFrame f = arc_frame(w, d, p.ori.data() + 3 * j, r, p.R);
  if (sg > p.band_sigma) {
    near_spread(p, j, f, alpha, rho, b, sg, kap, w0, w2, te, q, row);
  } else if (sg > 0.0) {
    const double displaced = std::sqrt(3.0) * sg;
    near_sharp(p, j, f, alpha, rho, 0.0, 2.0 / 3.0, b, w0, w2, te, q, row);
    near_sharp(p, j, f, alpha, rho, displaced, 1.0 / 6.0, b, w0, w2, te, q, row);
    near_sharp(p, j, f, alpha, rho, -displaced, 1.0 / 6.0, b, w0, w2, te, q, row);
  } else {
    near_sharp(p, j, f, alpha, rho, 0.0, 1.0, b, w0, w2, te, q, row);
  }
}

}  // namespace

// accumulators of one chunk: only the touched (component, OM) rows are reduced and cleared
struct SinkChunk {
  std::vector<double> q, bins, skipped;
  std::vector<char> touched;
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> pairs, tested;
  std::vector<double> early;
  std::vector<std::int64_t> cand;

  void size(int components, int n_om, int n_bins)
  {
    q.assign(std::size_t(components) * n_om, 0.0);
    skipped.assign(q.size(), 0.0);
    bins.assign(q.size() * n_bins, 0.0);
    touched.assign(q.size(), 0);
    rows.clear();
    pairs.assign(components, 0);
    tested.assign(components, 0);
    early.assign(q.size(), std::numeric_limits<double>::infinity());
    cand.assign(std::size_t(n_om), 0);   // every OM is read at most once
  }
  void touch(std::int64_t row)
  {
    if (!touched[row]) {
      touched[row] = 1;
      rows.push_back(row);
    }
  }
  void clear(int n_bins)
  {
    for (std::int64_t row : rows) {
      q[row] = skipped[row] = 0.0;
      touched[row] = 0;
      std::fill(bins.begin() + row * n_bins, bins.begin() + (row + 1) * n_bins, 0.0);
    }
    rows.clear();
    std::fill(pairs.begin(), pairs.end(), 0);
    std::fill(tested.begin(), tested.end(), 0);
    std::fill(early.begin(), early.end(), std::numeric_limits<double>::infinity());
  }
};

namespace {

// direct ring of one step into a chunk (lighthit._direct_ring_numba.ring_of_step)
void ring_step(const SinkPlan& p, const SinkStep& e, SinkChunk& ch)
{
  const int n_om = p.n_om();
  const double b = e.beta;
  if (b * p.n_max <= 1.0) return;
  double th_max = std::acos(1.0 / (b * p.n_max));
  double th_min = std::acos(std::min(1.0 / (b * p.n_min), 1.0));
  // a spread direction (vMF kappa): a wider band, cut where no pair can reach pair_tol
  double resultant = 1.0, moment = 0.0;
  vmf_moments(e.kappa, resultant, moment);
  const double sg = std::isfinite(e.kappa) ? std::sqrt(moment) : 0.0;
  const double kap = std::isfinite(e.kappa) ? e.kappa : 0.0;
  double p_max = 0.0, r_cut = std::numeric_limits<double>::infinity();
  if (sg > 0.0) {
    const double th_mid = 0.5 * (th_min + th_max);
    for (double frac : PEAK_SAMPLES_SIGMA)
      p_max = std::max(p_max, vmf_ring(kap, std::min(std::max(th_mid + frac * sg, 0.0), PI), th_mid));
    p_max = std::min(p.spread_peak_margin * p_max, kap / (2.0 * PI * (-std::expm1(-2.0 * kap))));
    th_min = std::max(th_min - p.spread_sigmas * sg, 0.0);
    th_max = std::min(th_max + p.spread_sigmas * sg, PI);
    if (p.pair_tol > 0.0) {
      const int pieces_i = std::max(1, int(std::ceil(e.length / p.piece_m)));
      double acc_max = 0.0, area_max = 0.0;
      for (double v : p.acc) acc_max = std::max(acc_max, v);
      for (double v : p.area) area_max = std::max(area_max, v);
      // no pair farther than r_cut reaches pair_tol: the bound of every pair,
      // area acc p_max w0 Omega/(pi R^2) int eps g exp(-mu r)/lambda^2, decreases with r
      const double scale = area_max * acc_max * p_max * e.c0 / pieces_i;
      const int nsub = int(p.sub_n.size());
      double lo_r = p.R, hi_r = p.sub_dr * double(p.sub_cols - 1);
      auto reach = [&](double rr) {
        const double omega = 2.0 * PI * (1.0 - std::sqrt(1.0 - std::min((p.R / rr) * (p.R / rr), 1.0)));
        return scale * omega / (PI * p.R * p.R) * sub_table(p.sub_ln0, p.sub_cols, p.sub_dr, rr, nsub);
      };
      if (reach(lo_r) <= p.pair_tol) {
        r_cut = lo_r;
      } else if (reach(hi_r) > p.pair_tol) {
        r_cut = hi_r;
      } else {
        while (hi_r - lo_r > p.sub_dr) {
          const double mid_r = 0.5 * (lo_r + hi_r);
          if (reach(mid_r) > p.pair_tol) lo_r = mid_r;
          else hi_r = mid_r;
        }
        r_cut = hi_r;
      }
    }
  }
  const int pieces = std::max(1, int(std::ceil(e.length / p.piece_m)));
  const double dl = e.length / pieces;
  const double dt = (e.t1 - e.t0) / pieces;
  const double w0 = e.c0 / pieces, w2 = e.c2 / pieces;
  const double dx = e.dx, dy = e.dy, dz = e.dz;
  const double R = p.R;
  const std::int64_t last = std::int64_t(p.n.size()) - 2;
  const double acc_step = 2.0 / double(p.acc.size() - 1);
  const std::int64_t acc_last = std::int64_t(p.acc.size()) - 2;
  const int k_comp = e.component;
  double* q = ch.q.data() + std::size_t(k_comp) * n_om;
  double* skipped = ch.skipped.data() + std::size_t(k_comp) * n_om;
  double* bins = ch.bins.data() + std::size_t(k_comp) * n_om * p.n_bins;
  const std::size_t n_end = p.end_x.size(), n_inner = p.inner_x.size();
  for (int piece = 0; piece < pieces; ++piece) {
    const double sx = e.x + (piece + 0.5) * dl * dx;
    const double sy = e.y + (piece + 0.5) * dl * dy;
    const double sz = e.z + (piece + 0.5) * dl * dz;
    const double te = e.t0 + (piece + 0.5) * dt;
    const int nc = sg > 0.0 ? candidates(p, sx, sy, sz, dx, dy, dz, th_min, th_max, ch.cand.data(), r_cut)
                            : candidates(p, sx, sy, sz, dx, dy, dz, th_min, th_max, ch.cand.data());
    ch.tested[k_comp] += nc;
    for (int jj = 0; jj < nc; ++jj) {
      const std::int64_t j = ch.cand[jj];
      const double wx = p.pos[3 * j] - sx, wy = p.pos[3 * j + 1] - sy, wz = p.pos[3 * j + 2] - sz;
      const double r = std::sqrt(wx * wx + wy * wy + wz * wz);
      if (r <= R) continue;
      const double cos_a = std::min(std::max((wx * dx + wy * dy + wz * dz) / r, -1.0), 1.0);
      const double alpha = std::acos(cos_a);
      const double rho = std::asin(R / r);
      if (alpha + rho < th_min || alpha - rho > th_max) continue;
      if (r < p.near_radii * R) {
        ch.touch(std::int64_t(k_comp) * n_om + j);
        ch.pairs[k_comp] += 1;
        const double w[3] = {wx / r, wy / r, wz / r}, d[3] = {dx, dy, dz};
        near_pair(p, j, w, d, r, alpha, rho, b, sg, kap, w0, w2, te, q, bins + std::size_t(j) * p.n_bins);
        continue;
      }
      if (sg > 0.0) {
        const double c_om = -(p.ori[3 * j] * wx + p.ori[3 * j + 1] * wy + p.ori[3 * j + 2] * wz) / r;
        const double fa = (c_om + 1.0) / acc_step;
        const std::int64_t ia = std::min(std::max(std::int64_t(fa), std::int64_t(0)), acc_last);
        const double accv = p.acc[ia] + (fa - double(ia)) * (p.acc[ia + 1] - p.acc[ia]);
        const double ratio = R / r;
        const double omega = 2.0 * PI * (1.0 - std::sqrt(1.0 - ratio * ratio));
        const double pref = p.area[j] * accv * omega / (PI * R * R) / (PI * PI * rho * rho);
        ch.touch(std::int64_t(k_comp) * n_om + j);
        ch.pairs[k_comp] += smeared_pair(p, j, r, alpha, rho, pref, b, sg, kap, w0, w2, te, p_max, q,
                                         bins + std::size_t(j) * p.n_bins, skipped);
        continue;
      }
      const double a_hi = std::min(alpha + rho, 0.5 * PI - 1e-9);
      const double la = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(a_hi)));
      const double lb = lambda_of_n(p.n, p.lam0, p.dlam, 1.0 / (b * std::cos(std::max(alpha - rho, 0.0))));
      if (lb <= la) continue;
      const double c_om = -(p.ori[3 * j] * wx + p.ori[3 * j + 1] * wy + p.ori[3 * j + 2] * wz) / r;
      const double fa = (c_om + 1.0) / acc_step;
      const std::int64_t ia = std::min(std::max(std::int64_t(fa), std::int64_t(0)), acc_last);
      const double accv = p.acc[ia] + (fa - double(ia)) * (p.acc[ia + 1] - p.acc[ia]);
      const double ratio = R / r;
      const double omega = 2.0 * PI * (1.0 - std::sqrt(1.0 - ratio * ratio));
      const double pref = p.area[j] * accv * omega / (PI * R * R) / (PI * PI * rho * rho);
      if (p.pair_tol > 0.0) {
        const double bound = (pref * rho * w0 * p.spec_max * std::exp(-p.mu_min * r)
                              / std::sin(std::max(th_min, 1e-3)) * (lb - la));
        if (bound < p.pair_tol) {
          ch.touch(std::int64_t(k_comp) * n_om + j);
          skipped[j] += bound;
          continue;
        }
      }
      ch.pairs[k_comp] += 1;
      ch.touch(std::int64_t(k_comp) * n_om + j);
      double* row = bins + std::size_t(j) * p.n_bins;
      double total = 0.0;
      double p0 = la;
      std::size_t kk = 0;
      while (kk < p.knots.size() && p.knots[kk] <= la) ++kk;
      while (p0 < lb) {
        double p1 = lb;
        if (kk < p.knots.size() && p.knots[kk] < lb) {
          p1 = p.knots[kk];
          ++kk;
        }
        const double span = p1 - p0;
        const bool end_piece = (p0 == la) || (p1 == lb);
        const std::size_t nk = end_piece ? n_end : n_inner;
        for (std::size_t k = 0; k < nk; ++k) {
          double lam, jac;
          if (end_piece) {
            const double s = 0.5 * (p.end_x[k] + 1.0);
            lam = p0 + span * 0.5 * (1.0 - std::cos(PI * s));
            jac = span * 0.25 * PI * std::sin(PI * s) * p.end_w[k];
          } else {
            lam = p0 + span * 0.5 * (p.inner_x[k] + 1.0);
            jac = span * 0.5 * p.inner_w[k];
          }
          const double fi = (lam - p.lam0) / p.dlam;
          const std::int64_t ii = std::min(std::int64_t(fi), last);
          const double tt = fi - double(ii);
          const double n = p.n[ii] + tt * (p.n[ii + 1] - p.n[ii]);
          const double cth = 1.0 / (b * n);
          if (cth >= 1.0) continue;
          const double devi = std::acos(cth) - alpha;
          const double semi2 = rho * rho - devi * devi;
          if (semi2 <= 0.0) continue;
          const double mu = p.mu[ii] + tt * (p.mu[ii + 1] - p.mu[ii]);
          const double eg = p.eg[ii] + tt * (p.eg[ii + 1] - p.eg[ii]);
          const double val = ((w0 + w2 / (n * n)) / (lam * lam) * eg * std::exp(-mu * r)
                              * std::sqrt(semi2 / (1.0 - cth * cth))) * jac * pref;
          total += val;
          const double vg = C_M_PER_NS / (p.ng[ii] + tt * (p.ng[ii + 1] - p.ng[ii]));
          const double t_c = te + r / vg - p.origins[j] - p.edge0;
          const std::int64_t ib = std::int64_t(std::floor(t_c / p.bin_w));
          double early = 0.0;
          if (t_c - R / vg < double(ib) * p.bin_w) {
            const double s_e = (t_c - double(ib) * p.bin_w) * vg / R;
            early = 1.0 - s_e * s_e;
          }
          if (0 <= ib && ib < p.n_bins) row[ib] += val * (1.0 - early);
          if (0 <= ib - 1 && ib - 1 < p.n_bins) row[ib - 1] += val * early;
        }
        p0 = p1;
      }
      q[j] += total;
    }
  }
}

// lighthit.basis_response.earliest_element_arrival for one step
void earliest_step(const SinkPlan& p, const SinkStep& e, double* earliest)
{
  const int n_om = p.n_om();
  for (int j = 0; j < n_om; ++j) {
    double dx = p.pos[3 * j] - e.x, dy = p.pos[3 * j + 1] - e.y, dz = p.pos[3 * j + 2] - e.z;
    double along = dx * e.dx + dy * e.dy + dz * e.dz;
    along = std::min(std::max(along, 0.0), e.length);
    dx -= along * e.dx;
    dy -= along * e.dy;
    dz -= along * e.dz;
    const double arrival = e.t0 + p.flight_ns_per_m * std::sqrt(dx * dx + dy * dy + dz * dz);
    if (arrival < earliest[j]) earliest[j] = arrival;
  }
}

// lighthit.emission_cells.cell_keys of one step (finest level) and its sums (step_sum_columns)
void cell_of(const SinkPlan& p, const SinkStep& e, std::int64_t* key, double* values)
{
  const double mx = e.x + 0.5 * e.length * e.dx;
  const double my = e.y + 0.5 * e.length * e.dy;
  const double mz = e.z + 0.5 * e.length * e.dz;
  const double rx = mx - p.centre[0], ry = my - p.centre[1], rz = mz - p.centre[2];
  const double z = rx * p.axis[0] + ry * p.axis[1] + rz * p.axis[2];
  const double u = rx * p.u[0] + ry * p.u[1] + rz * p.u[2];
  const double v = rx * p.v[0] + ry * p.v[1] + rz * p.v[2];
  const double along = e.dx * p.axis[0] + e.dy * p.axis[1] + e.dz * p.axis[2];
  const double theta = std::acos(std::min(std::max(along, -1.0), 1.0));
  const double phi = std::atan2(e.dx * p.v[0] + e.dy * p.v[1] + e.dz * p.v[2],
                                e.dx * p.u[0] + e.dy * p.u[1] + e.dz * p.u[2]);
  const double inverse_beta = 1.0 / e.beta;
  const double delay = 0.5 * (e.t0 + e.t1) - z / C_M_PER_NS - p.delay_origin;
  const double step = p.cell_size[2];
  const std::int64_t polar = std::int64_t(std::floor(theta / step));
  const std::int64_t rings = std::max<std::int64_t>(
    1, std::int64_t(std::nearbyint(2 * PI * std::sin((double(polar) + 0.5) * step) / step)));
  std::int64_t azimuth = std::int64_t(std::floor((phi + PI) / (2 * PI) * double(rings))) % rings;
  if (azimuth < 0) azimuth += rings;
  const double tr = p.cell_size[1];
  key[0] = std::int64_t(std::floor(z / p.cell_size[0]));
  key[1] = std::int64_t(std::floor(u / tr + 0.5));
  key[2] = std::int64_t(std::floor(v / tr + 0.5));
  key[3] = polar;
  key[4] = azimuth;
  key[5] = std::int64_t(std::floor(inverse_beta / p.cell_size[3]));
  key[6] = std::int64_t(std::floor(delay / p.cell_size[4]));
  key[7] = e.family;
  const double w = e.c0;
  // the direction of the step, vMF(kappa): mean r' d, second moments (1 - 3 b) d d^T + b I
  double resultant = 1.0, b = 0.0;
  vmf_moments(e.kappa, resultant, b);
  const double wr = w * resultant, wa = w * (1.0 - 3.0 * b), wb = w * b;
  values[0] = w;
  values[1] = e.c2;
  values[2] = w * mx;
  values[3] = w * my;
  values[4] = w * mz;
  values[5] = wr * e.dx;
  values[6] = wr * e.dy;
  values[7] = wr * e.dz;
  values[8] = w * 0.5 * (e.t0 + e.t1);
  values[9] = w * e.length;
  values[10] = w * (e.t1 - e.t0);
  values[11] = wa * e.dx * e.dx + wb;
  values[12] = wa * e.dy * e.dy + wb;
  values[13] = wa * e.dz * e.dz + wb;
  values[14] = wa * e.dx * e.dy;
  values[15] = wa * e.dx * e.dz;
  values[16] = wa * e.dy * e.dz;
}

std::uint64_t hash_key(const std::int64_t* key)
{
  std::uint64_t code = 0x9E3779B97F4A7C15ull;
  for (int c = 0; c < CELL_KEYS; ++c) {
    code = (code ^ std::uint64_t(key[c])) * 0xBF58476D1CE4E5B9ull;
    code ^= code >> 31;
  }
  return code;
}

}  // namespace

void SinkPlan::check() const
{
  const std::size_t om = area.size();
  auto fail = [](const std::string& what) { throw std::invalid_argument("light sink plan: " + what); };
  if (components < 1) fail("components < 1");
  if (om == 0 || pos.size() != 3 * om || ori.size() != 3 * om || origins.size() != om) fail("OM arrays");
  if (n.size() < 2 || ng.size() != n.size() || mu.size() != n.size() || eg.size() != n.size())
    fail("wavelength tables");
  if (acc.size() < 3 || end_x.size() != end_w.size() || inner_x.size() != inner_w.size()
      || end_x.empty() || inner_x.empty())
    fail("acceptance or quadrature");
  if (!(bin_w > 0) || n_bins < 1 || !(piece_m > 0) || chunks < 1 || !(R > 0) || !(dlam > 0))
    fail("bins, pieces, chunks, radius or wavelength step");
  if (s_cy.size() != s_cx.size() || s_dev.size() != s_cx.size() || s_start.size() != s_cx.size()
      || s_count.size() != s_cx.size() || om_order.size() != om || om_z.size() != om)
    fail("string tables");
  for (double size : cell_size)
    if (!(size > 0)) fail("cell sizes");
  if (!(light_per_m > 0) || !(flight_ns_per_m > 0) || !(max_phase > 0) || !(reference_phase_index > 0))
    fail("light, flight or phase indices");
  if (!(spread_base >= 0) || !(spread_slope >= 0) || !(spread_onset > 0) || !(spread_decades > 0))
    fail("step spread calibration");
  if (!(spread_switch > 0) || !(spread_sigmas > 0) || !(spread_peak_margin >= 1) || !(spread_shared_ratio > 0)
      || !(cap_mid_y > 0) || cap0_x.size() != cap0_w.size() || cap2_x.size() != cap2_w.size()
      || cap6_x.size() != cap6_w.size())
    fail("spread settings");
  if (!(near_radii >= 0) || near_x.size() != near_w.size() || near_polar_x.size() != near_polar_w.size()
      || (near_radii > 0 && (near_x.empty() || near_polar_x.empty())))
    fail("near-field settings");
}

namespace {

constexpr std::uint32_t EMPTY_SLOT = std::numeric_limits<std::uint32_t>::max();

}  // namespace

void CellMap::grow()
{
  const std::size_t size = std::max<std::size_t>(1024, 2 * table_.size());
  std::vector<std::uint32_t>().swap(table_);   // the old slots are not needed for the new ones
  table_.assign(size, EMPTY_SLOT);
  for (std::size_t i = 0; i < this->size(); ++i) {
    std::size_t slot = std::size_t(hash_key(keys_.row(i)) & (size - 1));
    while (table_[slot] != EMPTY_SLOT) slot = (slot + 1) & (size - 1);
    table_[slot] = std::uint32_t(i);
  }
}

void CellMap::add(const std::int64_t* key, const double* values)
{
  if (2 * (size() + 1) + 2 > table_.size()) grow();
  const std::size_t mask = table_.size() - 1;
  std::size_t slot = std::size_t(hash_key(key) & mask);
  while (true) {
    const std::uint32_t j = table_[slot];
    if (j == EMPTY_SLOT) {
      if (size() >= EMPTY_SLOT) throw std::length_error("light sink: more than 2^32 - 1 cells");
      table_[slot] = std::uint32_t(size());
      keys_.append(key);
      sums_.append(values);
      return;
    }
    if (std::equal(key, key + CELL_KEYS, keys_.row(j))) {
      double* row = sums_.row(j);
      for (int c = 0; c < CELL_SUMS; ++c) row[c] += values[c];
      return;
    }
    slot = (slot + 1) & mask;
  }
}

LightSink::LightSink(SinkPlan plan, int threads) : plan_(std::move(plan))
{
  plan_.check();
  threads_ = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
  reset();
}

LightSink::~LightSink() { wait(); }

void LightSink::wait()
{
  if (worker_.joinable()) worker_.join();
}

void LightSink::reset()
{
  wait();
  const int n_om = plan_.n_om();
  results_ = std::vector<ComponentResult>(plan_.components);
  taken_ = false;
  for (ComponentResult& r : results_) {
    r.charge.assign(n_om, 0.0);
    r.skipped.assign(n_om, 0.0);
    r.earliest.assign(n_om, std::numeric_limits<double>::infinity());
    r.bins.assign(std::size_t(n_om) * plan_.n_bins, 0.0);
  }
  filling_.clear();
  working_.clear();
  parts_.clear();
  have_last_ = false;
}

void LightSink::point(std::int64_t uid, int component, std::int64_t family, double x, double y,
                      double z, double t, double beta, double step_length)
{
  if (have_last_ && uid == last_uid_) {
    const double cx = x - last_[0], cy = y - last_[1], cz = z - last_[2];
    const double length = std::sqrt(cx * cx + cy * cy + cz * cz);
    double path = 0, mean = 1;
    if (step_length > 0)
      step_light(last_[4], beta, step_length, plan_.reference_phase_index, path, mean);
    if (length > 0 && path > 0) {
      const double c0 = plan_.light_per_m * path;
      add(SinkStep{last_[0], last_[1], last_[2], cx / length, cy / length, cz / length, length,
                   c0, -c0 * mean, 1.0 / std::sqrt(mean), last_[3], t, component, family,
                   vmf_kappa(step_spread(std::min(length / step_length, 1.0), plan_))});
    }
  }
  have_last_ = true;
  last_uid_ = uid;
  last_[0] = x;
  last_[1] = y;
  last_[2] = z;
  last_[3] = t;
  last_[4] = beta;
}

void LightSink::add(const SinkStep& step)
{
  if (taken_) throw std::logic_error("light sink: reset the sink before the next event, its result was taken");
  if (step.component < 0 || step.component >= plan_.components)
    throw std::out_of_range("light sink: step component outside the plan");
  ComponentResult& r = results_[step.component];
  r.steps += 1;
  r.light += step.c0;
  if (step.beta * plan_.max_phase > 1) {
    r.ring_steps += 1;
    r.ring_light += step.c0;
  }
  if (step.family < 0) r.kept.push_back(step);
  filling_.push_back(step);
  if (filling_.size() >= block_size) submit();
}

void LightSink::submit()
{
  wait();
  std::swap(filling_, working_);
  filling_.clear();
  worker_ = std::thread([this] { process(working_); });
}

void LightSink::finish()
{
  wait();
  if (!filling_.empty()) {
    std::swap(filling_, working_);
    filling_.clear();
    process(working_);
  }
  have_last_ = false;
}

const std::vector<ComponentResult>& LightSink::results() const
{
  if (taken_) throw std::logic_error("light sink: the result was taken");
  return results_;
}

std::vector<ComponentResult> LightSink::take()
{
  wait();
  results();   // throws when they were taken before
  taken_ = true;
  return std::move(results_);
}

void LightSink::process(std::vector<SinkStep>& block)
{
  const SinkPlan& p = plan_;
  const int K = p.components, n_om = p.n_om();
  const std::size_t count = block.size();
  if (count == 0) return;
  // cells: one thread, in step order
  std::thread cells([&] {
    std::int64_t key[CELL_KEYS];
    double values[CELL_SUMS];
    for (const SinkStep& e : block) {
      if (!(e.beta * p.max_phase > 1) || e.family < 0) continue;
      cell_of(p, e, key, values);
      results_[e.component].cells.add(key, values);
    }
  });
  const int chunks = int(std::min<std::size_t>(std::size_t(p.chunks), count));
  while (int(parts_.size()) < chunks) {
    parts_.push_back(std::make_unique<SinkChunk>());
    parts_.back()->size(K, n_om, p.n_bins);
  }
  std::atomic<int> next{0};
  auto work = [&] {
    for (int c = next++; c < chunks; c = next++) {
      SinkChunk& ch = *parts_[c];
      const std::size_t lo = std::size_t(c) * count / chunks, hi = std::size_t(c + 1) * count / chunks;
      for (std::size_t i = lo; i < hi; ++i) {
        const SinkStep& e = block[i];
        earliest_step(p, e, ch.early.data() + std::size_t(e.component) * n_om);
        if (e.beta * p.max_phase > 1) ring_step(p, e, ch);
      }
    }
  };
  const int helpers = std::max(0, std::min(threads_ - 1, chunks) - 1);
  std::vector<std::thread> pool;
  for (int t = 0; t < helpers; ++t) pool.emplace_back(work);
  work();
  for (std::thread& t : pool) t.join();
  // reduce in chunk order: the sums do not depend on the threads
  for (int c = 0; c < chunks; ++c) {
    SinkChunk& ch = *parts_[c];
    for (std::int64_t row : ch.rows) {
      const int k = int(row / n_om), j = int(row % n_om);
      ComponentResult& r = results_[k];
      r.charge[j] += ch.q[row];
      r.skipped[j] += ch.skipped[row];
      const double* from = ch.bins.data() + std::size_t(row) * p.n_bins;
      double* to = r.bins.data() + std::size_t(j) * p.n_bins;
      for (int b = 0; b < p.n_bins; ++b) to[b] += from[b];
    }
    for (int k = 0; k < K; ++k) {
      results_[k].pairs += ch.pairs[k];
      results_[k].tested += ch.tested[k];
      for (int j = 0; j < n_om; ++j)
        results_[k].earliest[j] = std::min(results_[k].earliest[j], ch.early[std::size_t(k) * n_om + j]);
    }
    ch.clear(p.n_bins);
  }
  cells.join();
}

}  // namespace lhg4
