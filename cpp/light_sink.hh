// Light sink: the light of every charged step, kept without the steps.
//
// For LightHit's streamed showers (lighthit.streamed): per source component
// and per OM the direct light (order 0) of lighthit.direct_ring on a
// provisional clock, the earliest-arrival bound of
// lighthit.event.common_time_origins and the sums of the finest emission
// cells (lighthit.emission_cells.cell_sums).  The tables and settings come
// from lighthit.streamed.StreamPlan; the numbers follow its Python reference
// lighthit.streamed.stream_elements.  Steps are collected in blocks; a full
// block is processed by worker threads while Geant4 fills the next one.  The
// direct light of a block is summed in a fixed number of chunks in a fixed
// order, so results do not depend on the number of threads.
//
// Families (LightHit's streamed muons): every step carries the family of its
// particle, the last column of the cell key, so cells never mix families.
// Family 0 is no family (showers, and decay products moved into another
// component); a step of family -1 (the muon itself) is kept as it is and
// enters no cell; other values are the uid of the root of the family, a
// daughter of the muon, or SOFT_FAMILY for every electron, positron or gamma
// daughter (not made in a nuclear process or a decay) of total energy below
// plan.soft_family_GeV: the soft halo that the muon route groups along the
// muon anyway.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <thread>
#include <vector>

namespace lhg4 {

// everything lighthit.streamed.StreamPlan.arrays holds
constexpr std::int64_t SOFT_FAMILY = std::int64_t(1) << 62;

struct SinkPlan {
  int components = 1;
  double soft_family_GeV = 0;          // 0: every daughter of a muon its own family
  double reference_phase_index = 1.35, max_phase = 0, light_per_m = 0, flight_ns_per_m = 0;
  std::vector<double> pos, ori, area;   // (n,3), (n,3), (n)
  double R = 0;
  std::vector<double> n, ng, mu, eg;    // wavelength tables
  double lam0 = 0, dlam = 0;
  std::vector<double> knots, acc;
  double n_max = 0, n_min = 0, spec_max = 0, mu_min = 0;
  std::vector<double> origins;          // provisional clock P (n)
  double edge0 = 0, bin_w = 0;
  int n_bins = 0;
  std::vector<double> end_x, end_w, inner_x, inner_w;
  double piece_m = 0, pair_tol = 0;
  int chunks = 16;
  std::vector<double> s_cx, s_cy, s_dev, om_z;
  std::vector<std::int64_t> s_start, s_count, om_order;
  // steps with a spread direction (lighthit._spread_cone_numba)
  std::vector<double> band;             // (band_rows, band_cols)
  int band_cols = 0;
  double band_y0 = 0, band_dly = 0, band_xo = 0, band_y1 = 0;
  double spread_switch = 0, spread_sigmas = 0, band_sigma = 0;
  double spread_peak_margin = 0, spread_shared_ratio = 0, cap_mid_y = 0;
  // pairs closer than near_radii sphere radii, ray by ray (lighthit._near_ring_numba)
  double near_radii = 0;
  std::vector<double> near_x, near_w, near_polar_x, near_polar_w;
  // the spread inside a step (lighthit.g4_source.StepSpread)
  double spread_base = 0, spread_slope = 0, spread_onset = 0, spread_decades = 0;
  std::vector<double> spread_x, spread_w, cap0_x, cap0_w, cap2_x, cap2_w, cap6_x, cap6_w;
  std::vector<double> sub_n, sub_vg, sub_ln0, sub_ln2;   // sub_ln0: (bands + 1, sub_cols)
  int sub_cols = 0;
  double sub_dr = 0;
  std::array<double, 3> centre{}, axis{}, u{}, v{};
  double delay_origin = 0;
  std::array<double, 5> cell_size{};   // axial m, transverse m, angle rad, 1/beta, delay ns

  int n_om() const { return int(area.size()); }
  void check() const;
};

struct SinkStep {
  double x, y, z, dx, dy, dz, length, c0, c2, beta, t0, t1;
  int component;
  std::int64_t family = 0;
  double kappa = std::numeric_limits<double>::infinity();   // vMF concentration of the direction
};

struct SinkChunk;

constexpr int CELL_KEYS = 8;   // the 7 keys of emission_cells.cell_keys and the family
constexpr int CELL_SUMS = 17;

// Rows of numbers that grow with realloc.  A shower of 200 TeV has 26 million cells in one
// component, 5 GB: Linux moves the pages of such a block instead of copying them, so the rows
// never exist twice, and the pages beyond the last row are not used.
template <typename T, int COLUMNS>
class RowArray {
 public:
  std::size_t rows() const { return rows_; }
  const T* data() const { return data_.get(); }
  T* row(std::size_t i) { return data_.get() + COLUMNS * i; }
  const T* row(std::size_t i) const { return data_.get() + COLUMNS * i; }
  void append(const T* values)
  {
    if (rows_ == capacity_) reserve(std::max<std::size_t>(1024, 2 * capacity_));
    std::copy(values, values + COLUMNS, row(rows_));
    ++rows_;
  }
  // the memory itself (free() it); the array is empty afterwards
  T* release()
  {
    rows_ = capacity_ = 0;
    return data_.release();
  }

 private:
  struct Free {
    void operator()(T* p) const { std::free(p); }
  };
  void reserve(std::size_t capacity)
  {
    void* moved = std::realloc(data_.get(), capacity * COLUMNS * sizeof(T));
    if (moved == nullptr) throw std::bad_alloc();
    data_.release();   // realloc has freed or kept it
    data_.reset(static_cast<T*>(moved));
    capacity_ = capacity;
  }
  std::unique_ptr<T[], Free> data_;
  std::size_t rows_ = 0, capacity_ = 0;
};

// finest-level cells of one component: open addressing on the integer keys
class CellMap {
 public:
  void add(const std::int64_t* key, const double* values);
  std::size_t size() const { return keys_.rows(); }
  RowArray<std::int64_t, CELL_KEYS>& keys() { return keys_; }
  RowArray<double, CELL_SUMS>& sums() { return sums_; }
  const RowArray<std::int64_t, CELL_KEYS>& keys() const { return keys_; }
  const RowArray<double, CELL_SUMS>& sums() const { return sums_; }

 private:
  void grow();
  std::vector<std::uint32_t> table_;   // cell of every slot, EMPTY_SLOT for none
  RowArray<std::int64_t, CELL_KEYS> keys_;
  RowArray<double, CELL_SUMS> sums_;
};

struct ComponentResult {
  std::vector<double> charge, bins, skipped, earliest;   // (n), (n, n_bins), (n), (n)
  std::int64_t pairs = 0, tested = 0, steps = 0, ring_steps = 0;
  double light = 0, ring_light = 0;
  CellMap cells;
  std::vector<SinkStep> kept;   // the steps of family -1, in step order
};

class LightSink {
 public:
  LightSink(SinkPlan plan, int threads);
  ~LightSink();
  LightSink(const LightSink&) = delete;
  LightSink& operator=(const LightSink&) = delete;

  // a new event: everything is cleared
  void reset();
  // one recorded vertex of a charged particle (the rows of the track format);
  // consecutive vertices of one uid make a step
  void point(std::int64_t uid, int component, std::int64_t family, double x, double y, double z,
             double t, double beta, double step_length);
  // one step after the reader's threshold (lighthit.sources.G4Shower.from_hdf5)
  void add(const SinkStep& step);
  // process what is left; results are valid afterwards
  void finish();
  // the results themselves, for a caller that moves the cells out of the sink; until the next
  // reset the sink then has no result
  std::vector<ComponentResult> take();

  const SinkPlan& plan() const { return plan_; }
  const std::vector<ComponentResult>& results() const;
  int threads() const { return threads_; }
  std::size_t block_size = std::size_t(1) << 18;

 private:
  void submit();
  void process(std::vector<SinkStep>& block);
  void wait();

  SinkPlan plan_;
  int threads_;
  std::vector<ComponentResult> results_;
  bool taken_ = false;   // take() has moved the results out
  std::vector<SinkStep> filling_, working_;
  std::vector<std::unique_ptr<SinkChunk>> parts_;   // per chunk, cleared after every block
  std::thread worker_;
  bool have_last_ = false;
  std::int64_t last_uid_ = 0;
  double last_[5] = {0, 0, 0, 0, 0};   // x, y, z, t, beta
};

}  // namespace lhg4
