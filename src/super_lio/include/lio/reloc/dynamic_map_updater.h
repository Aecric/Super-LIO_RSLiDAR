#ifndef SUPER_LIO_RELOC_DYNAMIC_MAP_UPDATER_H_
#define SUPER_LIO_RELOC_DYNAMIC_MAP_UPDATER_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pcl/registration/ndt.h>

#include "OctVoxMap/OctVoxMap.hpp"
#include "basic/Manifold.h"
#include "basic/alias.h"
#include "lio/reloc/fc_gate.h"
#include "lio/reloc/genz_refiner.h"
#include "lio/reloc/kiss_global_matcher.h"
#include "lio/reloc/reloc_options.h"

namespace LI2Sup {

class DynamicMapUpdater {
public:
  using OctVoxMapType = OctVoxMap<BASIC::V3, BASIC::scalar>;
  using FineKey = Eigen::Vector3i;
  using ExcludeFn = std::function<bool(const BASIC::V3&)>;

  struct FineKeyHash {
    std::size_t operator()(const FineKey& k) const noexcept {
      std::size_t h = static_cast<std::size_t>(static_cast<uint32_t>(k[0])) * 73856093u;
      h ^= static_cast<std::size_t>(static_cast<uint32_t>(k[1])) * 19349663u;
      h ^= static_cast<std::size_t>(static_cast<uint32_t>(k[2])) * 83492791u;
      return h;
    }
  };

  struct Grid2DHash {
    std::size_t operator()(const Eigen::Vector2i& k) const noexcept {
      std::size_t h = static_cast<std::size_t>(static_cast<uint32_t>(k[0])) * 73856093u;
      h ^= static_cast<std::size_t>(static_cast<uint32_t>(k[1])) * 19349663u;
      return h;
    }
  };

  struct ScanUpdateInput {
    double stamp = 0.0;
    BASIC::SE3 pose;                     // T_map_imu
    BASIC::V3 lidar_lever_arm = BASIC::V3::Zero();  // g_lidar_imu.t_
    BASIC::V3 velocity = BASIC::V3::Zero();
    double angular_speed = 0.0;          // rad/s
    bool frame_still = false;
    bool driverseat_collecting = false;
    std::size_t ds_size = 0;
    std::size_t matched = 0;
    std::size_t base_matched = 0;
    bool observability_checked = false;
    double match_rmse = 0.0;
    int base_wall_matched = 0;
    double wall_min_eigenvalue = 0.0;
    double wall_anisotropy = 0.0;
    const BASIC::PointCloudType* scan_undistort_imu = nullptr;
    const BASIC::VV3* scan_ray_origins_imu = nullptr;
    const std::vector<uint8_t>* scan_undistort_valid = nullptr;
    ExcludeFn in_vehicle_zone;
  };

  struct CommitResult {
    bool success = false;
    std::uint64_t generation = 0;
    /// True iff this commit persisted an updated `global.pcd` (false on occupancy-only retries).
    bool pcd_synced = false;
    BASIC::CloudPtr updated_map;
    pcl::NormalDistributionsTransform<BASIC::PointType, BASIC::PointType>::Ptr ndt;
    std::unique_ptr<GenzRefiner> genz;
    std::unique_ptr<FcGate> fc;
    std::unique_ptr<KissGlobalMatcher> kiss;
    /// True iff this commit rebuilt localization targets (false on occupancy-only retries).
    bool reloc_targets_rebuilt = false;
    bool pgm_updated = false;
    /// Occupancy-map synchronization was required but failed (I/O error). The caller must
    /// keep the corresponding dirty cells unacknowledged so a later commit retries them.
    bool pgm_sync_pending = false;
    std::string map_yaml_path;
    std::size_t added_voxels = 0;
    std::size_t removed_voxels = 0;
  };

  DynamicMapUpdater(std::string map_dir, std::string map_name, const RelocOptions& options);
  ~DynamicMapUpdater();
  bool canPersistMap() const { return writer_lock_fd_ >= 0; }

  DynamicMapUpdater(const DynamicMapUpdater&) = delete;
  DynamicMapUpdater& operator=(const DynamicMapUpdater&) = delete;

  /// Initializes L0 immutable base map and builds the adaptive 2D ground Z grid.
  void setBaseMap(const BASIC::CloudPtr& base_map);

  /// If `<map_dir>/patch/<stem>.origin.pcd` exists from a prior session, loads the true factory
  /// L0 map into `base_map_`, restores the L1 patch selected by the PCD header (or legacy state),
  /// and outputs `effective_map` so L1 points never masquerade as L0 anchors across restarts.
  /// On failure a null effective_map indicates that the selected snapshot cannot be restored.
  bool restorePersistedSession(BASIC::CloudPtr& effective_map);

  /// Adaptive local ground height at (x, y) in map frame (supports negative / sloped ground).
  float estimateGroundZ(float x, float y) const;

  /// Populates `ivox` from L0 \ L1_removed (marked as base), L1_added, and transient L2 `extra`.
  void populateIndex(OctVoxMapType& ivox, const BASIC::VV3& transient_extra) const;

  /// Purges any unconfirmed candidates falling inside an active vehicle exclusion zone.
  void purgePendingInZone(const ExcludeFn& in_vehicle_zone);

  /// Clears unconfirmed candidates when tracking resets (LOST / manual re-init / standby).
  void onTrackingReset();

  /// Online per-scan entry: updates L1 + `ivox` on valid keyframes. Returns true if L1 changed.
  bool processScan(const ScanUpdateInput& input, OctVoxMapType& ivox);

  /// Schedules a background commit if dirty L1 changes exceed the large-update threshold.
  void maybeScheduleCommit(double now_sec, bool frame_still);

  /// Non-blocking poll for a completed background commit ready for O(1) main-thread swap.
  bool pollCommitResult(CommitResult& out);

  /// Synchronously finishes any in-flight commit and persists uncommitted large changes
  /// (if threshold met, or unconditionally when `force_all_dirty` is true on clean shutdown).
  /// When `rebuild_reloc_targets` is true and `out_result` is non-null, populates `*out_result`
  /// with the latest unapplied CommitResult so live relocalization targets, `/pcdmap`, and Nav2
  /// stay synchronized (e.g. on standby).
  bool flushSyncIfNeeded(bool rebuild_reloc_targets = false, CommitResult* out_result = nullptr,
                         bool force_all_dirty = false);

  /// Restores disk global.pcd + map.pgm from `<map_dir>/patch/*.origin.*` and resets L0/L1.
  /// Outputs `restored_map` (the clean origin L0 cloud) and human-readable `message`.
  bool resetToOrigin(BASIC::CloudPtr& restored_map, std::string& out_yaml_path,
                     bool& pgm_restored, std::string& message);

  /// Synthesizes visualization cloud of L1 patch (+1.0 intensity = added, -1.0 = carved).
  BASIC::CloudPtr buildPatchDebugCloud() const;

  std::size_t addedCount() const { return added_voxels_.size(); }
  std::size_t removedCount() const {
    return removed_subvoxels_.size() + partial_carved_l0_voxels_.size();
  }
  std::size_t quarantinedCount() const {
    return quarantined_adds_.size() + quarantined_carves_.size();
  }

private:
  struct GroundGrid {
    float resolution = 1.5f;
    float inv_resolution = 1.0f / 1.5f;
    float global_ground_z = 0.0f;
    std::unordered_map<Eigen::Vector2i, float, Grid2DHash> cells;

    float query(float x, float y) const;
  };

  struct L0FineSample {
    FineKey sample_key = FineKey::Zero();  // 0.10 m fine grid key
    BASIC::V3 centroid = BASIC::V3::Zero();
    int count = 0;
  };

  struct AddedVoxel {
    std::uint64_t revision = 0;
    BASIC::V3 centroid = BASIC::V3::Zero();
    BASIC::VV3 fine_points;  // 0.10 m surface samples (capped per 0.25 m sub-voxel)
  };

  struct PendingAdd {
    BASIC::V3 mean_pt = BASIC::V3::Zero();
    BASIC::V3 m2_pt = BASIC::V3::Zero();
    BASIC::V3 first_origin = BASIC::V3::Zero();
    float max_baseline = 0.0f;
    BASIC::VV3 fine_points;
    int hits = 0;
    int early_hits = 0;
    int recent_hits = 0;
    int misses = 0;
    int consecutive_misses = 0;
    BASIC::V3 miss_first_origin = BASIC::V3::Zero();
    float miss_max_baseline = 0.0f;
    double first_stamp = 0.0;
    double last_stamp = 0.0;
  };

  struct CarveMiss {
    BASIC::V3 first_origin = BASIC::V3::Zero();
    float max_baseline = 0.0f;
    int count = 0;
    double last_stamp = 0.0;
  };

  struct QuarantinedAdd {
    std::uint64_t epoch = 0;
    double confirmed_stamp = 0.0;
    BASIC::V3 centroid = BASIC::V3::Zero();
    BASIC::VV3 fine_points;
    int post_kf_count = 0;
  };

  struct QuarantinedCarve {
    std::uint64_t epoch = 0;
    double confirmed_stamp = 0.0;
    FineKey sub_key = FineKey::Zero();
    FineKey fine_sample_key = FineKey::Zero();
    bool whole_subvoxel = true;
    bool is_base = false;
    int post_kf_count = 0;
  };

  struct CarveKey {
    FineKey sub_key;
    FineKey sample_key;
    bool whole_subvoxel = false;

    bool operator==(const CarveKey& other) const {
      return sub_key == other.sub_key && sample_key == other.sample_key &&
             whole_subvoxel == other.whole_subvoxel;
    }
  };

  struct CarveKeyHash {
    std::size_t operator()(const CarveKey& key) const noexcept {
      return FineKeyHash{}(key.sub_key) ^ (FineKeyHash{}(key.sample_key) << 1) ^
             static_cast<std::size_t>(key.whole_subvoxel);
    }
  };

  using RemovedSamples = std::unordered_set<CarveKey, CarveKeyHash>;

  struct CommitJob {
    std::uint64_t generation = 0;
    std::string map_dir;
    std::string map_name;
    RelocOptions options;
    BASIC::CloudPtr base_map;
    std::uint64_t base_fingerprint = 0;
    GroundGrid ground_grid;
    float sub_resolution = 0.25f;
    float sub_inv_resolution = 4.0f;
    std::unordered_set<FineKey, FineKeyHash> l0_noise_filtered_keys;
    std::unordered_map<FineKey, AddedVoxel, FineKeyHash> added_voxels;
    std::unordered_set<FineKey, FineKeyHash> removed_subvoxels;
    RemovedSamples removed_l0_fine_keys;
    std::unordered_set<FineKey, FineKeyHash> newly_occupied;
    std::unordered_set<FineKey, FineKeyHash> newly_cleared;
    bool sync_pcd = true;
    bool rebuild_reloc_targets = true;
  };

  void buildGroundGrid(const BASIC::PointCloudType& cloud);
  void detectInitialL0FloatingNoise();
  bool recomputeSurvivingL0Centroid(const FineKey& fk, BASIC::V3& out_centroid) const;
  bool applyConfirmedAddition(const FineKey& fk, const BASIC::V3& centroid,
                              BASIC::VV3 fine_pts, OctVoxMapType& ivox);
  bool applyConfirmedCarve(const QuarantinedCarve& qc, OctVoxMapType& ivox,
                           std::vector<FineKey>& carved_subvoxels);
  bool prunePostCarveOrphans(const std::vector<FineKey>& seed_subvoxels,
                             const std::unordered_set<FineKey, FineKeyHash>& direct_hit_keys,
                             OctVoxMapType& ivox);
  void computeDirtySets(std::unordered_set<FineKey, FineKeyHash>& newly_occupied,
                        std::unordered_set<FineKey, FineKeyHash>& newly_cleared) const;
  std::size_t computeMaxClusterSize(const std::unordered_set<FineKey, FineKeyHash>& a,
                                    const std::unordered_set<FineKey, FineKeyHash>& b) const;
  void cleanupStaleCandidates(double now_sec);
  void joinCommitThread();

  static CommitResult executeCommitJob(const CommitJob& job);
  static BASIC::CloudPtr synthesizePersistentMap(const CommitJob& job);
  static bool ensureOriginBackup(const std::string& map_dir, const std::string& map_name);
  static bool writePcdAtomic(const std::string& target_path,
                             const BASIC::PointCloudType& cloud, const char* marker);
  static bool writePatchStateAtomic(const CommitJob& job, const std::string& path);
  bool loadPatchStateFile(const std::string& src, std::uint64_t expected_fp, std::size_t expected_pts);

  /// Outcome of syncing `map.pgm`/`map.yaml` for one commit. `kFailed` means the files exist
  /// (or were to be generated) but could not be written, so the dirty cells must be retried.
  enum class PgmSyncStatus { kDisabled, kUpdated, kSkipped, kFailed };

  static PgmSyncStatus syncPgmMap(const CommitJob& job, const BASIC::PointCloudType& updated_map,
                                  std::string& out_yaml_path);

  std::string map_dir_;
  std::string map_name_;
  RelocOptions options_;
  int writer_lock_fd_ = -1;
  float sub_resolution_ = 0.25f;
  float sub_inv_resolution_ = 4.0f;

  BASIC::CloudPtr base_map_;
  std::uint64_t base_fingerprint_ = 0;
  std::unordered_map<FineKey, BASIC::V3, FineKeyHash> l0_centroids_;
  std::unordered_map<FineKey, std::vector<L0FineSample>, FineKeyHash> l0_fine_samples_;
  /// L0 sub-voxels containing at least one point in the locked ground/upper-wall band.
  /// These are never carved, even when `ivox` stores an in-band representative.
  std::unordered_set<FineKey, FineKeyHash> l0_protected_keys_;
  /// Isolated mid-air 1-2 voxel L0 noise islands pruned on base-map load when enabled.
  std::unordered_set<FineKey, FineKeyHash> l0_noise_filtered_keys_;
  GroundGrid ground_grid_;

  // L1 persistent patch state (mutated only on main tracking thread).
  std::uint64_t tracking_epoch_ = 1;
  std::uint64_t next_voxel_revision_ = 0;
  std::unordered_map<FineKey, AddedVoxel, FineKeyHash> added_voxels_;
  std::unordered_set<FineKey, FineKeyHash> removed_subvoxels_;
  RemovedSamples removed_l0_fine_keys_;
  std::unordered_map<FineKey, std::uint64_t, FineKeyHash> partial_carved_l0_voxels_;

  // Online multi-keyframe evidence accumulators & pre-L1 quarantine buffers.
  std::unordered_map<FineKey, PendingAdd, FineKeyHash> pending_add_;
  std::unordered_map<FineKey, CarveMiss, FineKeyHash> carve_miss_;
  std::unordered_map<CarveKey, CarveMiss, CarveKeyHash> carve_fine_miss_;
  std::unordered_map<FineKey, CarveMiss, FineKeyHash> orphan_fov_miss_;
  std::unordered_map<FineKey, QuarantinedAdd, FineKeyHash> quarantined_adds_;
  std::unordered_map<CarveKey, QuarantinedCarve, CarveKeyHash> quarantined_carves_;
  bool has_last_kf_ = false;
  BASIC::SE3 last_kf_pose_;
  std::size_t kf_counter_ = 0;
  double last_cleanup_stamp_ = -1.0;

  // Commit tracking & async worker state.
  std::unordered_map<FineKey, AddedVoxel, FineKeyHash> committed_added_voxels_;
  std::unordered_set<FineKey, FineKeyHash> committed_removed_keys_;
  RemovedSamples committed_removed_fine_keys_;
  std::unordered_map<FineKey, std::uint64_t, FineKeyHash> committed_partial_l0_voxels_;
  std::unordered_map<FineKey, AddedVoxel, FineKeyHash> inflight_added_snapshot_;
  std::unordered_set<FineKey, FineKeyHash> inflight_removed_snapshot_;
  RemovedSamples inflight_removed_fine_snapshot_;
  std::unordered_map<FineKey, std::uint64_t, FineKeyHash> inflight_partial_l0_snapshot_;
  // Occupancy-map dirty cells deferred after a transient syncPgmMap() write failure.
  // Tracked independently from committed PCD keys so PCD writes and removals never stall.
  std::unordered_set<FineKey, FineKeyHash> pgm_retry_occupied_;
  std::unordered_set<FineKey, FineKeyHash> pgm_retry_cleared_;
  std::unordered_set<FineKey, FineKeyHash> inflight_pgm_occupied_;
  std::unordered_set<FineKey, FineKeyHash> inflight_pgm_cleared_;
  double last_commit_time_ = -1e9;
  double dirty_since_time_ = -1.0;

  std::uint64_t generation_ = 0;
  std::atomic<bool> commit_running_{false};
  std::thread commit_thread_;
  std::mutex result_mutex_;
  std::unique_ptr<CommitResult> pending_result_;
};

}  // namespace LI2Sup

#endif  // SUPER_LIO_RELOC_DYNAMIC_MAP_UPDATER_H_
