

#ifndef SUPER_LIO_RELOCATION_H_
#define SUPER_LIO_RELOCATION_H_


#include <condition_variable>
#include <future>
#include <thread>
#include <memory>

#include <pcl/registration/ndt.h>

#include "super_lio.h"
#include "lio/reloc/dynamic_map_updater.h"
#include "lio/reloc/motion_policy.h"
#include "lio/reloc/recovery.h"
#include "lio/reloc/fc_gate.h"
#include "lio/reloc/genz_refiner.h"
#include "lio/reloc/kiss_global_matcher.h"


namespace LI2Sup{

class SuperLIOReLoc : public SuperLIO {
public:
  SuperLIOReLoc(){
    BASIC::V3 init_t = BASIC::V3(g_init_px, g_init_py, g_init_pz);
    Eigen::Matrix3d init_R = (Eigen::AngleAxisd(g_init_yaw / 180 * M_PI, Eigen::Vector3d::UnitZ()) *
                              Eigen::AngleAxisd(g_init_pitch /180 * M_PI, Eigen::Vector3d::UnitY()) *
                              Eigen::AngleAxisd(g_init_roll / 180 * M_PI, Eigen::Vector3d::UnitX())).toRotationMatrix();
                
    BASIC::M3 init_R2 = init_R.cast<BASIC::scalar>();             
      
    re_init_pose_ = BASIC::SE3(BASIC::SO3(init_R2), init_t);
  };
  ~SuperLIOReLoc();

  void init() override;
  void Reset() override;
  void process() override;

private:
  bool kf_init() override;
  bool map_init() override;
  void UpdateMap() override;
  void Output() override;

  /// Localization mode: KISS (cold start) or NDT (/initialpose) -> GenZ-ICP -> FC.
  /// level_rot rotates the IMU frame into the gravity-levelled frame.
  using Ndt = pcl::NormalDistributionsTransform<BASIC::PointType, BASIC::PointType>;
  struct AlignmentInput {
    RelocOptions options;
    BASIC::CloudPtr observations;
    BASIC::SE3 lidar_imu;
    BASIC::SE3 guess;
    BASIC::M3 level_rot;
    bool manual;
    Search search;
    std::optional<RecoveryPrior> prior;
    int attempt;
    Ndt::Ptr ndt;
    std::shared_ptr<GenzRefiner> genz;
    std::shared_ptr<FcGate> fc;
    std::shared_ptr<KissGlobalMatcher> kiss;
  };
  struct AlignmentResult {
    BASIC::M4 pose = BASIC::M4::Identity();
    bool aligned = false;
    std::optional<int> origin_frames;
    bool from_last_pose = false;
  };
  static AlignmentResult alignToMap(const AlignmentInput& input);
  enum class Selection { kAccepted, kNone, kAmbiguous };
  static Selection selectCandidate(const AlignmentInput& input, const BASIC::CloudPtr& query,
                            const std::vector<Eigen::Matrix4d>& guesses,
                            double max_delta_trans, double max_delta_rot_deg, std::size_t min_passed,
                            const char* label, Eigen::Matrix4d& T_map_imu, std::optional<int>* origin_frames = nullptr);
  std::future<AlignmentResult> alignment_;
  bool alignment_valid_ = false;
  double alignment_scan_end_ = 0;
  double init_window_start_ = 0;
  bool monitorAlignmentScan();
  void finishMapUpdate(bool wait);
  struct MapUpdateResult {
    OctVoxMapType::Ptr index;
    BASIC::CloudPtr patch;
    DynamicMapUpdater::CommitResult commit;
  };
  std::future<MapUpdateResult> map_job_;
  std::packaged_task<MapUpdateResult()> queued_map_job_;
  std::mutex map_worker_mutex_;
  std::condition_variable_any map_worker_ready_;
  std::jthread map_worker_;
  void startMapWorker();
  OctVoxMapType::Ptr worker_index_;
  OctVoxMapType::Ptr retired_index_;
  bool coldStartArmed() const;

  /// Standstill evidence over a set of IMU samples (Welford sums per axis).
  struct ImuStats {
    double gyro_mean = 0, gyro_std = 0, acc_std = 0;  // rad/s, rad/s, m/s^2
    bool valid = false;
  };
  static ImuStats imuStats(int count, const BASIC::V3& mean_gyro, const BASIC::V3& mean_acce,
                           const BASIC::V3& m2_gyro, const BASIC::V3& m2_acce);
  bool imuStill(const ImuStats& stats) const;
  /// Motion during accumulation or background alignment invalidates the window.
  bool initWindowStill(int imu_count, const BASIC::V3& mean_gyro, const BASIC::V3& mean_acce);
  /// Select standstill or moving wheel observations for this scan.
  void onMeasure() override;
  /// Pose hold for this scan (hold.*): anchor while tracking and still.
  void holdPose();
  /// One scan of the post-acceptance window (reloc.verify); false discards the pose.
  bool verifyScan(const NavState& state, std::size_t matched);
  /// After a failed local verification try a different source.
  void dropLastPoseGuess();
  /// Localization: rebuild the search index from the fixed map plus extra
  /// points in the map frame (the modeled vehicle; empty = fixed map only).
  void rebuildFixedIndex(const BASIC::VV3& extra);
  /// Vehicle cloud accepted (non-empty) or expired (empty): map and update region.
  void setVehicle(BASIC::VV3 points, BASIC::scalar yaw);
  /// Map update beside the vehicle (vehicle.update.*), one scan.
  void updateVehicleLayer();
  bool inVehicleRegion(const BASIC::V3& p) const;
  bool inVehicleExclusionZone(const BASIC::V3& p) const;
  void updateDynamicMap();
  void applyCommitResult(DynamicMapUpdater::CommitResult&& commit);
  bool resetMapToOrigin(std::string& message);

private:
  bool map_loaded_ = false;
  std::unique_ptr<DynamicMapUpdater> map_updater_;
  int init_frame_count_ = 0;
  bool has_init_pose_ = false;
  BASIC::CloudPtr init_obs_data_;
  bool flg_get_init_guess_ = false;
  BASIC::SE3 re_init_pose_;

  std::shared_ptr<KissGlobalMatcher> kiss_;
  std::shared_ptr<GenzRefiner> genz_;
  std::shared_ptr<FcGate> fc_;
  pcl::NormalDistributionsTransform<BASIC::PointType, BASIC::PointType>::Ptr ndt_;
  int cold_start_attempts_ = 0;
  // Survive a tracking reset, never a new session. The verified fallback
  // is a seed only, not independent evidence that the robot has not moved.
  RecoveryTrack recovery_;
  std::optional<RecoveryMotion> recovery_motion_;
  std::optional<RecoveryPrior> verify_prior_;
  std::optional<BASIC::SE3> verified_pose_;
  double verified_stamp_ = -1;
  bool pending_anchor_ = false;
  bool tracked_ = false, skip_local_ = false, verify_runtime_ = false;
  RecoveryTrack::Decision tracking_decision_ = RecoveryTrack::Decision::Accept;
  void checkTracking();
  void clearRecovery();
  bool init_from_last_pose_ = false;
  // Welford sums of squared deviations over the init window (per axis).
  BASIC::V3 init_m2_gyro_ = BASIC::V3::Zero();
  BASIC::V3 init_m2_acce_ = BASIC::V3::Zero();
  int moving_windows_ = 0;
  bool zupt_active_ = false;
  WheelFusion wheel_fusion_;
  ScanMotion scan_motion_;
  MotionDecision motion_;
  BASIC::V3 scan_omega_ = BASIC::V3::Zero();
  // Pose hold anchor and how far the scans tried to pull away from it.
  bool hold_set_ = false;
  BASIC::SO3 hold_R_;
  BASIC::V3 hold_p_ = BASIC::V3::Zero();
  int hold_scans_ = 0;
  BASIC::scalar hold_max_offset_ = 0, hold_max_rot_deg_ = 0;
  // Post-acceptance verification window.
  int verify_total_ = 0;
  int verify_left_ = 0;
  bool verify_failed_ = false;
  bool verify_check_drift_ = true;
  BASIC::V3 verify_anchor_ = BASIC::V3::Zero();
  double verify_min_ratio_ = 1.0, verify_max_drift_ = 0.0, verify_max_speed_ = 0.0;
  // Modeled vehicle in the map and the region its map update may fill: the
  // footprint in the box frame (yaw), grown by vehicle.update.margin.
  BASIC::VV3 vehicle_points_;
  BASIC::scalar vehicle_cos_ = 1, vehicle_sin_ = 0;
  BASIC::V3 region_lo_ = BASIC::V3::Zero(), region_hi_ = BASIC::V3::Zero();
  BASIC::VV3 layer_cloud_;   // points the map update stored, one per sub-voxel filled
  bool layer_collecting_ = false;
};

} // namespace END.

#endif


