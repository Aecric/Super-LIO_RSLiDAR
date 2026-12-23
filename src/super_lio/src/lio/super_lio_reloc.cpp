
#include "lio/super_lio_reloc.h"

#include <sys/resource.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <tbb/blocked_range.h>
#include <tbb/concurrent_vector.h>
#include <tbb/enumerable_thread_specific.h>

#include <pcl/registration/icp.h>
#include <pcl/registration/ndt.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/filters/voxel_grid.h>

#include <chrono>
#include <iomanip>
#include <limits>
#include <optional>


using namespace BASIC;

namespace LI2Sup{

inline bool calc_plane_coeff(const int N, const std::array<V3, 5>& points, std::array<double, 4>& abcd)
{
  Eigen::Vector3d normvec;
  if (N == 5) {
    Eigen::Matrix<double, 5, 3> A;
    Eigen::Matrix<double, 5, 1> b;
    for (int j = 0; j < 5; j++) {
      A.row(j) = points[j].cast<double>();
      b(j) = -1.0;
    }
    normvec = A.colPivHouseholderQr().solve(b);
  }
  else {
    Eigen::Matrix<double, 4, 3> A;
    Eigen::Matrix<double, 4, 1> b;

    for (int j = 0; j < N; j++) {
      A.row(j) = points[j].cast<double>();
      b(j) = -1.0;
    }
    normvec = A.colPivHouseholderQr().solve(b);
  }

  double n = normvec.norm();
  if (n < 1e-6f) return false;

  abcd[3] = 1.0 / n;
  normvec *= abcd[3];
  abcd[0] = normvec[0];
  abcd[1] = normvec[1];
  abcd[2] = normvec[2];
  
  for (int i = 0; i < N; ++i) {
    const V3& p = points[i];
    auto dist = abcd[0] * p(0) + abcd[1] * p(1) + abcd[2] * p(2) + abcd[3];
    if (std::abs(dist) > 0.1) return false;
  }
  return true;
}


inline bool compute_error(
  const std::array<double, 4>& abcd, const V3& point, 
  const float length, scalar& error)
{
  error = abcd[0] * point[0] + abcd[1] * point[1] + abcd[2] * point[2] + abcd[3];
  return length > 81 * error * error;
}


SuperLIOReLoc::~SuperLIOReLoc() {
  if (alignment_.valid()) alignment_.wait();
  if (map_job_.valid()) map_job_.wait();
  if (map_worker_.joinable()) {
    map_worker_.request_stop();
    map_worker_.join();
  }
  if (map_updater_) {
    map_updater_->flushSyncIfNeeded(/*rebuild_reloc_targets=*/false, nullptr,
                                    /*force_all_dirty=*/true);
  }
}

void SuperLIOReLoc::init(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);
  
  scan_undistort_full_.reset(new PointCloudType());
  ds_undistort_.reset(new PointCloudType());
  world_pc_.reset(new PointCloudType());
  ds_world_.reset(new PointCloudType());
  point_map_.reset(new PointCloudType());
  init_obs_data_.reset(new PointCloudType());
  
  points_world_v3_.reserve(21000);
  effect_mask_.assign(20000, 0);
  effect_knn_mask_.assign(20000, 0);
  effect_base_mask_.assign(20000, 0);
  effect_errors_.assign(20000, 0.0f);
  abcd_vec_.resize(20000);
  effect_knn_idxs_.resize(20000);
  voxel_grid_fliter_.setLeafSize(g_voxel_fliter_size);

  LOG(INFO) << GREEN << " ---> [SuperLIO]: initialized." << RESET;

  auto start_time = std::chrono::high_resolution_clock::now();
  const bool map_loaded = SuperLIOReLoc::map_init();
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
  if (!map_loaded) {
    LOG(ERROR) << RED << " ---> [SuperLIO]: Map init failed." << RESET;
    g_flag_run = false;
    return;
  }
  LOG(INFO) << GREEN << " ---> [SuperLIO]: Map init success. Time: "
            << duration.count() << " ms." << RESET;

  if (data_wrapper_->localization()) {
    const auto& options = data_wrapper_->relocOptions();
    start_time = std::chrono::high_resolution_clock::now();
    ndt_.reset(new pcl::NormalDistributionsTransform<PointType, PointType>());
    ndt_->setTransformationEpsilon(1e-4);
    ndt_->setMaximumIterations(25);
    ndt_->setResolution(1.0);
    ndt_->setInputTarget(point_map_);
    genz_ = std::make_unique<GenzRefiner>(options.genz);
    fc_ = std::make_unique<FcGate>(options.fc);
    if (!genz_->SetTarget(point_map_) || !fc_->SetTarget(point_map_)) {
      LOG(ERROR) << RED << " ---> [Reloc]: GenZ/FC target init failed." << RESET;
      g_flag_run = false;
      return;
    }
    if (options.cold_start.enable) {
      kiss_ = std::make_unique<KissGlobalMatcher>(options.kiss);
      if (!kiss_->SetTarget(point_map_)) kiss_.reset();
    }
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - start_time);
    LOG(INFO) << GREEN << " ---> [Reloc]: targets ready in " << duration.count()
              << " ms; cold start " << (!options.cold_start.enable ? "off" :
                                        options.origin_prior.enable ? (kiss_ ? "origin prior + KISS" : "origin prior")
                                                                    : (kiss_ ? "KISS" : "off"))
              << RESET;
    data_wrapper_->setResetMapHandler([this](std::string& msg) { return resetMapToOrigin(msg); });
    data_wrapper_->setStandbyHandler([this]() {
      clearRecovery();
      alignment_valid_ = false;
      finishMapUpdate(true);
      if (!map_updater_) return;
      DynamicMapUpdater::CommitResult commit;
      if (map_updater_->flushSyncIfNeeded(/*rebuild_reloc_targets=*/true, &commit)) {
        applyCommitResult(std::move(commit));
      }
    });
  }

  state_fn_ = &SuperLIOReLoc::stateWaitKFInit;
  // The localization map is already loaded into ivox_.  Mark the initial
  // activation as consumed so SuperLIO::process() does not immediately call
  // Reset() and erase the map on its first timer tick.
  was_active_ = data_wrapper_->is_active();
}


void SuperLIOReLoc::clearRecovery() {
  recovery_ = {};
  verified_pose_.reset();
  tracked_ = skip_local_ = false;
  cold_start_attempts_ = 0;
}

void SuperLIOReLoc::Reset() {
  // SuperLIO::Reset clears wheel history. Record a blind move first.
  const auto& timeline = data_wrapper_->motionTimeline();
  if (std::max(timeline.command, timeline.wheel_motion) > recovery_.stamp()) recovery_.invalidate();
  if (!timeline.stationarySince(verified_stamp_)) verified_pose_.reset();
  verify_prior_.reset();
  verify_runtime_ = false;
  tracking_decision_ = RecoveryTrack::Decision::Accept;
  alignment_valid_ = false;
  finishMapUpdate(true);
  auto fixed_map = point_map_;
  auto fixed_index = ivox_;
  point_map_.reset(new PointCloudType());
  SuperLIO::Reset();
  point_map_ = fixed_map;
  ivox_ = fixed_index;
  init_frame_count_ = 0;
  init_obs_data_->clear();
  has_init_pose_ = false;
  if (!verify_failed_ && !pending_anchor_) cold_start_attempts_ = 0;
  pending_anchor_ = false;
  moving_windows_ = 0;
  wheel_fusion_ = {};
  scan_motion_ = {};
  motion_ = {};
  zupt_active_ = false;
  hold_set_ = false;
  verify_left_ = 0;
  verify_failed_ = false;
  init_from_last_pose_ = false;  // the cached pose itself survives
  if (map_updater_) map_updater_->onTrackingReset();
  data_wrapper_->setStandstill(false);
  if (data_wrapper_->localization()) data_wrapper_->setLocState(5);
}

bool SuperLIOReLoc::coldStartArmed() const {
  const auto& options = data_wrapper_->relocOptions();
  const int max_attempts = options.cold_start.max_attempts;
  const bool local = options.last_pose.enable && !skip_local_ &&
                     (verified_pose_ || recovery_.current(recovery_.stamp(), options));
  return options.cold_start.enable && (kiss_ || (!tracked_ && options.origin_prior.enable) || local) &&
         (max_attempts == 0 || cold_start_attempts_ < max_attempts);
}

void SuperLIOReLoc::process() {
  if (data_wrapper_->localization() && map_loaded_) {
    finishMapUpdate(false);
    if (map_updater_ && !map_job_.valid()) {
      DynamicMapUpdater::CommitResult commit;
      if (map_updater_->pollCommitResult(commit)) applyCommitResult(std::move(commit));
    }
    VV3 vehicle;
    scalar yaw = 0;
    if (!map_job_.valid() && data_wrapper_->takeVehicleUpdate(vehicle, yaw)) {
      if (vehicle.empty())
        LOG(INFO) << YELLOW << " ---> [Vehicle] cloud expired, removed from the map" << RESET;
      alignment_valid_ = false;
      setVehicle(std::move(vehicle), yaw);
    }
    if (!map_job_.valid() && data_wrapper_->takeVehicleLayerClear() && !layer_cloud_.empty()) {
      LOG(INFO) << YELLOW << " ---> [Vehicle] map update: " << layer_cloud_.size() << " cells dropped" << RESET;
      alignment_valid_ = false;
      rebuildFixedIndex(vehicle_points_);
      layer_cloud_.clear();
      data_wrapper_->pubVehicleLayer(layer_cloud_);
    }
  }
  if (data_wrapper_->localization() && data_wrapper_->is_active()) {
    const bool reset_tracking = verify_failed_ ||
        (kf_->init_ && (flg_get_init_guess_ || data_wrapper_->locState() == 4));
    if (reset_tracking) {
      // Keep taking sensor callbacks while the last eligible map scan finishes.
      if (map_job_.valid()) return;
      Reset();
    }
  }
  if (alignment_.valid() && data_wrapper_->trimAlignmentBacklog()) alignment_valid_ = false;
  SuperLIO::process();
}

SuperLIOReLoc::ImuStats SuperLIOReLoc::imuStats(int count, const V3& mean_gyro, const V3& mean_acce,
                                                const V3& m2_gyro, const V3& m2_acce) {
  ImuStats stats;
  if (count < 2 || !mean_acce.allFinite() || mean_acce.norm() < 1e-3) return stats;
  stats.gyro_mean = mean_gyro.norm();
  stats.gyro_std = std::sqrt(m2_gyro.sum() / count);
  // Raw accelerometer units vary by driver (g on Livox): scale to m/s^2.
  stats.acc_std = std::sqrt(m2_acce.sum() / count) * g_gravity_norm / mean_acce.norm();
  stats.valid = std::isfinite(stats.gyro_mean) && std::isfinite(stats.gyro_std) && std::isfinite(stats.acc_std);
  return stats;
}

bool SuperLIOReLoc::imuStill(const ImuStats& stats) const {
  const auto& still = data_wrapper_->relocOptions().still;
  return stats.valid && stats.gyro_mean <= still.max_gyro_mean && stats.gyro_std <= still.max_gyro_std &&
         stats.acc_std <= still.max_acc_std;
}

static const char* cmdStateName(ROSWrapper::CmdState state) {
  return state == ROSWrapper::CmdState::kIdle ? "idle" : state == ROSWrapper::CmdState::kMoving ? "moving" : "unknown";
}

bool SuperLIOReLoc::initWindowStill(int imu_count, const V3& mean_gyro, const V3& mean_acce) {
  const auto& options = data_wrapper_->relocOptions();
  if (!options.still_gate) return true;
  if (!data_wrapper_->motionTimeline().stationarySince(init_window_start_)) {
    LOG_EVERY_N(INFO, 10) << "[Reloc] motion during initialization, discarding window";
    return false;
  }
  const auto stats = imuStats(imu_count, mean_gyro, mean_acce, init_m2_gyro_, init_m2_acce_);
  // Let the existing gravity check reject a window without usable IMU data.
  if (!stats.valid) return true;
  const auto cmd = data_wrapper_->cmdState();
  const bool still_ok = cmd != ROSWrapper::CmdState::kMoving && imuStill(stats);
  const auto& still = options.still;
  if (still_ok) {
    LOG(INFO) << GREEN << " ---> [Reloc] init window still: cmd " << cmdStateName(cmd) << ", gyro_mean="
              << stats.gyro_mean << " gyro_std=" << stats.gyro_std << " rad/s, acc_std=" << stats.acc_std
              << " m/s^2" << RESET;
    moving_windows_ = 0;
  } else if (moving_windows_++ % 10 == 0) {
    LOG(WARNING) << RED << " ---> [Reloc] device moving, init window discarded (" << moving_windows_
                 << " so far): cmd " << cmdStateName(cmd) << ", gyro_mean=" << stats.gyro_mean << " (max "
                 << still.max_gyro_mean << "), gyro_std=" << stats.gyro_std << " (max " << still.max_gyro_std
                 << ") rad/s, acc_std=" << stats.acc_std << " (max " << still.max_acc_std << ") m/s^2" << RESET;
  }
  return still_ok;
}

void SuperLIOReLoc::onMeasure() {
  const auto& options = data_wrapper_->relocOptions();
  motion_ = {};
  if (!data_wrapper_->localization() || !kf_->init_) {
    zupt_active_ = false;
    hold_set_ = false;
    data_wrapper_->setStandstill(false);
    return;
  }
  int count = 0;
  V3 mean_gyro = V3::Zero(), mean_acce = V3::Zero(), m2_gyro = V3::Zero(), m2_acce = V3::Zero();
  for (const auto& imu : measures_.imu) {
    ++count;
    const V3 d_gyro = imu.gyr - mean_gyro;
    const V3 d_acce = imu.acc - mean_acce;
    mean_gyro += d_gyro / count;
    mean_acce += d_acce / count;
    m2_gyro += d_gyro.cwiseProduct(imu.gyr - mean_gyro);
    m2_acce += d_acce.cwiseProduct(imu.acc - mean_acce);
  }
  const auto stats = imuStats(count, mean_gyro, mean_acce, m2_gyro, m2_acce);
  const auto wheel = data_wrapper_->wheelOdomState(measures_.lidar.end_time);
  const auto& w = options.wheel_odom;
  const auto cmd = data_wrapper_->cmdState();
  const auto state = kf_->GetSysState();
  V3 omega_imu = V3::Zero(), velocity = V3::Zero();
  double yaw_rate = std::numeric_limits<double>::quiet_NaN();
  double innovation = std::numeric_limits<double>::quiet_NaN();
  if (stats.valid) omega_imu = mean_gyro - state.bg;
  if (wheel.has_extrinsic && stats.valid) {
    yaw_rate = (wheel.T_imu_chassis.R_.transpose() * omega_imu).z();
    if (!wheel.linear_still) velocity = V3(wheel.vx, wheel.vy, 0);
    innovation = (velocity - kf_->PredictBodyVelocity(wheel.T_imu_chassis, omega_imu)).norm();
  }
  const double end = measures_.lidar.end_time;
  recovery_motion_.reset();
  if (wheel.fresh && stats.valid) {
    if (wheel.still && stats.gyro_mean <= options.still.max_gyro_mean &&
        stats.gyro_std <= options.still.max_gyro_std) {
      recovery_motion_ = RecoveryMotion{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    } else if (!wheel.still && wheel.has_extrinsic) {
      recovery_motion_ = RecoveryMotion::moving(velocity.cast<double>(), wheel.wz,
          wheel.T_imu_chassis.R_.cast<double>(), wheel.T_imu_chassis.t_.cast<double>(),
          omega_imu.cast<double>(), w);
    }
  }
  if (!pending_anchor_) recovery_.propagate(end, recovery_motion_, options);
  const MotionInput input{end, cmd == ROSWrapper::CmdState::kIdle, stats.valid,
                          imuStill(stats), state.v.norm(), yaw_rate, innovation};
  motion_ = wheel_fusion_.decide(wheel, data_wrapper_->motionTimeline(), input, options);
  scan_omega_ = omega_imu;
  const bool still = options.zupt.enable && motion_.apply_standstill;
  if (still) {
    kf_->SetZeroVelocityObs(options.zupt.velocity_sigma);
    kf_->SetZeroAccelerationObs(mean_acce, 0.05);
  } else if (motion_.mode == WheelMode::Drive || motion_.mode == WheelMode::Rotate) {
    V3 sigma(w.sigma_vx, w.sigma_vy, w.sigma_vz);
    if (motion_.mode == WheelMode::Rotate) sigma.setConstant(w.pure_rot_sigma_v);
    kf_->SetBodyVelocityObs(wheel.T_imu_chassis, velocity, omega_imu, sigma, w.max_innovation);
  }
  if (quality_) {
    quality_->wheel_fresh = wheel.fresh;
    quality_->zupt_active = still;
    if (wheel.fresh) {
      quality_->wheel_innovation = innovation;
      quality_->yaw_rate_error = std::abs(wheel.wz - yaw_rate);
    }
  }
  if (still != zupt_active_) {
    zupt_active_ = still;
    const auto v = kf_->GetNavState().v;
    LOG(INFO) << (still ? GREEN : YELLOW) << " ---> [ZUPT] " << (still ? "on" : "off")
              << (wheel.fresh ? ": wheels " : ": cmd ")
              << (wheel.fresh ? (wheel.still ? "idle" : "moving") : cmdStateName(cmd))
              << ", gyro_mean=" << stats.gyro_mean << " gyro_std=" << stats.gyro_std
              << " rad/s, acc_std=" << stats.acc_std << " m/s^2, |v|=" << v.norm() << " m/s" << RESET;
  }
  holdPose();
  data_wrapper_->setStandstill(zupt_active_ || hold_set_, end, wheel.stamp);
}

void SuperLIOReLoc::holdPose() {
  const auto& hold = data_wrapper_->relocOptions().hold;
  // Only on a verified, tracked pose: holding an unverified one would mask a
  // wrong acceptance. DEGRADED (sensor dropout while standing) keeps the anchor:
  // it is what pins the pose when the data comes back.
  const int loc_state = data_wrapper_->locState();
  if (!hold.enable || !motion_.apply_standstill || (loc_state != 2 && loc_state != 3)) {
    if (hold_set_) {
      LOG(INFO) << YELLOW << " ---> [Hold] released after " << hold_scans_ << " scans; max offset from the anchor "
                << hold_max_offset_ << " m, " << hold_max_rot_deg_ << " deg" << RESET;
    }
    hold_set_ = false;
    return;
  }
  const auto state = kf_->GetNavState();
  const scalar offset = (state.p - hold_p_).norm();
  const scalar rot_deg = (hold_R_.inverse() * state.R).log_vee().norm() * 180.0 / M_PI;
  if (hold_set_ && (offset > hold.max_offset || rot_deg > hold.max_rot_deg)) {
    LOG(WARNING) << YELLOW << " ---> [Hold] " << offset << " m, " << rot_deg
                 << " deg from the anchor: the robot moved, anchoring again" << RESET;
    hold_set_ = false;
  }
  if (!hold_set_) {
    hold_set_ = true;
    hold_R_ = state.R;
    hold_p_ = state.p;
    hold_scans_ = 0;
    hold_max_offset_ = hold_max_rot_deg_ = 0;
    LOG(INFO) << GREEN << " ---> [Hold] anchored at p=[" << state.p.transpose() << "]" << RESET;
  } else {
    hold_max_offset_ = std::max(hold_max_offset_, offset);
    hold_max_rot_deg_ = std::max(hold_max_rot_deg_, rot_deg);
  }
  ++hold_scans_;
  kf_->SetPoseObs(hold_R_, hold_p_, hold.sigma_rot_deg * M_PI / 180.0, hold.sigma_pos);
}


bool SuperLIOReLoc::verifyScan(const NavState& state, std::size_t matched) {
  const auto& verify = data_wrapper_->relocOptions().verify;
  const std::size_t scan_points = ds_undistort_->size();
  const double ratio = scan_points > 0 ? static_cast<double>(matched) / scan_points : 0.0;
  // Missing or inconsistent data cannot establish motion. Keep the drift guard.
  if (motion_.motion_confirmed) verify_check_drift_ = false;
  const double drift = (state.p - verify_anchor_).norm();
  const double speed = state.v.norm();
  verify_min_ratio_ = std::min(verify_min_ratio_, ratio);
  verify_max_drift_ = std::max(verify_max_drift_, drift);
  verify_max_speed_ = std::max(verify_max_speed_, speed);
  const int frames = verify_total_;
  LOG(INFO) << " ---> [Verify] scan " << frames - verify_left_ + 1 << "/" << frames << ": match "
            << matched << "/" << scan_points << " (" << ratio << "), drift " << drift << " m"
            << (verify_check_drift_ ? " drift checked" : "") << ", |v| " << speed << " m/s";
  const double limit = verify_runtime_
      ? std::min(verify.max_still_drift, data_wrapper_->relocOptions().recovery.max_still_drift)
      : verify.max_still_drift;
  const bool wheel_conflict = verify_runtime_ && recovery_motion_ &&
      (state.R.R_.transpose().cast<double>() * state.v.cast<double>() -
       recovery_motion_->velocity).norm() > data_wrapper_->relocOptions().recovery.max_velocity_error;
  const bool unreachable = verify_prior_ &&
      !verify_prior_->accepts(state.GetSE3().matrix().cast<double>());
  const char* reason = verify_runtime_ && motion_.motion_confirmed             ? "motion during recovery"
                       : wheel_conflict                                         ? "wheel velocity conflict"
                       : unreachable                                            ? "outside recovery prior"
                       : ratio < verify.min_match_ratio                          ? "match ratio"
                       : verify_check_drift_ && drift > limit                     ? "drift while still"
                       : speed > verify.max_speed                              ? "speed"
                                                                               : nullptr;
  if (!reason) return true;
  LOG(WARNING) << RED << " ---> [Verify] failed (" << reason << "): match " << ratio << " (min "
               << verify.min_match_ratio << "), drift " << drift << " m (max " << limit
               << (verify_check_drift_ ? ", checked" : ", moving: not checked") << "), |v| " << speed << " m/s (max "
               << verify.max_speed << "); pose discarded, initializing again" << RESET;
  return false;
}


bool SuperLIOReLoc::map_init(){
  if(map_loaded_) return true;

  if (data_wrapper_->localization() && !map_updater_) {
    map_updater_ = std::make_unique<DynamicMapUpdater>(
        g_save_map_dir, g_map_name, data_wrapper_->relocOptions());
  }
  std::string map_name = g_save_map_dir + "/" + g_map_name;
  if(pcl::io::loadPCDFile<PointType>(map_name, *point_map_) == -1){
    LOG(ERROR) << RED << " ---> Load map failed. File: " << map_name << RESET;
    return false;
  }

  std::vector<int> useless_indices;
  point_map_->is_dense = false;
  pcl::removeNaNFromPointCloud(*point_map_, *point_map_, useless_indices);

  if (point_map_->empty()) return false;

  if (map_updater_) {
    auto effective_map = point_map_;
    if (map_updater_->restorePersistedSession(effective_map)) {
      point_map_ = std::move(effective_map);
    } else {
      if (!effective_map) return false;
      map_updater_->setBaseMap(point_map_);
    }
    rebuildFixedIndex({});
    if (map_updater_->addedCount() > 0 || map_updater_->removedCount() > 0) {
      data_wrapper_->pubMapPatch(map_updater_->buildPatchDebugCloud());
    }
  } else {
    VV3 point_map_v3;
    point_map_v3.reserve(point_map_->size());
    for (const auto& point : *point_map_) point_map_v3.emplace_back(point.x, point.y, point.z);
    ivox_->insert(point_map_v3);
  }

  LOG(INFO) << GREEN << " ---> Load map success. File: " << map_name << RESET;
  LOG(INFO) << GREEN << " ---> Map size: " << point_map_->size() << RESET;
  ivox_->printInfo();

  map_loaded_ = true;

  data_wrapper_->set_global_map(point_map_);
  data_wrapper_->set_initial_data(re_init_pose_, flg_get_init_guess_);
  return true;
}


void SuperLIOReLoc::rebuildFixedIndex(const VV3& extra) {
  worker_index_.reset();
  const auto start = std::chrono::steady_clock::now();
  // No LRU eviction in a fixed map, even with a small configured capacity.
  // Headroom for scene-change patches + vehicle-side map updates, which never evict.
  const std::size_t base_sz = point_map_ ? point_map_->size() : 0;
  const std::size_t patch_sz = map_updater_ ? map_updater_->addedCount() : 0;
  const auto capacity = std::max(static_cast<std::size_t>(g_ivox_capacity),
                                 2 * (base_sz + patch_sz + extra.size()) + 200000);
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, capacity}));
  if (map_updater_) {
    map_updater_->populateIndex(*ivox_, extra);
  } else {
    VV3 points;
    points.reserve(base_sz + extra.size());
    if (point_map_) {
      for (const auto& point : *point_map_) points.emplace_back(point.x, point.y, point.z);
    }
    points.insert(points.end(), extra.begin(), extra.end());
    ivox_->insert(points);
  }
  if (extra.empty()) return;
  V3 lo = extra.front(), hi = extra.front();
  for (const auto& p : extra) {
    lo = lo.cwiseMin(p);
    hi = hi.cwiseMax(p);
  }
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
  LOG(INFO) << GREEN << " ---> [Vehicle] " << extra.size() << " points added to the map, x[" << lo.x() << ", "
            << hi.x() << "] y[" << lo.y() << ", " << hi.y() << "] z[" << lo.z() << ", " << hi.z() << "] ("
            << ms.count() << " ms)" << RESET;
}


bool SuperLIOReLoc::monitorAlignmentScan() {
  const double scan_end = measures_.lidar.end_time;
  const double scan_gap = scan_end - std::exchange(alignment_scan_end_, scan_end);
  if (scan_gap <= 0.0 || scan_gap > 0.5) return false;
  const auto& options = data_wrapper_->relocOptions();
  if (!options.still_gate) return true;
  int count = 0;
  V3 gyro = V3::Zero(), acc = V3::Zero(), m2_gyro = V3::Zero(), m2_acc = V3::Zero();
  for (const auto& imu : measures_.imu) {
    ++count;
    const V3 dg = imu.gyr - gyro;
    const V3 da = imu.acc - acc;
    gyro += dg / count;
    acc += da / count;
    m2_gyro += dg.cwiseProduct(imu.gyr - gyro);
    m2_acc += da.cwiseProduct(imu.acc - acc);
  }
  return data_wrapper_->motionTimeline().stationarySince(init_window_start_) &&
      data_wrapper_->cmdState() != ROSWrapper::CmdState::kMoving &&
      imuStill(imuStats(count, gyro, acc, m2_gyro, m2_acc));
}

bool SuperLIOReLoc::kf_init(){
  const int need_init_frames = 10;
  int& imu_cout = init_imu_count_;
  int& init_frame_count = init_frame_count_;
  V3& mean_gyro = init_mean_gyro_;
  V3& mean_acce = init_mean_acce_;

  std::optional<AlignmentResult> completed;
  if (alignment_.valid()) {
    alignment_valid_ = alignment_valid_ && !flg_get_init_guess_ && monitorAlignmentScan();
    if (alignment_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    try {
      auto result = alignment_.get();
      const double scan_age = data_wrapper_->now().seconds() - measures_.lidar.end_time;
      if (alignment_valid_ && std::abs(scan_age) <= 0.3) completed = std::move(result);
    } catch (const std::exception& error) {
      LOG(ERROR) << "Relocalization job failed: " << error.what();
    }
    if (!completed) {
      LOG(INFO) << "[Reloc] discarded background alignment; collecting a fresh window";
      imu_cout = 0;
      init_frame_count = 0;
      init_obs_data_->clear();
      mean_gyro.setZero();
      mean_acce.setZero();
      return false;
    }
  }

  /// get init guess from ROS topic.
  if(flg_get_init_guess_){
    imu_cout = 0;
    init_frame_count = 0;
    init_obs_data_->clear();
    mean_gyro = V3::Zero();
    mean_acce = V3::Zero();
    flg_get_init_guess_ = false;
    has_init_pose_ = true;
    cold_start_attempts_ = 0;
    if (data_wrapper_->localization()) data_wrapper_->setLocState(1);
    return false;
  }

  if (data_wrapper_->localization() && !has_init_pose_ && !completed) {
    if (!coldStartArmed()) return false;
    if (data_wrapper_->locState() != 1) {
      LOG(INFO) << YELLOW << " ---> [Reloc] cold start: keep still, accumulating" << RESET;
      data_wrapper_->setLocState(1);
    }
  }

  if (!completed) {
    if (init_frame_count == 0) init_window_start_ = measures_.lidar.start_time;
    CloudPtr point_cloud_pcl = CloudPtr(new PointCloudType());
    for(std::size_t i = 0; i < measures_.lidar.pc->size(); i++){
      auto p = measures_.lidar.pc->points[i];
      PointType point;
      point.x = p.x;
      point.y = p.y;
      point.z = p.z;
      point.intensity = p.intensity;
      point_cloud_pcl->points.push_back(point);
    }

    if(init_frame_count < need_init_frames){
      *init_obs_data_ += *point_cloud_pcl;
    }
    init_frame_count++;

    for(auto& imu: measures_.imu){
      imu_cout ++;
      if (imu_cout == 1) {
        init_m2_gyro_.setZero();
        init_m2_acce_.setZero();
      }
      const V3 d_gyro = imu.gyr - mean_gyro;
      const V3 d_acce = imu.acc - mean_acce;
      mean_gyro += d_gyro / imu_cout;
      mean_acce += d_acce / imu_cout;
      init_m2_gyro_ += d_gyro.cwiseProduct(imu.gyr - mean_gyro);
      init_m2_acce_ += d_acce.cwiseProduct(imu.acc - mean_acce);
    }

    if(imu_cout < 20){
      return false;
    }

    if(init_frame_count < need_init_frames){
      return false;
    }

    // The filter starts at zero velocity: never initialize from a moving window.
    if (data_wrapper_->localization() && !initWindowStill(imu_cout, mean_gyro, mean_acce)) {
      imu_cout = 0;
      init_frame_count = 0;
      init_obs_data_->clear();
      mean_gyro = V3::Zero();
      mean_acce = V3::Zero();
      return false;
    }

  }

  if (!completed) {
    LOG(INFO) << YELLOW << " ---> INIT start... obs_data size: " << init_obs_data_->size()
              << " target size: " << point_map_->size() << RESET;
  }

  if (!mean_acce.allFinite() || mean_acce.norm() < 1e-3) return false;

  V3 gravity = - mean_acce * g_gravity_norm / mean_acce.norm();
  V3 ref_gravity(0, 0, - g_gravity_norm);
  M3 init_rot = Quat::FromTwoVectors(gravity, ref_gravity).toRotationMatrix();
  V3 n = init_rot.col(0);
  double yaw = atan2(n(1), n(0));

  M3 R_yaw_inv = Eigen::AngleAxis<scalar>(-yaw, V3::UnitZ()).toRotationMatrix(); 
  M3 rot = R_yaw_inv * init_rot;

  M3 init_guess_R_ = re_init_pose_.R_ * rot;
  V3 init_guess_t_ = re_init_pose_.t_;
  M4 init_guess_T = M4::Identity();
  init_guess_T.block<3, 3>(0, 0) = init_guess_R_;
  init_guess_T.block<3, 1>(0, 3) = init_guess_t_;


  if (data_wrapper_->localization()) {
    const bool manual = has_init_pose_;
    if (!completed) {
      if (!manual) ++cold_start_attempts_;
      const auto& options = data_wrapper_->relocOptions();
      const double stamp = measures_.lidar.end_time;
      const auto& timeline = data_wrapper_->motionTimeline();
      verify_runtime_ = tracked_ && !manual;
      verify_prior_.reset();
      // A command or motion during a blind interval invalidates dead reckoning.
      if (verify_runtime_ && options.last_pose.enable && recovery_.current(stamp, options) &&
          std::max(timeline.command, timeline.wheel_motion) <= recovery_.stamp()) {
        verify_prior_ = recovery_.prior();
      }
      const bool recent = verified_pose_ && stamp >= verified_stamp_ &&
                          stamp - verified_stamp_ <= options.recovery.max_age;
      const auto search = recoverySearch(verify_runtime_, options.last_pose.enable && !skip_local_,
          verify_prior_.has_value(), recent && timeline.stationarySince(verified_stamp_), bool(kiss_));
      if (verify_prior_) {
        LOG(INFO) << "[Reloc] trusted prediction p=[" << verify_prior_->pose.topRightCorner<3,1>().transpose()
                  << "] radius=" << verify_prior_->radius << " m";
      }
      if (search == Search::Wait) {
        LOG(WARNING) << "[Reloc] no valid runtime prior or global matcher; waiting for /initialpose";
        skip_local_ = true;
        data_wrapper_->setLocState(5);
        return false;
      }
      SE3 guess = verified_pose_.value_or(SE3());
      if (manual) {
        const auto converted = data_wrapper_->initialImuPose(re_init_pose_, rot);
        if (!converted) {
          imu_cout = init_frame_count = 0;
          init_obs_data_->clear();
          return false;
        }
        guess = *converted;
        LOG(INFO) << "[Reloc] manual map <- IMU seed " << guess.matrix();
      }
      AlignmentInput input{options, std::exchange(init_obs_data_, pcl::make_shared<PointCloudType>()),
          g_lidar_imu, guess,
          rot, manual, search, verify_prior_, cold_start_attempts_, ndt_, genz_, fc_, kiss_};
      alignment_valid_ = true;
      alignment_scan_end_ = measures_.lidar.end_time;
      alignment_ = std::async(std::launch::async, &SuperLIOReLoc::alignToMap, std::move(input));
      return false;
    }
    if (!completed->aligned) {
      imu_cout = 0;
      init_frame_count = 0;
      init_obs_data_->clear();
      mean_gyro = V3::Zero();
      mean_acce = V3::Zero();
      if (!manual && !coldStartArmed()) {
        LOG(WARNING) << RED << " ---> [Reloc] cold start gave up after " << cold_start_attempts_
                     << " attempts; waiting for /initialpose" << RESET;
        data_wrapper_->setLocState(5);
      }
      return false;
    }
    init_guess_T = completed->pose;
    init_from_last_pose_ = completed->from_last_pose;
  } else {
    pcl::PointCloud<pcl::PointXYZI>::Ptr tmp_src(new pcl::PointCloud<pcl::PointXYZI>());
    pcl::transformPointCloud(*init_obs_data_, *tmp_src, g_lidar_imu.matrix().cast<float>());

    pcl::NormalDistributionsTransform<pcl::PointXYZI, pcl::PointXYZI> ndt;
    ndt.setTransformationEpsilon(1e-4);
    ndt.setEuclideanFitnessEpsilon(1e-4);
    ndt.setMaximumIterations(25);
    ndt.setResolution(1.0);
    ndt.setInputTarget(point_map_);

    pcl::IterativeClosestPoint<pcl::PointXYZI, pcl::PointXYZI> icp;
    icp.setMaxCorrespondenceDistance(4.0);
    icp.setMaximumIterations(40);
    icp.setTransformationEpsilon(1e-4);
    icp.setEuclideanFitnessEpsilon(1e-4);
    icp.setRANSACIterations(0);
    icp.setInputTarget(point_map_);

    ndt.setInputSource(tmp_src);
    icp.setInputSource(tmp_src);

    pcl::PointCloud<pcl::PointXYZI>::Ptr unused_result(new pcl::PointCloud<pcl::PointXYZI>());
    ndt.align(*unused_result, init_guess_T.matrix().cast<float>());
    icp.align(*unused_result, ndt.getFinalTransformation());

    if (!ndt.hasConverged() || !icp.hasConverged() ||
        !icp.getFinalTransformation().allFinite() || !std::isfinite(icp.getFitnessScore()) ||
        icp.getFitnessScore() > 1.5)
    // if (icp.hasConverged() == false)
    {
      /// reset init state.
      imu_cout = 0;
      init_frame_count = 0;
      init_obs_data_->clear();
      mean_gyro = V3::Zero();
      mean_acce = V3::Zero();
      LOG(INFO) << RED << " ---> Global ICP Converged Fail! FitnessScore: " << icp.getFitnessScore() << RESET;
      return false;
    } else{
      init_guess_T = icp.getFinalTransformation().cast<scalar>();
      LOG(INFO) << GREEN << " ---> Global ICP Converged Succeed! FitnessScore: " << icp.getFitnessScore() << RESET;
    }
  }

  LOG(INFO) << GREEN << "\n" << init_guess_T << RESET;

  ESKF::Options options;
  options.gyro_var_ = g_imu_ng;
  options.acce_var_ = g_imu_na;
  options.bias_gyro_var_ = g_imu_nbg;
  options.bias_acce_var_ = g_imu_nba;
  options.num_iterations_ = g_kf_max_iterations;
  options.quit_eps_ = g_kf_quit_eps;

  float imu_scale = g_gravity_norm / mean_acce.norm();
  kf_->SetInitialConditions(options, mean_gyro, V3::Zero(), imu_scale, ref_gravity);
  auto state = kf_->GetSysState();
  /// The horizontal initial state of the imu in the robot coordinate system.
  state.R = SO3(init_guess_T.block<3, 3>(0, 0));
  state.p = init_guess_T.block<3, 1>(0, 3);
  state.timestamp = -1.0;
  kf_->SetX(state);
  sys_init_pose_ = kf_->GetSE3();

  {
    init_obs_data_->clear();
    data_wrapper_->set_initial_data(re_init_pose_, flg_get_init_guess_, true);
  }

  if (data_wrapper_->localization()) {
    const int frames = data_wrapper_->relocOptions().verify.frames;
    verify_total_ = verify_runtime_ ? std::max(1, frames) : frames;
    if (completed && completed->origin_frames && !verify_runtime_)
      verify_total_ = *completed->origin_frames;
    verify_left_ = verify_total_;
    pending_anchor_ = true;
    verify_anchor_ = state.p;
    scan_motion_.reset(measures_.lidar.end_time, kf_->GetNavState());
    verify_check_drift_ = true;
    verify_min_ratio_ = 1.0;
    verify_max_drift_ = verify_max_speed_ = 0.0;
    if (verify_left_ > 0)
      LOG(INFO) << YELLOW << " ---> [Verify] tracking " << verify_left_ << " scans before reporting GOOD" << RESET;
    data_wrapper_->setLocState(verify_left_ > 0 ? 1 : 2);
  }
  return true;
}


SuperLIOReLoc::AlignmentResult SuperLIOReLoc::alignToMap(const AlignmentInput& input) {
  const auto& options = input.options;
  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&start]() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
  };

  CloudPtr src_imu(new PointCloudType());
  pcl::transformPointCloud(*input.observations, *src_imu, input.lidar_imu.matrix().cast<float>());
  CloudPtr query(new PointCloudType());
  {
    const float leaf = static_cast<float>(options.genz.source_voxel);
    pcl::VoxelGrid<PointType> grid;
    grid.setLeafSize(leaf, leaf, leaf);
    grid.setInputCloud(src_imu);
    grid.filter(*query);
  }

  Eigen::Matrix4d T;
  Selection selection = Selection::kNone;
  // Failed manual or global verification must not retire the local seed.
  AlignmentResult result;
  if (input.manual) {
    // Already converted to map <- IMU on the ROS executor.
    selection = selectCandidate(
        input, query, {input.guess.matrix().cast<double>()},
        options.fc.max_delta_trans_manual, options.fc.max_delta_rot_deg_manual, 1, "initialpose", T);
  } else {
    Eigen::Matrix4d T_level_imu = Eigen::Matrix4d::Identity();
    T_level_imu.block<3, 3>(0, 0) = input.level_rot.cast<double>();

    if (input.search == Search::Predicted) {
      const auto guesses = input.prior->seeds(T_level_imu.topLeftCorner<3,3>());
      selection = selectCandidate(input, query, guesses, options.last_pose.max_delta_trans,
                                  options.last_pose.max_delta_rot_deg, 1, "predicted", T);
      result.from_last_pose = selection == Selection::kAccepted;
    } else if (input.search == Search::Verified) {
      // Position and yaw from the last GOOD pose, roll/pitch from this window's gravity.
      const Eigen::Matrix3d R_map_level =
          input.guess.R_.cast<double>() * T_level_imu.block<3, 3>(0, 0).transpose();
      Eigen::Matrix4d T_map_level = Eigen::Matrix4d::Identity();
      T_map_level.block<3, 3>(0, 0) = Eigen::AngleAxisd(std::atan2(R_map_level(1, 0), R_map_level(0, 0)),
                                                        Eigen::Vector3d::UnitZ()).toRotationMatrix();
      T_map_level.block<3, 1>(0, 3) = input.guess.t_.cast<double>();
      selection = selectCandidate(input, query, {T_map_level * T_level_imu}, options.last_pose.max_delta_trans,
                                  options.last_pose.max_delta_rot_deg, 1, "last pose", T);
      result.from_last_pose = selection == Selection::kAccepted;
    }

    const auto& origin = options.origin_prior;
    if (input.search == Search::Startup && selection == Selection::kNone && origin.enable) {
      std::vector<Eigen::Matrix4d> guesses;
      for (double yaw = 0; yaw < 360.0 - 1e-6; yaw += origin.yaw_step_deg) {
        Eigen::Matrix4d T_map_level = Eigen::Matrix4d::Identity();
        T_map_level.block<3, 3>(0, 0) =
            Eigen::AngleAxisd(yaw * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        T_map_level.block<3, 1>(0, 3) = Eigen::Vector3d(origin.x, origin.y, origin.z);
        guesses.push_back(T_map_level * T_level_imu);
      }
      selection = selectCandidate(input, query, guesses, origin.max_delta_trans,
                                  origin.yaw_step_deg / 2 + 10.0, 1, "origin", T, &result.origin_frames);
    }
    // An ambiguous scene stays ambiguous for KISS: retry with the next window.
    if (selection == Selection::kNone && input.kiss) {
      CloudPtr level(new PointCloudType());
      pcl::transformPointCloud(*src_imu, *level, T_level_imu.cast<float>());
      std::vector<Eigen::Matrix4d> guesses;
      for (const auto& kiss : input.kiss->Match(level))
        if (kiss.valid) guesses.push_back(kiss.T_map_query * T_level_imu);
      selection = selectCandidate(input, query, guesses, options.fc.max_delta_trans_kiss,
                                  options.fc.max_delta_rot_deg_kiss,
                                  static_cast<std::size_t>(options.kiss.min_agreeing_candidates),
                                  "kiss", T);
    }
  }

  if (selection != Selection::kAccepted) {
    LOG(WARNING) << RED << " ---> [FC-Init] " << (input.manual ? "initialpose" : "cold start attempt ")
                 << (input.manual ? std::string() : std::to_string(input.attempt))
                 << " failed (" << elapsed() << " ms)" << RESET;
    return result;
  }
  LOG(INFO) << GREEN << " ---> [FC-Init] accepted (" << elapsed() << " ms)" << RESET;
  result.pose = T.cast<scalar>();
  result.aligned = true;
  return result;
}


SuperLIOReLoc::Selection SuperLIOReLoc::selectCandidate(
    const AlignmentInput& input, const CloudPtr& query, const std::vector<Eigen::Matrix4d>& guesses, double max_delta_trans,
    double max_delta_rot_deg, std::size_t min_passed, const char* label, Eigen::Matrix4d& T_map_imu, std::optional<int>* origin_frames) {
  const auto& options = input.options;
  struct Passed {
    Eigen::Matrix4d T;
    FcGate::Report report;
  };
  // The target is immutable during alignment. NDT also stores mutable source,
  // search trees and optimizer state, so never shallow-copy a matcher.
  std::vector<Passed> results(guesses.size());
  auto evaluate = [&](std::size_t i, Ndt& ndt) {
    auto& refined = results[i].T;
    auto& report = results[i].report;
    refined = guesses[i];
    PointCloudType unused;
    ndt.align(unused, guesses[i].cast<float>());
    const Eigen::Matrix4d coarse = ndt.getFinalTransformation().cast<double>();
    if (ndt.hasConverged() && coarse.allFinite()) refined = coarse;
    if (input.genz->Refine(query, refined, refined))
      report = input.fc->Check(query, guesses[i], refined, max_delta_trans, max_delta_rot_deg);
    if (input.prior && !input.prior->accepts(refined)) {
      LOG(INFO) << "[Reloc] " << label << " candidate " << i + 1 << " outside recovery prior: "
                << input.prior->distance(refined) << " m, " << input.prior->rotation(refined) << " deg";
      report.pass = false;
    }
  };
  if (guesses.empty()) return Selection::kNone;
  const int lanes = origin_frames ? std::min<int>(options.origin_prior.workers, guesses.size()) : 1;
  auto run = [&](Ndt& ndt, int lane) {
    ndt.setInputSource(query);
    for (std::size_t i = lane; i < guesses.size(); i += lanes) evaluate(i, ndt);
  };
  if (lanes == 1) {
    run(*input.ndt, 0);
  } else {
    const auto target = input.ndt->getInputTarget();
    const auto epsilon = input.ndt->getTransformationEpsilon();
    const auto iterations = input.ndt->getMaximumIterations();
    const auto resolution = input.ndt->getResolution();
    // Bound nested GenZ TBB work within the same arena.
    tbb::task_arena arena(lanes);
    arena.execute([&] {
      tbb::parallel_for(0, lanes, [&](int lane) {
        if (lane == 0) return run(*input.ndt, lane);
        Ndt local;
        local.setTransformationEpsilon(epsilon);
        local.setMaximumIterations(iterations);
        local.setResolution(resolution);
        local.setInputTarget(target);
        run(local, lane);
      });
    });
  }

  // Stable seed order preserves the serial tie-break and log order.
  std::vector<Passed> passed;
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& [refined, report] = results[i];
    const Eigen::Vector3d t = refined.block<3, 1>(0, 3);
    LOG(INFO) << (report.pass ? GREEN : RED) << " ---> [FC-Init] " << label << " candidate "
              << i + 1 << "/" << guesses.size() << (report.pass ? " PASS" : " REJECT")
              << " t=[" << t.transpose() << "]: " << report.Describe() << RESET;
    if (report.pass) passed.push_back({refined, report});
  }
  if (passed.empty()) return Selection::kNone;

  // Preserve the startup ordering. In recovery, rank geometrically valid
  // hypotheses by agreement with independent odometry before the wall score.
  const auto best = std::max_element(passed.begin(), passed.end(), [&](const auto& a, const auto& b) {
    if (input.prior) {
      const auto& prior = *input.prior;
      auto cost = [&](const auto& candidate) {
        return prior.distance(candidate.T) / prior.radius + prior.rotation(candidate.T) / prior.angle_deg;
      };
      const double ca = cost(a), cb = cost(b);
      if (ca != cb) return ca > cb;
    }
    return a.report.wall_inlier_ratio < b.report.wall_inlier_ratio;
  });
  for (const auto& other : passed) {
    const double dt = (other.T.block<3, 1>(0, 3) - best->T.block<3, 1>(0, 3)).norm();
    const double dr = Eigen::AngleAxisd(Eigen::Matrix3d(
        best->T.block<3, 3>(0, 0).transpose() * other.T.block<3, 3>(0, 0))).angle() * 180.0 / M_PI;
    if (dt > options.fc.ambiguity_trans || dr > options.fc.ambiguity_rot_deg) {
      LOG(WARNING) << RED << " ---> [FC-Init] " << label << ": ambiguous, passing candidates "
                   << dt << " m / " << dr << " deg apart" << RESET;
      return Selection::kAmbiguous;
    }
  }
  if (passed.size() < min_passed) {
    LOG(WARNING) << RED << " ---> [FC-Init] " << label << ": " << passed.size()
                 << " passing candidate(s), need " << min_passed << " that agree" << RESET;
    return Selection::kNone;
  }
  if (origin_frames) {
    const auto& r = best->report;
    *origin_frames = originVerifyFrames(options.verify.frames, options.origin_prior.adaptive_verify,
        input.attempt, r.inlier_ratio, r.wall_inlier_ratio, r.coverage, r.rmse,
        r.delta_trans, r.delta_rot_deg);
    LOG(INFO) << "[FC-Init] origin workers=" << lanes << " verify_frames=" << **origin_frames
              << " best: " << r.Describe();
  }
  T_map_imu = best->T;
  return Selection::kAccepted;
}


void SuperLIOReLoc::dropLastPoseGuess() {
  // Keep the independent reachability check even when switching to KISS.
  if (!init_from_last_pose_) return;
  skip_local_ = true;
  init_from_last_pose_ = false;
  LOG(WARNING) << "[Reloc] last pose rejected while verifying; skipping local seeds";
}


void SuperLIOReLoc::setVehicle(VV3 points, scalar yaw) {
  vehicle_points_ = std::move(points);
  rebuildFixedIndex(vehicle_points_);  // also drops a previous vehicle's map update
  if (!layer_cloud_.empty()) {
    layer_cloud_.clear();
    data_wrapper_->pubVehicleLayer(layer_cloud_);
  }
  if (vehicle_points_.empty()) return;
  vehicle_cos_ = std::cos(yaw);
  vehicle_sin_ = std::sin(yaw);
  region_lo_ = V3::Constant(std::numeric_limits<scalar>::max());
  region_hi_ = V3::Constant(std::numeric_limits<scalar>::lowest());
  for (const auto& p : vehicle_points_) {
    const V3 box(vehicle_cos_ * p.x() + vehicle_sin_ * p.y(), -vehicle_sin_ * p.x() + vehicle_cos_ * p.y(), p.z());
    region_lo_ = region_lo_.cwiseMin(box);
    region_hi_ = region_hi_.cwiseMax(box);
  }
  // Doors swing out sideways and stand taller than the modeled band.
  const scalar margin = std::max<scalar>(0, data_wrapper_->relocOptions().vehicle.update.margin);
  region_lo_ -= V3(margin, margin, 0.1);
  region_hi_ += V3(margin, margin, 0.5);
  if (map_updater_) {
    map_updater_->purgePendingInZone([this](const V3& p) { return inVehicleExclusionZone(p); });
  }
}

bool SuperLIOReLoc::inVehicleRegion(const V3& p) const {
  const V3 box(vehicle_cos_ * p.x() + vehicle_sin_ * p.y(), -vehicle_sin_ * p.x() + vehicle_cos_ * p.y(), p.z());
  return (box.array() >= region_lo_.array()).all() && (box.array() <= region_hi_.array()).all();
}

bool SuperLIOReLoc::inVehicleExclusionZone(const V3& p) const {
  if (vehicle_points_.empty()) return false;
  const scalar pad = static_cast<scalar>(data_wrapper_->relocOptions().map_update.vehicle_exclude_margin);
  const V3 lo = region_lo_ - V3(pad, pad, scalar(0.5));
  const V3 hi = region_hi_ + V3(pad, pad, scalar(0.5));
  const V3 box(vehicle_cos_ * p.x() + vehicle_sin_ * p.y(), -vehicle_sin_ * p.x() + vehicle_cos_ * p.y(), p.z());
  return (box.array() >= lo.array()).all() && (box.array() <= hi.array()).all();
}

void SuperLIOReLoc::updateVehicleLayer() {
  const auto& update = data_wrapper_->relocOptions().vehicle.update;
  const bool collecting = update.enable && !vehicle_points_.empty() && data_wrapper_->vehicleCollecting();
  if (collecting != layer_collecting_) {
    layer_collecting_ = collecting;
    LOG(INFO) << GREEN << " ---> [Vehicle] map update " << (collecting ? "started" : "stopped") << ": "
              << layer_cloud_.size() << " cells so far" << RESET;
  }
  // Only from a currently healthy tracked pose: verify finite state and >= 10 matches on THIS
  // scan (UpdateMap runs ahead of Output()'s LOST transition).
  if (!collecting || data_wrapper_->locState() != 2 || verify_left_ > 0 || !motion_.collect_map) return;
  const auto nav = kf_->GetNavState();
  const auto& verify = data_wrapper_->relocOptions().verify;
  if (!nav.p.allFinite() || !nav.R.R_.allFinite() || !nav.v.allFinite() || nav.v.norm() > verify.max_speed) return;
  std::size_t matched = 0;
  for (std::size_t i = 0; i < effect_knn_num_; ++i) {
    if (effect_mask_[effect_knn_idxs_[i]]) ++matched;
  }
  const std::size_t scan_points = ds_undistort_->size();
  const double match_ratio = scan_points > 0 ? static_cast<double>(matched) / scan_points : 0.0;
  if (matched < 10 || match_ratio < verify.min_match_ratio) return;

  const SE3 pose(nav.R, nav.p);
  const V3 lever_arm = g_lidar_imu.t_;
  const scalar min_range2 = update.min_range * update.min_range;
  VV3 points;
  points.reserve(ds_undistort_->size());
  for (std::size_t i = 0; i < ds_undistort_->size(); ++i) {
    const V3& body = points_body_v3_[i];
    if ((body - lever_arm).squaredNorm() < min_range2) continue;
    const V3 world = pose.R_ * body + pose.t_;
    if (inVehicleRegion(world)) points.push_back(world);
  }
  if (ivox_->insertNew(points, &layer_cloud_) > 0) {
    worker_index_.reset();
    data_wrapper_->pubVehicleLayer(layer_cloud_);
  }
}

void SuperLIOReLoc::updateDynamicMap() {
  if (!map_updater_ || !map_updater_->canPersistMap()) return;
  if (data_wrapper_->locState() != 2 || verify_left_ > 0) return;

  const auto state = kf_->GetSysState();
  if (!state.p.allFinite() || !state.R.R_.allFinite() || !state.v.allFinite() || !state.bg.allFinite()) return;

  const auto& cfg = data_wrapper_->relocOptions().map_update;
  const bool collect_evidence = motion_.collect_map &&
      !(cfg.pause_during_driverseat && data_wrapper_->vehicleCollecting());
  std::size_t matched = 0;
  std::size_t base_matched = 0;
  int base_wall_matched = 0;
  double sq_err_sum = 0.0;
  std::unordered_map<Eigen::Vector2i, std::pair<Eigen::Matrix2d, int>, DynamicMapUpdater::Grid2DHash>
      wall_blocks;
  if (collect_evidence) wall_blocks.reserve(64);

  for (std::size_t i = 0; i < effect_knn_num_; ++i) {
    const int idx = effect_knn_idxs_[i];
    if (!effect_mask_[idx]) continue;
    ++matched;
    if (!collect_evidence) {
      // The commit scheduler only needs the healthy-scan gate on these frames.
      if (matched >= 10) break;
      continue;
    }

    const double err = static_cast<double>(effect_errors_[idx]);
    const bool is_l0 = (effect_base_mask_[idx] != 0);
    if (!is_l0) continue;

    ++base_matched;
    sq_err_sum += err * err;

    const auto& abcd = abcd_vec_[idx];
    // Non-ground structural plane (vertical wall / pillar / cabinet): |n_z| < 0.65.
    if (std::abs(abcd[2]) < 0.65) {
      const Eigen::Vector2d n_xy(abcd[0], abcd[1]);
      const double n_xy_norm2 = n_xy.squaredNorm();
      if (n_xy_norm2 > 0.25) {
        ++base_wall_matched;
        const V3 p_world = state.R.R_ * points_body_v3_[idx] + state.p;
        const Eigen::Vector2i bkey(static_cast<int>(std::floor(p_world.x())),
                                   static_cast<int>(std::floor(p_world.y())));
        auto& blk = wall_blocks.try_emplace(bkey, Eigen::Matrix2d::Zero(), 0).first->second;
        // Cap per-1m-block weight at 4 samples so one dense near wall cannot mask corridor slip.
        if (blk.second < 4) {
          const Eigen::Vector2d u_xy = n_xy / std::sqrt(n_xy_norm2);
          blk.first.noalias() += u_xy * u_xy.transpose();
          blk.second += 1;
        }
      }
    }
  }

  // Never feed or commit map updates on a scan that is about to trigger LOST in Output().
  if (matched < 10) return;

  const double stamp = state.timestamp > 0.0 ? state.timestamp : data_wrapper_->now().seconds();

  DynamicMapUpdater::ScanUpdateInput in;
  in.stamp = stamp;
  in.frame_still = motion_.apply_standstill;
  if (collect_evidence) {
    Eigen::Matrix2d H_xy = Eigen::Matrix2d::Zero();
    for (const auto& [bkey, blk] : wall_blocks) {
      H_xy += blk.first;
    }
    const double tr = H_xy(0, 0) + H_xy(1, 1);
    const double diff = H_xy(0, 0) - H_xy(1, 1);
    const double disc = std::sqrt(diff * diff + 4.0 * H_xy(0, 1) * H_xy(0, 1));
    const double lambda_min = std::max(0.0, 0.5 * (tr - disc));
    const double anisotropy = (tr > 1e-6) ? (lambda_min / tr) : 0.0;
    const double base_rmse =
        (base_matched > 0) ? std::sqrt(sq_err_sum / static_cast<double>(base_matched)) : 1e9;

    double omega_sum = 0.0;
    double omega_peak = 0.0;
    for (const auto& imu : measures_.imu) {
      const double w = (imu.gyr - state.bg).norm();
      omega_sum += w;
      omega_peak = std::max(omega_peak, w);
    }
    const double mean_omega = measures_.imu.empty() ? 0.0 : (omega_sum / measures_.imu.size());


    in.pose = SE3(state.R, state.p);
    in.lidar_lever_arm = g_lidar_imu.t_;
    in.velocity = state.v;
    in.angular_speed = std::max(mean_omega, 0.7 * omega_peak);
    in.driverseat_collecting = data_wrapper_->vehicleCollecting();
    in.ds_size = ds_undistort_->size();
    in.matched = matched;
    in.base_matched = base_matched;
    in.observability_checked = true;
    in.match_rmse = base_rmse;
    in.base_wall_matched = base_wall_matched;
    in.wall_min_eigenvalue = lambda_min;
    in.wall_anisotropy = anisotropy;
  }

  // A running job owns the updater and its working index. When busy, leave
  // the current scan to localization and offer the next available scan.
  CloudPtr scan;
  VV3 origins;
  std::vector<uint8_t> valid;
  if (collect_evidence) {
    scan = pcl::make_shared<PointCloudType>(*scan_undistort_full_);
    origins = scan_ray_origins_imu_;
    valid = scan_undistort_valid_;
  }
  const bool has_vehicle = !vehicle_points_.empty();
  const scalar pad = static_cast<scalar>(cfg.vehicle_exclude_margin);
  const V3 lo = region_lo_ - V3(pad, pad, scalar(0.5));
  const V3 hi = region_hi_ + V3(pad, pad, scalar(0.5));
  in.in_vehicle_zone = [has_vehicle, lo, hi, c = vehicle_cos_, s = vehicle_sin_](const V3& p) {
    const V3 box(c * p.x() + s * p.y(), -s * p.x() + c * p.y(), p.z());
    return has_vehicle && (box.array() >= lo.array()).all() && (box.array() <= hi.array()).all();
  };
  if (!map_worker_.joinable()) startMapWorker();
  std::packaged_task<MapUpdateResult()> job(
      [this, in = std::move(in), scan = std::move(scan), origins = std::move(origins),
       valid = std::move(valid), index = ivox_, retired = std::move(retired_index_)]() mutable {
        const auto start = std::chrono::steady_clock::now();
        retired.reset();
        MapUpdateResult result;
        if (scan) {
          if (!worker_index_) worker_index_ = index->cloneVoxels();
          in.scan_undistort_imu = scan.get();
          in.scan_ray_origins_imu = &origins;
          in.scan_undistort_valid = &valid;
          if (map_updater_->processScan(in, *worker_index_)) {
            result.index = worker_index_->cloneVoxels();
            result.patch = map_updater_->buildPatchDebugCloud();
          }
        }
        map_updater_->maybeScheduleCommit(in.stamp, in.frame_still);
        map_updater_->pollCommitResult(result.commit);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (elapsed >= std::chrono::milliseconds(100)) {
          LOG(INFO) << "[LocLatency] scan_end=" << std::fixed << std::setprecision(6) << in.stamp
                    << " map_worker_ms=" << std::chrono::duration<double, std::milli>(elapsed).count();
        }
        return result;
      });
  map_job_ = job.get_future();
  {
    std::lock_guard lock(map_worker_mutex_);
    queued_map_job_ = std::move(job);
  }
  map_worker_ready_.notify_one();
}

void SuperLIOReLoc::startMapWorker() {
  map_worker_ = std::jthread([this](std::stop_token stop) {
    for (;;) {
      std::packaged_task<MapUpdateResult()> job;
      {
        std::unique_lock lock(map_worker_mutex_);
        if (!map_worker_ready_.wait(lock, stop, [this] { return queued_map_job_.valid(); })) return;
        job = std::move(queued_map_job_);
      }
      job();
    }
  });
}

void SuperLIOReLoc::finishMapUpdate(bool wait) {
  if (!map_job_.valid()) return;
  if (!wait && map_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  MapUpdateResult result;
  try {
    result = map_job_.get();
  } catch (const std::exception& error) {
    LOG(ERROR) << "Dynamic map job failed: " << error.what();
    worker_index_.reset();
    rebuildFixedIndex(vehicle_points_);
    ivox_->insertNew(layer_cloud_);
    return;
  }
  if (result.index) {
    retired_index_ = std::exchange(ivox_, std::move(result.index));
    data_wrapper_->pubMapPatch(result.patch);
  }
  applyCommitResult(std::move(result.commit));
}

void SuperLIOReLoc::applyCommitResult(DynamicMapUpdater::CommitResult&& commit) {
  if (!commit.success) return;
  if (commit.pcd_synced && commit.updated_map) {
    alignment_valid_ = false;
    point_map_ = commit.updated_map;
    data_wrapper_->set_global_map(point_map_);
  }
  if (commit.reloc_targets_rebuilt) {
    if (commit.ndt) ndt_ = commit.ndt;
    if (commit.genz) genz_ = std::move(commit.genz);
    if (commit.fc) fc_ = std::move(commit.fc);
    if (data_wrapper_->relocOptions().cold_start.enable) {
      kiss_ = std::move(commit.kiss);
    }
  }
  if (commit.pgm_updated && !commit.map_yaml_path.empty()) {
    data_wrapper_->notifyNav2MapReload(commit.map_yaml_path);
  }
  if (commit.pcd_synced) {
    LOG(INFO) << GREEN << " ---> [MapUpdate] swapped persisted map & reloc targets (gen="
              << commit.generation << ", points=" << (point_map_ ? point_map_->size() : 0)
              << ", +L1=" << commit.added_voxels << ", -L1=" << commit.removed_voxels << ")" << RESET;
  } else if (commit.pgm_updated) {
    LOG(INFO) << GREEN << " ---> [MapUpdate] completed deferred occupancy sync (gen="
              << commit.generation << ")" << RESET;
  }
}

bool SuperLIOReLoc::resetMapToOrigin(std::string& message) {
  alignment_valid_ = false;
  finishMapUpdate(true);
  if (!map_updater_) {
    message = "DynamicMapUpdater is not initialized";
    return false;
  }
  CloudPtr restored_map;
  std::string yaml_path;
  bool pgm_restored = false;
  if (!map_updater_->resetToOrigin(restored_map, yaml_path, pgm_restored, message)) {
    data_wrapper_->resetInputWatchdog();
    return false;
  }

  const auto& options = data_wrapper_->relocOptions();
  auto new_genz = std::make_unique<GenzRefiner>(options.genz);
  auto new_fc = std::make_unique<FcGate>(options.fc);
  if (!new_genz->SetTarget(restored_map) || !new_fc->SetTarget(restored_map)) {
    message += " (failed to rebuild GenZ/FC targets)";
    data_wrapper_->resetInputWatchdog();
    return false;
  }

  auto new_ndt = pcl::NormalDistributionsTransform<PointType, PointType>::Ptr(
      new pcl::NormalDistributionsTransform<PointType, PointType>());
  new_ndt->setTransformationEpsilon(1e-4);
  new_ndt->setMaximumIterations(25);
  new_ndt->setResolution(1.0);
  new_ndt->setInputTarget(restored_map);

  // Restoring the map must not turn a running session into a startup.
  recovery_ = {};
  verified_pose_.reset();
  point_map_ = restored_map;
  rebuildFixedIndex(vehicle_points_);
  if (!layer_cloud_.empty()) {
    ivox_->insertNew(layer_cloud_);
  }

  ndt_ = std::move(new_ndt);
  genz_ = std::move(new_genz);
  fc_ = std::move(new_fc);
  if (options.cold_start.enable) {
    auto new_kiss = std::make_unique<KissGlobalMatcher>(options.kiss);
    if (new_kiss->SetTarget(point_map_)) kiss_ = std::move(new_kiss);
    else kiss_.reset();
  }

  data_wrapper_->set_global_map(point_map_);
  data_wrapper_->pubMapPatch(map_updater_->buildPatchDebugCloud());
  if (pgm_restored && !yaml_path.empty()) {
    data_wrapper_->notifyNav2MapReload(yaml_path);
  }
  data_wrapper_->resetInputWatchdog();
  LOG(INFO) << GREEN << " ---> [MapUpdate] reset_map_to_origin succeeded: " << message << RESET;
  return true;
}

void SuperLIOReLoc::checkTracking() {
  tracking_decision_ = RecoveryTrack::Decision::Accept;
  if (pending_anchor_ || data_wrapper_->locState() != 2) return;
  const auto& options = data_wrapper_->relocOptions();
  const auto state = kf_->GetNavState();
  const auto pose = state.GetSE3().matrix().cast<double>().eval();
  tracking_decision_ = recovery_.check(pose, state.v.cast<double>(), recovery_motion_, options);
  if (tracking_decision_ != RecoveryTrack::Decision::Accept) {
    LOG(WARNING) << "[Reloc] wheel/pose conflict, speed=" << state.v.norm()
                 << " m/s, suppressing scan";
  }

  const auto& m = options.map_update;
  int matched = 0, base = 0, walls = 0;
  double errors = 0;
  for (std::size_t i = 0; i < effect_knn_num_; ++i) {
    const auto idx = effect_knn_idxs_[i];
    if (!effect_mask_[idx]) continue;
    ++matched;
    if (!effect_base_mask_[idx]) continue;
    ++base;
    if (std::abs(abcd_vec_[idx][2]) < 0.65) ++walls;
    errors += effect_errors_[idx] * effect_errors_[idx];
  }
  const bool supported = matched >= std::max(10, m.min_matched_points) &&
      matched >= m.min_match_ratio * ds_undistort_->size() &&
      base >= m.min_base_matched && base >= m.min_base_ratio * matched &&
      walls >= m.min_base_wall_matched && errors <= base * m.max_match_rmse * m.max_match_rmse;
  recovery_.observe(pose, supported, recovery_motion_ &&
                    (motion_.apply_standstill || motion_.motion_confirmed), options);
}

void SuperLIOReLoc::UpdateMap() {
  if (data_wrapper_->localization()) {
    scan_motion_.finish(motion_, measures_.lidar.end_time, kf_->GetNavState(),
                        data_wrapper_->relocOptions(), scan_omega_);
    checkTracking();
    if (tracking_decision_ != RecoveryTrack::Decision::Accept || map_job_.valid()) return;
    updateVehicleLayer();
    updateDynamicMap();
    return;
  }
  if(!g_update_map) return;
  
  static int __update_delay = 100;
  if(__update_delay > 0){
    __update_delay--;
    std::cout << "Update map Delay: " << 100 - __update_delay << " %" << std::endl;
    return;
  }

  const size_t ptsize = ds_undistort_->size();
  if (ptsize == 0) return;
  
  last_pose_ = kf_->GetSE3();
  points_world_v3_.resize(ptsize);
  
  const auto R = last_pose_.R_;
  const auto t = last_pose_.t_;
  
  for (size_t i = 0; i < ptsize; ++i) {
    const auto& pt = points_body_v3_[i];
    points_world_v3_[i] = R * pt + t;
  }
  
  ivox_->insert(points_world_v3_);

}


void SuperLIOReLoc::Output() {
  auto state = kf_->GetNavState();
  if (data_wrapper_->localization()) {
    std::size_t matched = 0;
    for (std::size_t i = 0; i < effect_knn_num_; ++i)
      if (effect_mask_[effect_knn_idxs_[i]]) ++matched;
    if (tracking_decision_ == RecoveryTrack::Decision::Lost) {
      LOG(WARNING) << "[Loc] LOST: sustained wheel/pose conflict";
      data_wrapper_->setLocState(4);
      return;
    }
    if (!state.p.allFinite() || !state.R.R_.allFinite() || !state.v.allFinite() || matched < 10) {
      if (data_wrapper_->locState() != 4) {
        LOG(WARNING) << RED << " ---> [Loc] LOST: "
                     << (state.p.allFinite() && state.R.R_.allFinite() && state.v.allFinite() ? "" : "non-finite state, ")
                     << "matched " << matched << "/" << effect_knn_num_ << " points (min 10), p=["
                     << state.p.transpose() << "]" << RESET;
      }
      data_wrapper_->setLocState(4);
      // Lost inside the verification window: the guess was wrong just the same.
      if (verify_left_ > 0) dropLastPoseGuess();
      return;
    }
    if (tracking_decision_ == RecoveryTrack::Decision::Suspect) return;
    if (verify_left_ > 0) {
      // Publish nothing until the window passes: downstream must not act on it.
      if (!verifyScan(state, matched)) {
        verify_left_ = 0;
        verify_failed_ = true;
        dropLastPoseGuess();
        return;
      }
      if (--verify_left_ > 0) return;
      LOG(INFO) << GREEN << " ---> [Verify] passed: min match " << verify_min_ratio_ << ", max drift "
                << verify_max_drift_ << " m" << (verify_check_drift_ ? " (drift checked)" : " (moving)")
                << ", max |v| " << verify_max_speed_ << " m/s" << RESET;
    }
    // DEGRADED is left by the input watchdog once this output is out.
    if (data_wrapper_->locState() != 3) data_wrapper_->setLocState(2);
    if (pending_anchor_) {
      pending_anchor_ = false;
      verified_pose_ = state.GetSE3();
      verified_stamp_ = measures_.lidar.end_time;
      recovery_ = {};
      if (recovery_motion_ && (motion_.apply_standstill || motion_.motion_confirmed))
        recovery_.seed(verified_pose_->matrix().cast<double>(), verified_stamp_, data_wrapper_->relocOptions());
      tracked_ = true;
      cold_start_attempts_ = 0;
      skip_local_ = verify_runtime_ = init_from_last_pose_ = false;
      verify_prior_.reset();
    }
  }
  data_wrapper_->pub_odom(state);

  Eigen::Matrix4f transformation = Eigen::Matrix4f::Identity();
  transformation.block<3, 3>(0, 0) = state.R.R_.cast<float>();
  transformation.block<3, 1>(0, 3) = state.p.cast<float>();

  CloudPtr world_pc(new PointCloudType());
  
  if(g_visual_map){
    static int count = -1;
    count++;
    if(count % g_pub_step != 0){
      return;
    }
    count = 0;
    if(g_visual_dense){
      pcl::transformPointCloud(*scan_undistort_full_, *world_pc, transformation);
      data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
    }else{
      pcl::transformPointCloud(*ds_undistort_, *world_pc, transformation);
      data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
    }
  }

}



} // namespace END.
