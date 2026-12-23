
#include "lio/super_lio.h"
#include "lio/matching_quality.h"

#include <sys/resource.h>
#include <ctime>
#include <fstream>
#include <unordered_map>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/concurrent_vector.h>
#include <tbb/enumerable_thread_specific.h>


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


void SuperLIO::init(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);
  
  scan_undistort_full_.reset(new PointCloudType());
  ds_undistort_.reset(new PointCloudType());
  world_pc_.reset(new PointCloudType());
  ds_world_.reset(new PointCloudType());

  if(g_save_map){
    point_map_.reset(new PointCloudType());
  }
  if (g_enable_keyframe_pub || g_enable_backend) {
    keyframe_manager_ = std::make_unique<KeyframeManager>(
      g_loop_kf_trans_thresh, g_loop_kf_rot_thresh,
      static_cast<std::size_t>(std::max(1, g_loop_submap_scan_num)),
      g_loop_submap_voxel_size,
      [wrapper = data_wrapper_](const LoopKeyframe & keyframe) {
        wrapper->pub_keyframe(
          keyframe.id, keyframe.state, keyframe.cloud);
      });
  }
  
  points_world_v3_.reserve(21000);
  effect_mask_.assign(20000, 0);
  effect_knn_mask_.assign(20000, 0);
  effect_base_mask_.assign(20000, 0);
  effect_errors_.assign(20000, 0.0f);
  abcd_vec_.resize(20000);
  effect_knn_idxs_.resize(20000);
  voxel_grid_fliter_.setLeafSize(g_voxel_fliter_size);

  state_fn_ = &SuperLIO::stateWaitKFInit;

  LOG(INFO) << GREEN << " ---> [SuperLIO]: initialized." << RESET;
}


void SuperLIO::stateWaitKFInit()
{
  if (kf_init()) {
    state_fn_ = &SuperLIO::stateWaitMapInit;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: KF init done" << RESET;
  }
}

void SuperLIO::stateWaitMapInit()
{
  if (map_init()) {
    kf_->init_ = true;
    state_fn_ = &SuperLIO::stateProcess;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: Map init done" << RESET;
  }
}

void SuperLIO::Reset(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);
  data_wrapper_->clear();

  scan_undistort_full_->clear();
  scan_ray_origins_imu_.clear();
  scan_undistort_valid_.clear();
  ds_undistort_->clear();
  world_pc_->clear();
  ds_world_->clear();
  if(point_map_){
    point_map_->clear();
  }
  if (g_enable_keyframe_pub || g_enable_backend) {
    keyframe_manager_ = std::make_unique<KeyframeManager>(
      g_loop_kf_trans_thresh, g_loop_kf_rot_thresh,
      static_cast<std::size_t>(std::max(1, g_loop_submap_scan_num)),
      g_loop_submap_voxel_size,
      [wrapper = data_wrapper_](const LoopKeyframe & keyframe) {
        wrapper->pub_keyframe(
          keyframe.id, keyframe.state, keyframe.cloud);
      });
  }

  init_imu_count_ = 0;
  init_mean_gyro_ = V3::Zero();
  init_mean_acce_ = V3::Zero();
  frame_num_ = 0;
  flg_init_ = false;
  flg_first_scan_ = true;
  g_flg_map_init = true;
  effect_knn_num_ = 0;
  pcd_index_ = -1;
  state_fn_ = &SuperLIO::stateWaitKFInit;

  LOG(INFO) << GREEN << " ---> [SuperLIO]: reset; waiting for KF init." << RESET;
}


void SuperLIO::process(){
  // Standby: no sensor subscriptions, nothing to do. The next activation edge
  // wipes the state so the new session starts from a clean map and filter.
  if(!data_wrapper_->is_active()){
    was_active_ = false;
    return;
  }
  if(!was_active_){
    was_active_ = true;
    Reset();
  }

  if(!data_wrapper_->sync_measure(measures_)){
    return;
  }
  (this->*state_fn_)();
}


bool SuperLIO::kf_init(){
  int& imu_cout = init_imu_count_;
  V3& mean_gyro = init_mean_gyro_;
  V3& mean_acce = init_mean_acce_;

  for(auto& imu: measures_.imu){
    imu_cout ++;
    mean_gyro += (imu.gyr - mean_gyro) / imu_cout;
    mean_acce += (imu.acc - mean_acce) / imu_cout;
  }

  /// 100 Hz for 1 second.
  if(imu_cout < 50){
    return false;
  }

  // The mean accelerometer vector is taken as gravity and the mean gyro as the
  // gyro bias, so both are only valid if the platform is essentially still for
  // this window. Moving during init bakes the motion into the attitude and the
  // bias, which then leaks into every pose of the session.
  if(mean_gyro.norm() > 0.05){
    LOG(WARNING) << YELLOW << " ---> [SuperLIO]: init while rotating (mean gyro "
                 << mean_gyro.norm() << " rad/s); gravity alignment and gyro bias "
                 << "will be off. Keep the platform still when starting."
                 << RESET;
  }

  V3 gravity = - mean_acce * g_gravity_norm / mean_acce.norm();
  V3 ref_gravity(0, 0, - g_gravity_norm);
  M3 init_rot = Quat::FromTwoVectors(gravity, ref_gravity).toRotationMatrix();
  V3 n = init_rot.col(0);
  double yaw = atan2(n(1), n(0));

  M3 R_yaw_inv = Eigen::AngleAxis<scalar>(-yaw, V3::UnitZ()).toRotationMatrix(); 

  // init_rot represents the IMU orientation after gravity alignment (level orientation).
  // Perform LiDAR leveling correction, then transform the orientation into the robot frame.
  M3 rot = g_lidar_robo_yaw * R_yaw_inv * init_rot;  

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
  state.R = SO3(rot);
  state.p = g_odom_robo.t_;        // By default, the robot frame is used as the reference origin.
  state.timestamp = measures_.imu.back().secs;
  kf_->SetX(state);
  sys_init_pose_ = kf_->GetSE3();
  return true;
}


bool SuperLIO::map_init(){
  frame_num_++;

  std::size_t ptsize = measures_.lidar.pc->size();
  points_world_v3_.resize(ptsize);

  const SE3 transform = sys_init_pose_ * g_lidar_imu;

  tbb::parallel_for(
    tbb::blocked_range<size_t>(0, ptsize),
    [&](const tbb::blocked_range<size_t>& r) {
      for (size_t idx = r.begin(); idx < r.end(); ++idx) {
        auto& point_pcl = measures_.lidar.pc->points[idx];
        V3 point_body(point_pcl.x, point_pcl.y, point_pcl.z);
        points_world_v3_[idx] = transform * point_body;
      }
    }
  );

  ivox_->insert(points_world_v3_);
  kf_->SetLastObsTime(measures_.lidar.end_time);

  // 20 Hz for 1.0 seconds. Integral coverage area > 70%
  if(frame_num_ > 3){
    g_flg_map_init = false;
    return true;
  }
  return false;
}


void SuperLIO::stateProcess(){
  frame_num_++;
  const bool diagnose = data_wrapper_->imuProbeGroup() != nullptr;
  using Clock = std::chrono::steady_clock;
  auto mark = [&] { return diagnose ? Clock::now() : Clock::time_point{}; };
  timespec cpu_start{};
  const bool measure_cpu = diagnose && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_start) == 0;
  const auto start = mark();
  auto run = [&](auto operation, const char* label) {
    auto call = [&] { (this->*operation)(); };
    if (g_time_eva) time_record_.Evaluate(call, label);
    else call();
    return mark();
  };
  const auto deskew = run(&SuperLIO::Propagation_Undistort, "[Undistort]");
  quality_.reset();
  if (data_wrapper_->wantsQuality()) {
    auto& q = quality_.emplace();
    q.wheel_innovation = q.yaw_rate_error = std::numeric_limits<double>::quiet_NaN();
  }
  onMeasure();
  const auto sample = run(&SuperLIO::DownSample, "[DownSample]");
  const auto observe = run(&SuperLIO::Observe, "[Observe]");
  const auto map = run(&SuperLIO::UpdateMap, "[UpdateMap]");
  processLoopKeyframe();
  const auto loop = mark();
  Output();
  const auto output = mark();
  caceData();
  const auto end = mark();
  if (diagnose && end - start >= std::chrono::milliseconds(100)) {
    auto ms = [](auto interval) { return std::chrono::duration<double, std::milli>(interval).count(); };
    timespec cpu_end{};
    const double cpu_ms = measure_cpu && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_end) == 0
        ? (cpu_end.tv_sec - cpu_start.tv_sec) * 1e3 + (cpu_end.tv_nsec - cpu_start.tv_nsec) / 1e6 : -1;
    RCLCPP_WARN(data_wrapper_->get_logger(),
        "[LocLatency] scan_end=%.6f tracking_ms=%.1f caller_cpu_ms=%.1f deskew_ms=%.1f "
        "downsample_ms=%.1f observe_ms=%.1f update_map_ms=%.1f loop_ms=%.1f output_ms=%.1f cache_ms=%.1f",
        measures_.lidar.end_time, ms(end-start), cpu_ms, ms(deskew-start), ms(sample-deskew),
        ms(observe-sample), ms(map-observe), ms(loop-map), ms(output-loop), ms(end-output));
  }
}


void SuperLIO::processLoopKeyframe()
{
  if (!keyframe_manager_) {
    return;
  }
  keyframe_manager_->consider(kf_->GetNavState(), ds_undistort_);
}


void SuperLIO::caceData(){
  if(!g_save_map) return;
  auto state = kf_->GetNavState();
  Eigen::Matrix4f transformation = Eigen::Matrix4f::Identity();
  transformation.block<3, 3>(0, 0) = state.R.R_.cast<float>();
  transformation.block<3, 1>(0, 3) = state.p.cast<float>();

  if(g_if_filter){
    pcl::transformPointCloud(*ds_undistort_, *world_pc_, transformation);
  }else{
    pcl::transformPointCloud(*scan_undistort_full_, *world_pc_, transformation);
  }

  static int scan_wait_num = 0;
  if(!world_pc_->empty()){
    *point_map_ += *world_pc_;
    scan_wait_num++;
  }

  if(g_pcd_save_interval < 0) {
    scan_wait_num = 0;
    return;
  }

  static bool rm_PCD_dir = false;
  if(!rm_PCD_dir){
    rm_PCD_dir = true;
    std::string cmd = "rm -rf " + g_save_map_dir + "/PCD";
    [[maybe_unused]] int res;
    res = system(cmd.c_str());
    cmd = "mkdir -p " + g_save_map_dir + "/PCD";
    res = system(cmd.c_str());
  }

  if (point_map_->size() > 0 && scan_wait_num >= g_pcd_save_interval) {
    pcd_index_++;
    std::string map_name(std::string(g_save_map_dir + "/PCD/scans_") + std::to_string(pcd_index_) +
                               std::string(".pcd"));
    LOG(INFO) << GREEN << " ---> current scan saved to /PCD/scans_" << pcd_index_ << "  size:  " << point_map_->size() << RESET;
    pcl::io::savePCDFileBinary(map_name, *point_map_);
    point_map_->clear();
    scan_wait_num = 0;
  }
}


void SuperLIO::ProcessCaceMap(){
  namespace fs = std::filesystem;

  std::string pcd_folder = g_save_map_dir + "/PCD";
  std::string output_map_name = g_save_map_dir + "/" + g_map_name;

  LOG(INFO) << YELLOW << " ---> Merging PCD fragments in: " << pcd_folder << RESET;

  PointCloudType::Ptr merged_map(new PointCloudType());

  int count = 0;
  for (const auto& entry : fs::directory_iterator(pcd_folder)) {
    if (entry.path().extension() == ".pcd" &&
      entry.path().filename().string().find("scans_") != std::string::npos) {
      PointCloudType::Ptr tmp_cloud(new PointCloudType());
      if (pcl::io::loadPCDFile<PointType>(entry.path().string(), *tmp_cloud) == 0) {
        *merged_map += *tmp_cloud;
        count++;
        // LOG(INFO) << GREEN << " ---> Merged: " << entry.path().filename().string() 
        //           << "   size: " << tmp_cloud->size() << RESET;
      } else {
        LOG(WARNING) << RED << " ---> Failed to load: " << entry.path().string() << RESET;
      }
    }
  }

  LOG(INFO) << YELLOW << " ---> Total merged fragments: " << count << RESET;

  PointCloudType filtered_map;

  if(g_if_filter){
    LOG(INFO) << YELLOW << " ---> Downsampling merged map before final save..." << RESET;
    pcl::VoxelGrid<PointType> voxel_filter;
    voxel_filter.setLeafSize(g_map_ds_size, g_map_ds_size, g_map_ds_size);
    
    voxel_filter.setInputCloud(merged_map);
    voxel_filter.filter(filtered_map);
  }else{
    LOG(INFO) << YELLOW << " ---> Not Downsampling merged map before final save..." << RESET;
    filtered_map = *merged_map;
  }
  
  if (filtered_map.size() > 0) {
    filtered_map.width = filtered_map.size();
    filtered_map.height = 1;
    filtered_map.is_dense = false;
  }

  pcl::io::savePCDFileBinary(output_map_name, filtered_map);

  LOG(INFO) << GREEN << " ---> Final map saved to: " << output_map_name << RESET;
  LOG(INFO) << GREEN << " ---> Final map size: " << filtered_map.size() << RESET;
}


void SuperLIO::saveMap(){
  if(!g_save_map) return;
  if (keyframe_manager_) {
    keyframe_manager_->stop();
  }
  if (g_enable_backend && saveCorrectedKeyframeMap()) {
    return;
  }
  if(g_pcd_save_interval > 0){
    LOG(INFO) << YELLOW << " ---> Saving last cace ... " << RESET;
    if (point_map_->size() > 0) {
      pcd_index_++;
      std::string map_name(std::string(g_save_map_dir + "/PCD/scans_") + std::to_string(pcd_index_) +
                                 std::string(".pcd"));
      LOG(INFO) << GREEN << " ---> current scan saved to /PCD/scans_" << pcd_index_ << "  size:  " << point_map_->size() << RESET;
      pcl::io::savePCDFileBinary(map_name, *point_map_);
      point_map_->clear();
    }
    LOG(INFO) << GREEN << " ---> Save last cace success. " << RESET;
    LOG(INFO) << YELLOW << " ---> Process cace map ... " << RESET;
    ProcessCaceMap();
    LOG(INFO) << GREEN << " ---> Process cace map success. " << RESET;
    return;
  }

  LOG(INFO) << YELLOW << " ---> Saving map..... " << RESET;
  if(!point_map_->empty()){
    std::string map_name = g_save_map_dir + "/" + g_map_name;
    LOG(INFO) << YELLOW << " ---> Save map to: " << map_name << RESET;
    pcl::VoxelGrid<PointType> voxel_fliter;
    PointCloudType latst_map;
    voxel_fliter.setInputCloud(point_map_);
    voxel_fliter.setLeafSize(g_map_ds_size, g_map_ds_size, g_map_ds_size);
    voxel_fliter.filter(latst_map);
    if(latst_map.size() > 0){
      latst_map.width = latst_map.size();
      latst_map.height = 1;
      latst_map.is_dense = false;
    }
    pcl::io::savePCDFileBinary(map_name, latst_map);
    LOG(INFO) << GREEN << " ---> Save map success. File: " << map_name << RESET;
    LOG(INFO) << GREEN << " ---> Map size: " << latst_map.size() << RESET;
  }
}


bool SuperLIO::saveCorrectedKeyframeMap()
{
  if (!keyframe_manager_) {
    return false;
  }
  const auto keyframes = keyframe_manager_->keyframes();
  if (keyframes.empty()) {
    return false;
  }

  std::vector<std::uint32_t> ids;
  std::vector<geometry_msgs::msg::Pose> poses;
  if (!data_wrapper_->request_corrected_poses(
      ids, poses, g_backend_service_timeout))
  {
    LOG(WARNING) << YELLOW
                 << " ---> Loop backend unavailable; saving odometry map."
                 << RESET;
    return false;
  }

  std::unordered_map<std::uint32_t, Eigen::Matrix4f> transforms;
  transforms.reserve(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto & pose = poses[i];
    Eigen::Quaternionf q(
      static_cast<float>(pose.orientation.w),
      static_cast<float>(pose.orientation.x),
      static_cast<float>(pose.orientation.y),
      static_cast<float>(pose.orientation.z));
    if (!std::isfinite(q.norm()) || q.norm() < 1e-6f) {
      return false;
    }
    q.normalize();
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    transform.block<3, 3>(0, 0) = q.toRotationMatrix();
    transform(0, 3) = static_cast<float>(pose.position.x);
    transform(1, 3) = static_cast<float>(pose.position.y);
    transform(2, 3) = static_cast<float>(pose.position.z);
    transforms.emplace(ids[i], transform);
  }

  if (transforms.size() != keyframes.size()) {
    LOG(WARNING) << YELLOW
                 << " ---> Backend pose count does not match local keyframes; "
                    "saving odometry map."
                 << RESET;
    return false;
  }

  PointCloudType::Ptr corrected_map(new PointCloudType());
  for (const auto & keyframe : keyframes) {
    const auto transform = transforms.find(keyframe.id);
    if (transform == transforms.end()) {
      return false;
    }
    PointCloudType world_cloud;
    pcl::transformPointCloud(
      *keyframe.cloud, world_cloud, transform->second);
    *corrected_map += world_cloud;
  }

  PointCloudType output;
  if (g_if_filter) {
    pcl::VoxelGrid<PointType> voxel_filter;
    voxel_filter.setLeafSize(
      g_map_ds_size, g_map_ds_size, g_map_ds_size);
    voxel_filter.setInputCloud(corrected_map);
    voxel_filter.filter(output);
  } else {
    output = *corrected_map;
  }
  if (output.empty()) {
    return false;
  }
  output.width = output.size();
  output.height = 1;
  output.is_dense = false;

  std::error_code directory_error;
  std::filesystem::create_directories(g_save_map_dir, directory_error);
  if (directory_error) {
    LOG(ERROR) << RED << " ---> Failed to create map directory: "
               << directory_error.message() << RESET;
    return false;
  }
  const std::string map_name = g_save_map_dir + "/" + g_map_name;
  if (pcl::io::savePCDFileBinary(map_name, output) != 0) {
    LOG(ERROR) << RED << " ---> Failed to save corrected map: "
               << map_name << RESET;
    return false;
  }
  LOG(INFO) << GREEN << " ---> Corrected map saved to: "
            << map_name << " (" << output.size() << " points)" << RESET;
  return true;
}


namespace {

int64_t CurrentThreadCpuNs() {
  timespec cpu{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu) != 0) return -1;
  return int64_t{cpu.tv_sec} * 1000000000 + cpu.tv_nsec;
}

struct CallerTiming {
  int64_t runqueue_ns = -1;
  long voluntary = -1;
  long involuntary = -1;

  static CallerTiming read() {
    CallerTiming timing;
    // Linux can leave schedstat's run-queue counter at zero when disabled.
    std::ifstream schedstat("/proc/thread-self/schedstat");
    int64_t runtime_ns = 0;
    int64_t runqueue_ns = 0;
    if (schedstat >> runtime_ns >> runqueue_ns) timing.runqueue_ns = runqueue_ns;
    rusage usage{};
    if (getrusage(RUSAGE_THREAD, &usage) == 0) {
      timing.voluntary = usage.ru_nvcsw;
      timing.involuntary = usage.ru_nivcsw;
    }
    return timing;
  }
};

class StageTiming {
 public:
  explicit StageTiming(bool enabled) : enabled_(enabled) {
    if (!enabled_) return;
    caller_start_ = CallerTiming::read();
    cpu_start_ns_ = CurrentThreadCpuNs();
    start_ = Clock::now();
  }

  void markPrepared() {
    if (enabled_) prepare_ms_ = ms(Clock::now() - start_);
  }

  template <typename Body>
  void parallelFor(std::size_t count, const Body& body) {
    const tbb::blocked_range<std::size_t> range(0, count);
    if (!enabled_) {
      tbb::parallel_for(range, body);
      return;
    }

    tbb::enumerable_thread_specific<int64_t> task_cpu_ns;
    const auto parallel_start = Clock::now();
    tbb::parallel_for(range, [&](const auto& chunk) {
      auto& thread_cpu_ns = task_cpu_ns.local();
      const auto start_ns = CurrentThreadCpuNs();
      body(chunk);
      const auto end_ns = CurrentThreadCpuNs();
      if (start_ns >= 0 && end_ns >= start_ns) thread_cpu_ns += end_ns - start_ns;
    });
    const double parallel_ms = ms(Clock::now() - parallel_start);
    parallel_ms_ += parallel_ms;
    max_parallel_ms_ = std::max(max_parallel_ms_, parallel_ms);
    ++parallel_calls_;
    peak_task_threads_ = std::max(peak_task_threads_, task_cpu_ns.size());
    for (const auto cpu : task_cpu_ns) task_cpu_ns_ += cpu;
  }

  void report(const rclcpp::Logger& logger, const char* stage, double scan_end,
              std::size_t points, std::size_t imu_samples) const {
    if (!enabled_) return;
    const double wall_ms = ms(Clock::now() - start_);
    if (wall_ms < 50.0) return;
    const auto cpu_end_ns = CurrentThreadCpuNs();
    const auto caller_end = CallerTiming::read();
    const auto delta = [](auto begin, auto end) { return begin >= 0 && end >= begin ? end - begin : -1; };
    const auto runqueue_ns = delta(caller_start_.runqueue_ns, caller_end.runqueue_ns);
    const auto cpu_ns = delta(cpu_start_ns_, cpu_end_ns);
    RCLCPP_WARN(logger,
        "[LocStageTiming] scan_end=%.6f stage=%s points=%zu imu_samples=%zu wall_ms=%.1f "
        "prepare_ms=%.1f tbb_ms=%.1f tbb_max_ms=%.1f tbb_calls=%zu tbb_task_cpu_ms=%.1f "
        "tbb_peak_task_threads=%zu caller_cpu_ms=%.1f caller_runqueue_ms=%.1f "
        "caller_voluntary_cs=%ld caller_involuntary_cs=%ld",
        scan_end, stage, points, imu_samples, wall_ms, prepare_ms_, parallel_ms_,
        max_parallel_ms_, parallel_calls_, task_cpu_ns_ / 1e6, peak_task_threads_,
        cpu_ns < 0 ? -1.0 : cpu_ns / 1e6, runqueue_ns < 0 ? -1.0 : runqueue_ns / 1e6,
        delta(caller_start_.voluntary, caller_end.voluntary),
        delta(caller_start_.involuntary, caller_end.involuntary));
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  }

  bool enabled_;
  Clock::time_point start_{};
  CallerTiming caller_start_;
  int64_t cpu_start_ns_ = -1;
  double prepare_ms_ = 0.0;
  double parallel_ms_ = 0.0;
  double max_parallel_ms_ = 0.0;
  int64_t task_cpu_ns_ = 0;
  std::size_t parallel_calls_ = 0;
  std::size_t peak_task_threads_ = 0;
};

}  // namespace


void SuperLIO::Propagation_Undistort(){
  StageTiming timing(data_wrapper_->imuProbeGroup() != nullptr);
  propagate_states_.clear();
  propagate_states_.emplace_back(kf_->GetDynamicState());
  kf_->SetObsTime(measures_.lidar.end_time);
  for (auto &imu : measures_.imu) {
    if (kf_->Predict(imu)) {
      const auto dyn = kf_->GetDynamicState();
      if (propagate_states_.empty() || dyn.time > propagate_states_.back().time + 1e-7) {
        propagate_states_.emplace_back(dyn);
      } else {
        propagate_states_.back() = dyn;
      }
    }
  }

  const M3 TLI_R = g_lidar_imu.R_;
  const V3 TLI_t = g_lidar_imu.t_;
  const SE3 T_end = kf_->GetSE3();
  const M3  R_inv = T_end.R_.transpose();
  const V3  T_end_t = T_end.t_;
  const double start_time = measures_.lidar.start_time;
  auto& raw_pc = measures_.lidar.pc;

  std::size_t ptsize = raw_pc->points.size();
  scan_undistort_full_->resize(ptsize);
  scan_ray_origins_imu_.resize(ptsize, TLI_t);
  scan_undistort_valid_.resize(ptsize);  // Each point writes its validity below.
  propagation_rotations_.clear();
  for (const auto& state : propagate_states_) propagation_rotations_.emplace_back(state.R);

  const bool has_bracket = propagate_states_.size() >= 2 &&
                           propagate_states_.back().time > propagate_states_.front().time + 1e-7;
  const double min_cov_time = propagate_states_.empty() ? 0.0 : (propagate_states_.front().time - 0.005);
  const double max_cov_time = propagate_states_.empty() ? -1.0 : (propagate_states_.back().time + 0.005);

  timing.markPrepared();
  timing.parallelFor(ptsize,
  [&](const tbb::blocked_range<size_t>& r) {
    V3 p_h, v_h, acc_t;
    for (size_t idx = r.begin(); idx < r.end(); ++idx) {  
      auto& pt_full = scan_undistort_full_->points[idx];
      const auto& pt = raw_pc->points[idx];
      pt_full.intensity = pt.intensity;
      double query_time = start_time + pt.offset_time;
      if (!has_bracket || !std::isfinite(query_time) ||
          query_time < min_cov_time || query_time > max_cov_time) {
        V3 raw(pt.x, pt.y, pt.z);
        V3 eigen_point = TLI_R * raw + TLI_t;
        pt_full.x = eigen_point[0];
        pt_full.y = eigen_point[1];
        pt_full.z = eigen_point[2];
        scan_ray_origins_imu_[idx] = TLI_t;
        scan_undistort_valid_[idx] = 0;
        continue;
      }
      if (query_time <= propagate_states_.front().time) {
        const auto& st0 = propagate_states_.front();
        const V3 t_ei = st0.p - T_end_t;
        const V3 raw(pt.x, pt.y, pt.z);
        const V3 eigen_point = R_inv * (st0.R * (TLI_R * raw + TLI_t) + t_ei);
        pt_full.x = eigen_point[0];
        pt_full.y = eigen_point[1];
        pt_full.z = eigen_point[2];
        scan_ray_origins_imu_[idx] = R_inv * (st0.R * TLI_t + t_ei);
        scan_undistort_valid_[idx] = 1;
        continue;
      }
      if (query_time >= propagate_states_.back().time) {
        const auto& st1 = propagate_states_.back();
        const V3 t_ei = st1.p - T_end_t;
        const V3 raw(pt.x, pt.y, pt.z);
        const V3 eigen_point = R_inv * (st1.R * (TLI_R * raw + TLI_t) + t_ei);
        pt_full.x = eigen_point[0];
        pt_full.y = eigen_point[1];
        pt_full.z = eigen_point[2];
        scan_ray_origins_imu_[idx] = R_inv * (st1.R * TLI_t + t_ei);
        scan_undistort_valid_[idx] = 1;
        continue;
      }
      auto upper = std::upper_bound(
          propagate_states_.begin(), propagate_states_.end(), query_time,
          [](double qt, const DynamicState& st) { return qt < st.time; });
      if (upper == propagate_states_.begin()) upper = std::next(propagate_states_.begin());
      if (upper == propagate_states_.end()) upper = std::prev(propagate_states_.end());
      auto match_iter = std::prev(upper);
      auto match_iter_n = upper;
      double dt = match_iter_n->time - match_iter->time;
      double tau = std::clamp(query_time - match_iter->time, 0.0, std::max(0.0, dt));
      double s = (dt > 1e-7) ? std::clamp(tau / dt, 0.0, 1.0) : 0.0;
      const auto head = match_iter - propagate_states_.begin();
      p_h = match_iter->p;
      v_h = match_iter->v;
      acc_t = match_iter_n->a;
      M3 R_i = propagation_rotations_[head].slerp(s, propagation_rotations_[head + 1]).toRotationMatrix();
      V3 p_i = p_h + v_h * tau + 0.5 * acc_t * tau * tau;
      V3 t_ei = p_i - T_end_t;
      V3 raw(pt.x, pt.y, pt.z);
      V3 lidar_in_world_rot = R_i * (TLI_R * raw + TLI_t);
      V3 eigen_point = R_inv * (lidar_in_world_rot + t_ei);
      pt_full.x = eigen_point[0];
      pt_full.y = eigen_point[1];
      pt_full.z = eigen_point[2];
      scan_ray_origins_imu_[idx] = R_inv * (R_i * TLI_t + t_ei);
      scan_undistort_valid_[idx] = 1;
    }
  });
  timing.report(data_wrapper_->get_logger(), "deskew", measures_.lidar.end_time,
                ptsize, measures_.imu.size());
}


void SuperLIO::DownSample(){
  voxel_grid_fliter_.setInputCloud(scan_undistort_full_);
  voxel_grid_fliter_.filter(ds_undistort_);
}


struct ThreadACC{
  M6d HTVH = M6d::Zero();
  V6d HTVr = V6d::Zero();
  ThreadACC(): HTVH(M6d::Zero()), HTVr(V6d::Zero()) {}
};


void SuperLIO::Observe(){
  StageTiming timing(data_wrapper_->imuProbeGroup() != nullptr);
  size_t ptsize = ds_undistort_->size();
  
  static std::vector<float> _lengths;
  points_body_v3_.resize(ptsize);
  _lengths.resize(ptsize);
  if (ptsize > effect_mask_.size()) {
    effect_mask_.resize(ptsize, 0);
    effect_knn_mask_.resize(ptsize, 0);
    effect_base_mask_.resize(ptsize, 0);
    effect_errors_.resize(ptsize, 0.0f);
    abcd_vec_.resize(ptsize);
    effect_knn_idxs_.resize(ptsize);
  }

  effect_knn_num_ = ptsize;
  std::iota(effect_knn_idxs_.begin(), effect_knn_idxs_.begin() + ptsize, 0);

  for(size_t i = 0; i < ptsize; ++i){
    const auto& point_body_pcl = ds_undistort_->points[i];
    points_body_v3_[i] = V3(point_body_pcl.x, point_body_pcl.y, point_body_pcl.z);
    _lengths[i] = points_body_v3_[i].norm();
    effect_mask_[i] = 0;
    effect_knn_mask_[i] = 0;
    effect_base_mask_[i] = 0;
    effect_errors_[i] = 0.0f;
  }

  ivox_->reset_max_group();
  M6d lidar_information = M6d::Zero();
  const auto prior = kf_->GetNavState();
  timing.markPrepared();

  kf_->UpdateObserve([&, this](const ESKF::KFState &kf_state, M6 &HTVH, V6 &HTVr) {
    const SE3 pose = kf_state.pose;
    const bool need_converge = kf_state.need_converge;
    const M3d R_transpose = (pose.R_.transpose()).cast<double>();

    tbb::enumerable_thread_specific<ThreadACC> tls_acc;

    timing.parallelFor(effect_knn_num_,
      [&](const tbb::blocked_range<size_t>& r) {
        KNNHeapType top_K;
        auto& local_acc = tls_acc.local();
        for (size_t r_s = r.begin(); r_s < r.end(); ++r_s) {
          int idx = effect_knn_idxs_[r_s];
          V3& point_body = points_body_v3_[idx];
          V3 point_world = pose * point_body;

          if(!need_converge){
            top_K.reset();
            ivox_->getTopK(point_world, top_K);
            if(top_K.count < 4){
              effect_mask_[idx] = 0;
              effect_knn_mask_[idx] = 0;
              effect_base_mask_[idx] = 0;
              continue;
            }
            effect_knn_mask_[idx] = 1;
            const int base_cnt = top_K.baseCount();
            effect_base_mask_[idx] = (base_cnt >= 2 && base_cnt * 2 >= static_cast<int>(top_K.count)) ? 1 : 0;
            effect_mask_[idx] = calc_plane_coeff(top_K.count, top_K.points_, abcd_vec_[idx]) ? 1 : 0;
          }

          if(!effect_mask_[idx]) continue;

          auto& abcd = abcd_vec_[idx];
          scalar error;
          effect_mask_[idx] = compute_error(abcd, point_world, _lengths[idx], error) ? 1 : 0;
          if(!effect_mask_[idx]) continue;
          effect_errors_[idx] = static_cast<float>(error);
          
          {
            V3d normvec(abcd[0], abcd[1], abcd[2]);
            V3d nb = R_transpose * normvec;
            V3d point_body_d = point_body.cast<double>();
            V6d J;
            J.head<3>() = point_body_d.cross(nb);
            J.tail<3>() = normvec;
      
            local_acc.HTVH += J * 1000 * J.transpose();
            local_acc.HTVr -= J * 1000 * error;
          }
        }
    });

    M6d sum_HTVH = M6d::Zero();
    V6d sum_HTVr = V6d::Zero();
    for(const auto& local_acc : tls_acc){
      sum_HTVH += local_acc.HTVH;
      sum_HTVr += local_acc.HTVr;
    }
    HTVH = sum_HTVH.cast<scalar>();
    HTVr = sum_HTVr.cast<scalar>();

    if (quality_) {
      ++quality_->iteration_count;
      lidar_information = sum_HTVH / 1000.0;  // Remove the filter's point weight.
    }
    if(need_converge) return;

    int _effect_knn_num = 0;
    for(size_t i = 0; i < effect_knn_num_; ++i){
      int idx = effect_knn_idxs_[i];
      if(!effect_knn_mask_[idx]) continue;
      effect_knn_idxs_[_effect_knn_num] = idx;
      _effect_knn_num++;
    }

    // LOG(INFO) << "effect_knn_num_: " << effect_knn_num_ << ", _effect_knn_num: " << _effect_knn_num;
    effect_knn_num_ = _effect_knn_num;

  });

  if (quality_) {
    auto& q = *quality_;
    q.raw_points = measures_.lidar.raw_points;
    q.filtered_points = measures_.lidar.pc->size();
    q.downsampled_points = ptsize;
    fillMatchingQuality(q, lidar_information, effect_mask_, effect_errors_);
    q.wheel_accepted = kf_->lastWheelAccepted();
    const auto posterior = kf_->GetNavState();
    const auto rotation = (prior.R.inverse() * posterior.R).log_vee();
    const auto cov = kf_->GetCov();
    for (int i = 0; i < 3; ++i) {
      q.correction_xyz[i] = posterior.p[i] - prior.p[i];
      q.correction_rotation_vector[i] = rotation[i];
    }
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) q.pose_covariance[6*i+j] = cov(i,j);
    data_wrapper_->publishQuality(q, measures_.lidar.end_time);
  }

  timing.report(data_wrapper_->get_logger(), "observe", measures_.lidar.end_time,
                ptsize, measures_.imu.size());

  frame_num_++;
}


void SuperLIO::UpdateMap() {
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


void SuperLIO::Output(){
  auto state = kf_->GetNavState();
  data_wrapper_->pub_odom(state);

  // Ahead of the g_visual_map block on purpose: that block decimates by
  // g_pub_step and returns early, and downstream modeling needs every scan.
  if(g_pub_body_cloud){
    data_wrapper_->pub_cloud_body_odom(scan_undistort_full_, state);
  }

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

void SuperLIO::printTimeRecord(){
  if(!g_time_eva) return;
  time_record_.PrintAll();
}

} // namespace END.
