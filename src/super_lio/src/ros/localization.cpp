#include "ros/ROSWrapper.h"
#include "lio/reloc/recovery.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace LI2Sup {
using namespace BASIC;

void ROSWrapper::setupLocalization() {
  const auto map_dir = declare_parameter<std::string>("system.map_path", "");
  const auto pcd = declare_parameter<std::string>("fixed_map.global_pcd", "");
  const auto map_file = map_dir.empty() ? std::filesystem::path(pcd)
                                      : std::filesystem::path(map_dir) / "global.pcd";
  if (map_file.empty() || !std::filesystem::is_regular_file(map_file))
    throw std::runtime_error("Fixed map missing: provide --map_path <directory containing global.pcd> or fixed_map.global_pcd");
  const auto absolute = std::filesystem::absolute(map_file);
  g_save_map_dir = absolute.parent_path().string();
  g_map_name = absolute.filename().string();
  map_frame_ = declare_parameter<std::string>("common.map_frame_id", "map");
  loc_lidar_frame_ = declare_parameter<std::string>("system.lidar_frame_id", "livox_frame");
  base_frame_ = declare_parameter<std::string>("system.base_frame_id", "livox_frame");
  level_frame_ = declare_parameter<std::string>("system.level_frame_id", "level_frame");
  if (map_frame_.empty() || loc_lidar_frame_.empty() || base_frame_.empty() ||
      level_frame_.empty() || map_frame_ == base_frame_ || map_frame_ == loc_lidar_frame_ ||
      level_frame_ == loc_lidar_frame_ || level_frame_ == base_frame_ || level_frame_ == map_frame_)
    throw std::runtime_error("Localization TF frame names must form a valid tree");
  const double x = declare_parameter<double>("system.base_to_lidar_x", 0.0);
  const double y = declare_parameter<double>("system.base_to_lidar_y", 0.0);
  const double z = declare_parameter<double>("system.base_to_lidar_z", 0.0);
  const double roll = declare_parameter<double>("system.base_to_lidar_roll", 0.0);
  const double pitch = declare_parameter<double>("system.base_to_lidar_pitch", 0.0);
  const double yaw = declare_parameter<double>("system.base_to_lidar_yaw", 0.0);
  const M3 rotation = (Eigen::AngleAxis<scalar>(yaw, V3::UnitZ()) *
                       Eigen::AngleAxis<scalar>(pitch, V3::UnitY()) *
                       Eigen::AngleAxis<scalar>(roll, V3::UnitX())).toRotationMatrix();
  const SE3 base_lidar(rotation, V3(x, y, z));
  if (!base_lidar.matrix().allFinite()) throw std::runtime_error("Invalid base-to-lidar extrinsic");
  if (base_frame_ == loc_lidar_frame_ &&
      (V3(x, y, z).norm() > 1e-6 || (rotation - M3::Identity()).norm() > 1e-6))
    throw std::runtime_error("Identical base/lidar frames require identity extrinsic");
  lidar_base_ = base_lidar.inverse();
  initial_pose_frame_ = declare_parameter<std::string>("reloc.initial_pose_frame", "base_link");
  if (initial_pose_frame_.empty() || initial_pose_frame_ == map_frame_)
    throw std::runtime_error("reloc.initial_pose_frame must name the robot or LiDAR frame");
  publish_tf_ = declare_parameter<bool>("runtime.publish_tf", true);
  publish_odom_ = declare_parameter<bool>("runtime.publish_odom", true);
  publish_path_ = declare_parameter<bool>("runtime.publish_path", true);
  imu_timeout_ = declare_parameter<double>("runtime.imu_timeout_sec", 1.0);
  lidar_timeout_ = declare_parameter<double>("runtime.lidar_timeout_sec", 2.0);
  still_dropout_max_ = declare_parameter<double>("runtime.still_dropout_max_sec", still_dropout_max_);
  auto& r = reloc_options_;
  r.cold_start.enable = declare_parameter<bool>("reloc.cold_start.enable", r.cold_start.enable);
  r.cold_start.max_attempts = declare_parameter<int>("reloc.cold_start.max_attempts", r.cold_start.max_attempts);
  auto& w = r.wheel_odom;
  w.enable = declare_parameter("wheel_odom.enable", w.enable);
  w.topic = declare_parameter("wheel_odom.topic", w.topic);
  w.frame_id = declare_parameter("wheel_odom.frame_id", w.frame_id);
  w.timeout_sec = declare_parameter("wheel_odom.timeout_sec", w.timeout_sec);
  w.still_linear_thresh = declare_parameter("wheel_odom.still_linear_thresh", w.still_linear_thresh);
  w.still_angular_thresh = declare_parameter("wheel_odom.still_angular_thresh", w.still_angular_thresh);
  w.still_hold_sec = declare_parameter("wheel_odom.still_hold_sec", w.still_hold_sec);
  w.still_max_speed = declare_parameter("wheel_odom.still_max_speed", w.still_max_speed);
  w.sigma_vx = declare_parameter("wheel_odom.sigma_vx", w.sigma_vx);
  w.sigma_vy = declare_parameter("wheel_odom.sigma_vy", w.sigma_vy);
  w.sigma_vz = declare_parameter("wheel_odom.sigma_vz", w.sigma_vz);
  w.pure_rot_sigma_v = declare_parameter("wheel_odom.pure_rot_sigma_v", w.pure_rot_sigma_v);
  w.max_yaw_error = declare_parameter("wheel_odom.max_yaw_error", w.max_yaw_error);
  w.max_innovation = declare_parameter("wheel_odom.max_innovation", w.max_innovation);
  w.use_tf = declare_parameter("wheel_odom.use_tf", w.use_tf);
  w.lidar_to_base_xyz_rpy = declare_parameter("wheel_odom.lidar_to_base_xyz_rpy", w.lidar_to_base_xyz_rpy);
  w.base_to_wheel_xyz = declare_parameter("wheel_odom.base_to_wheel_xyz", w.base_to_wheel_xyz);
  const auto valid_sigma = [](scalar v) {
    return v > 0 && std::isnormal(v * v) && std::isnormal(1 / (v * v));
  };
  const auto& xyz_rpy = w.lidar_to_base_xyz_rpy;
  if ((w.enable && w.topic.empty()) ||
      (!w.frame_id.empty() && (w.frame_id.front() == '/' || w.frame_id.find_first_of(" \t\r\n") != std::string::npos)) ||
      !std::isfinite(w.timeout_sec) || w.timeout_sec <= 0 ||
      !std::isfinite(w.still_linear_thresh) || w.still_linear_thresh < 0 ||
      !std::isfinite(w.still_angular_thresh) || w.still_angular_thresh < 0 ||
      !std::isfinite(w.still_hold_sec) || w.still_hold_sec <= 0 ||
      !std::isfinite(w.still_max_speed) || w.still_max_speed <= 0 ||
      !std::isfinite(w.max_yaw_error) || w.max_yaw_error <= 0 ||
      !valid_sigma(w.sigma_vx) || !valid_sigma(w.sigma_vy) || !valid_sigma(w.sigma_vz) ||
      !valid_sigma(w.pure_rot_sigma_v) || !std::isfinite(static_cast<scalar>(w.max_innovation)) ||
      w.max_innovation < 0 || xyz_rpy.size() != 6 ||
      !std::all_of(xyz_rpy.begin(), xyz_rpy.end(), [](scalar v) { return std::isfinite(v); }) ||
      w.base_to_wheel_xyz.size() != 3 ||
      !std::all_of(w.base_to_wheel_xyz.begin(), w.base_to_wheel_xyz.end(),
                   [](scalar v) { return std::isfinite(v); }))
    throw std::runtime_error("Invalid wheel_odom parameters");
  r.still.cmd_vel_topic = declare_parameter<std::string>("still.cmd_vel_topic", r.still.cmd_vel_topic);
  r.still.cmd_vel_stamped = declare_parameter<bool>("still.cmd_vel_stamped", r.still.cmd_vel_stamped);
  r.still.cmd_hold_sec = declare_parameter<double>("still.cmd_hold_sec", r.still.cmd_hold_sec);
  r.still.max_gyro_mean = declare_parameter<double>("still.max_gyro_mean", r.still.max_gyro_mean);
  r.still.max_gyro_std = declare_parameter<double>("still.max_gyro_std", r.still.max_gyro_std);
  r.still.max_acc_std = declare_parameter<double>("still.max_acc_std", r.still.max_acc_std);
  r.still_gate = declare_parameter<bool>("reloc.still_gate", r.still_gate);
  r.verify.frames = declare_parameter<int>("reloc.verify.frames", r.verify.frames);
  r.verify.min_match_ratio = declare_parameter<double>("reloc.verify.min_match_ratio", r.verify.min_match_ratio);
  r.verify.max_still_drift = declare_parameter<double>("reloc.verify.max_still_drift", r.verify.max_still_drift);
  r.verify.max_speed = declare_parameter<double>("reloc.verify.max_speed", r.verify.max_speed);
  r.zupt.enable = declare_parameter<bool>("zupt.enable", r.zupt.enable);
  r.zupt.velocity_sigma = declare_parameter<double>("zupt.velocity_sigma", r.zupt.velocity_sigma);
  r.hold.enable = declare_parameter<bool>("hold.enable", r.hold.enable);
  r.hold.sigma_pos = declare_parameter<double>("hold.sigma_pos", r.hold.sigma_pos);
  r.hold.sigma_rot_deg = declare_parameter<double>("hold.sigma_rot_deg", r.hold.sigma_rot_deg);
  r.hold.max_offset = declare_parameter<double>("hold.max_offset", r.hold.max_offset);
  r.hold.max_rot_deg = declare_parameter<double>("hold.max_rot_deg", r.hold.max_rot_deg);
  r.vehicle.enable = declare_parameter<bool>("vehicle.enable", r.vehicle.enable);
  r.vehicle.cloud_topic = declare_parameter<std::string>("vehicle.cloud_topic", r.vehicle.cloud_topic);
  r.vehicle.box_topic = declare_parameter<std::string>("vehicle.box_topic", r.vehicle.box_topic);
  r.vehicle.timeout_sec = declare_parameter<double>("vehicle.timeout_sec", r.vehicle.timeout_sec);
  r.vehicle.min_points = declare_parameter<int>("vehicle.min_points", r.vehicle.min_points);
  auto& u = r.vehicle.update;
  u.enable = declare_parameter<bool>("vehicle.update.enable", u.enable);
  u.start_topic = declare_parameter<std::string>("vehicle.update.start_topic", u.start_topic);
  u.stop_topic = declare_parameter<std::string>("vehicle.update.stop_topic", u.stop_topic);
  u.clear_topic = declare_parameter<std::string>("vehicle.update.clear_topic", u.clear_topic);
  u.margin = declare_parameter<double>("vehicle.update.margin", u.margin);
  u.min_range = declare_parameter<double>("vehicle.update.min_range", u.min_range);
  auto& recovery = r.recovery;
  recovery.base_radius = declare_parameter("reloc.recovery.base_radius", recovery.base_radius);
  recovery.travel_error = declare_parameter("reloc.recovery.travel_error", recovery.travel_error);
  recovery.max_age = declare_parameter("reloc.recovery.max_age", recovery.max_age);
  recovery.max_velocity_error = declare_parameter("reloc.recovery.max_velocity_error", recovery.max_velocity_error);
  recovery.conflict_frames = declare_parameter("reloc.recovery.conflict_frames", recovery.conflict_frames);
  recovery.trust_frames = declare_parameter("reloc.recovery.trust_frames", recovery.trust_frames);
  recovery.max_still_drift = declare_parameter("reloc.recovery.max_still_drift", recovery.max_still_drift);
  const auto positive = [](double v) { return std::isfinite(v) && v > 0; };
  if (!positive(recovery.base_radius) || !positive(recovery.max_age) ||
      !positive(recovery.max_velocity_error) || !positive(recovery.max_still_drift) ||
      !std::isfinite(recovery.travel_error) || recovery.travel_error < 0 ||
      recovery.conflict_frames < 1 || recovery.trust_frames < 1)
    throw std::runtime_error("Invalid reloc.recovery parameters");
  r.last_pose.enable = declare_parameter<bool>("reloc.last_pose.enable", r.last_pose.enable);
  r.last_pose.max_delta_trans = declare_parameter<double>("reloc.last_pose.max_delta_trans", r.last_pose.max_delta_trans);
  r.last_pose.max_delta_rot_deg = declare_parameter<double>("reloc.last_pose.max_delta_rot_deg", r.last_pose.max_delta_rot_deg);
  r.origin_prior.workers = declare_parameter<int>("reloc.origin_prior.workers", r.origin_prior.workers);
  r.origin_prior.adaptive_verify = declare_parameter<bool>("reloc.origin_prior.adaptive_verify",
                                                           r.origin_prior.adaptive_verify);
  r.origin_prior.enable = declare_parameter<bool>("reloc.origin_prior.enable", r.origin_prior.enable);
  r.origin_prior.x = declare_parameter<double>("reloc.origin_prior.x", r.origin_prior.x);
  r.origin_prior.y = declare_parameter<double>("reloc.origin_prior.y", r.origin_prior.y);
  r.origin_prior.z = declare_parameter<double>("reloc.origin_prior.z", r.origin_prior.z);
  r.origin_prior.yaw_step_deg = declare_parameter<double>("reloc.origin_prior.yaw_step_deg", r.origin_prior.yaw_step_deg);
  r.origin_prior.max_delta_trans = declare_parameter<double>("reloc.origin_prior.max_delta_trans", r.origin_prior.max_delta_trans);
  r.kiss.voxel_sizes = declare_parameter<std::vector<double>>("reloc.kiss.voxel_sizes", r.kiss.voxel_sizes);
  r.kiss.use_quatro = declare_parameter<bool>("reloc.kiss.use_quatro", r.kiss.use_quatro);
  r.kiss.target_pre_voxel = declare_parameter<double>("reloc.kiss.target_pre_voxel", r.kiss.target_pre_voxel);
  r.kiss.max_target_points = static_cast<std::size_t>(declare_parameter<int>(
      "reloc.kiss.max_target_points", static_cast<int>(r.kiss.max_target_points)));
  r.kiss.min_rotation_inliers = static_cast<std::size_t>(declare_parameter<int>(
      "reloc.kiss.min_rotation_inliers", static_cast<int>(r.kiss.min_rotation_inliers)));
  r.kiss.min_final_inliers = static_cast<std::size_t>(declare_parameter<int>(
      "reloc.kiss.min_final_inliers", static_cast<int>(r.kiss.min_final_inliers)));
  r.kiss.min_agreeing_candidates = declare_parameter<int>("reloc.kiss.min_agreeing_candidates", r.kiss.min_agreeing_candidates);
  r.kiss.max_tilt_deg = declare_parameter<double>("reloc.kiss.max_tilt_deg", r.kiss.max_tilt_deg);
  r.genz.map_voxel = declare_parameter<double>("reloc.genz.map_voxel", r.genz.map_voxel);
  r.genz.max_points_per_voxel = declare_parameter<int>("reloc.genz.max_points_per_voxel", r.genz.max_points_per_voxel);
  r.genz.planarity_threshold = declare_parameter<double>("reloc.genz.planarity_threshold", r.genz.planarity_threshold);
  r.genz.source_voxel = declare_parameter<double>("reloc.genz.source_voxel", r.genz.source_voxel);
  r.genz.max_iterations = declare_parameter<int>("reloc.genz.max_iterations", r.genz.max_iterations);
  r.genz.convergence = declare_parameter<double>("reloc.genz.convergence", r.genz.convergence);
  r.genz.coarse_max_corr = declare_parameter<double>("reloc.genz.coarse_max_corr", r.genz.coarse_max_corr);
  r.genz.fine_max_corr = declare_parameter<double>("reloc.genz.fine_max_corr", r.genz.fine_max_corr);
  r.fc.map_voxel = declare_parameter<double>("reloc.fc.map_voxel", r.fc.map_voxel);
  r.fc.inlier_dist = declare_parameter<double>("reloc.fc.inlier_dist", r.fc.inlier_dist);
  r.fc.min_inlier_ratio = declare_parameter<double>("reloc.fc.min_inlier_ratio", r.fc.min_inlier_ratio);
  r.fc.wall_band_min = declare_parameter<double>("reloc.fc.wall_band_min", r.fc.wall_band_min);
  r.fc.wall_band_max = declare_parameter<double>("reloc.fc.wall_band_max", r.fc.wall_band_max);
  r.fc.min_wall_inlier_ratio = declare_parameter<double>("reloc.fc.min_wall_inlier_ratio", r.fc.min_wall_inlier_ratio);
  r.fc.min_coverage = declare_parameter<double>("reloc.fc.min_coverage", r.fc.min_coverage);
  r.fc.min_sector_points = declare_parameter<int>("reloc.fc.min_sector_points", r.fc.min_sector_points);
  r.fc.max_rmse = declare_parameter<double>("reloc.fc.max_rmse", r.fc.max_rmse);
  r.fc.max_delta_trans_manual = declare_parameter<double>("reloc.fc.max_delta_trans_manual", r.fc.max_delta_trans_manual);
  r.fc.max_delta_rot_deg_manual = declare_parameter<double>("reloc.fc.max_delta_rot_deg_manual", r.fc.max_delta_rot_deg_manual);
  r.fc.max_delta_trans_kiss = declare_parameter<double>("reloc.fc.max_delta_trans_kiss", r.fc.max_delta_trans_kiss);
  r.fc.max_delta_rot_deg_kiss = declare_parameter<double>("reloc.fc.max_delta_rot_deg_kiss", r.fc.max_delta_rot_deg_kiss);
  r.fc.ambiguity_trans = declare_parameter<double>("reloc.fc.ambiguity_trans", r.fc.ambiguity_trans);
  r.fc.ambiguity_rot_deg = declare_parameter<double>("reloc.fc.ambiguity_rot_deg", r.fc.ambiguity_rot_deg);
  auto& m = r.map_update;
  m.enable = declare_parameter<bool>("map_update.enable", m.enable);
  m.kf_trans_thresh = declare_parameter<double>("map_update.kf_trans_thresh", m.kf_trans_thresh);
  m.kf_rot_thresh_deg = declare_parameter<double>("map_update.kf_rot_thresh_deg", m.kf_rot_thresh_deg);
  m.min_match_ratio = declare_parameter<double>("map_update.min_match_ratio", m.min_match_ratio);
  m.min_matched_points = declare_parameter<int>("map_update.min_matched_points", m.min_matched_points);
  m.min_base_ratio = declare_parameter<double>("map_update.min_base_ratio", m.min_base_ratio);
  m.min_base_matched = declare_parameter<int>("map_update.min_base_matched", m.min_base_matched);
  m.max_match_rmse = declare_parameter<double>("map_update.max_match_rmse", m.max_match_rmse);
  m.min_base_wall_matched = declare_parameter<int>("map_update.min_base_wall_matched", m.min_base_wall_matched);
  m.min_wall_eig = declare_parameter<double>("map_update.min_wall_eig", m.min_wall_eig);
  m.min_wall_anisotropy = declare_parameter<double>("map_update.min_wall_anisotropy", m.min_wall_anisotropy);
  m.max_speed = declare_parameter<double>("map_update.max_speed", m.max_speed);
  m.max_angular_vel = declare_parameter<double>("map_update.max_angular_vel", m.max_angular_vel);
  m.pause_during_driverseat = declare_parameter<bool>("map_update.pause_during_driverseat", m.pause_during_driverseat);
  m.vehicle_exclude_margin = declare_parameter<double>("map_update.vehicle_exclude_margin", m.vehicle_exclude_margin);
  m.ground_grid_res = declare_parameter<double>("map_update.ground_grid_res", m.ground_grid_res);
  m.max_floor_variation = declare_parameter<double>("map_update.max_floor_variation", m.max_floor_variation);
  m.obs_z_min = declare_parameter<double>("map_update.obs_z_min", m.obs_z_min);
  m.obs_z_max = declare_parameter<double>("map_update.obs_z_max", m.obs_z_max);
  m.min_range = declare_parameter<double>("map_update.min_range", m.min_range);
  m.max_add_range = declare_parameter<double>("map_update.max_add_range", m.max_add_range);
  m.max_carve_range = declare_parameter<double>("map_update.max_carve_range", m.max_carve_range);
  m.confirm_hits = declare_parameter<int>("map_update.confirm_hits", m.confirm_hits);
  m.confirm_min_age_sec = declare_parameter<double>("map_update.confirm_min_age_sec", m.confirm_min_age_sec);
  m.carve_confirm_misses = declare_parameter<int>("map_update.carve_confirm_misses", m.carve_confirm_misses);
  m.carve_added_misses = declare_parameter<int>("map_update.carve_added_misses", m.carve_added_misses);
  m.carve_margin = declare_parameter<double>("map_update.carve_margin", m.carve_margin);
  m.carve_min_margin = declare_parameter<double>("map_update.carve_min_margin", m.carve_min_margin);
  m.carve_ray_radius = declare_parameter<double>("map_update.carve_ray_radius", m.carve_ray_radius);
  m.carve_min_baseline = declare_parameter<double>("map_update.carve_min_baseline", m.carve_min_baseline);
  m.pending_ttl_sec = declare_parameter<double>("map_update.pending_ttl_sec", m.pending_ttl_sec);
  m.pending_add_ttl_sec = declare_parameter<double>("map_update.pending_add_ttl_sec", m.pending_add_ttl_sec);
  m.carve_miss_ttl_sec = declare_parameter<double>("map_update.carve_miss_ttl_sec", m.carve_miss_ttl_sec);
  m.min_points_per_voxel = declare_parameter<int>("map_update.min_points_per_voxel", m.min_points_per_voxel);
  m.close_density_range = declare_parameter<double>("map_update.close_density_range", m.close_density_range);
  m.require_neighbor_support = declare_parameter<bool>("map_update.require_neighbor_support", m.require_neighbor_support);
  m.clean_l0_floating_noise = declare_parameter<bool>("map_update.clean_l0_floating_noise", m.clean_l0_floating_noise);
  m.quarantine_sec = declare_parameter<double>("map_update.quarantine_sec", m.quarantine_sec);
  m.min_changed_voxels = declare_parameter<int>("map_update.min_changed_voxels", m.min_changed_voxels);
  m.min_cluster_voxels = declare_parameter<int>("map_update.min_cluster_voxels", m.min_cluster_voxels);
  m.commit_cooldown_sec = declare_parameter<double>("map_update.commit_cooldown_sec", m.commit_cooldown_sec);
  m.max_commit_defer_sec = declare_parameter<double>("map_update.max_commit_defer_sec", m.max_commit_defer_sec);
  m.max_uncommitted_age_sec = declare_parameter<double>("map_update.max_uncommitted_age_sec", m.max_uncommitted_age_sec);
  m.pgm.enable = declare_parameter<bool>("map_update.pgm.enable", m.pgm.enable);
  m.pgm.create_if_missing = declare_parameter<bool>("map_update.pgm.create_if_missing", m.pgm.create_if_missing);
  m.pgm.resolution = declare_parameter<double>("map_update.pgm.resolution", m.pgm.resolution);
  m.pgm.z_min = declare_parameter<double>("map_update.pgm.z_min", m.pgm.z_min);
  m.pgm.z_max = declare_parameter<double>("map_update.pgm.z_max", m.pgm.z_max);
  m.pgm.reload_service = declare_parameter<std::string>("map_update.pgm.reload_service", m.pgm.reload_service);
  const bool kiss_voxels_ok = !r.kiss.voxel_sizes.empty() &&
      std::all_of(r.kiss.voxel_sizes.begin(), r.kiss.voxel_sizes.end(), [](double v) { return v >= 0.05; });
  const bool map_update_ok =
      !m.enable ||
      (m.kf_trans_thresh >= 0 && m.kf_rot_thresh_deg >= 0 &&
       m.min_match_ratio >= 0 && m.min_match_ratio <= 1 && m.min_matched_points >= 10 &&
       m.min_base_ratio >= 0 && m.min_base_ratio <= 1 && m.min_base_matched >= 5 &&
       m.max_match_rmse > 0 && m.min_base_wall_matched >= 0 &&
       m.min_wall_eig >= 0 && m.min_wall_anisotropy >= 0 && m.min_wall_anisotropy <= 0.5 &&
       m.max_speed > 0 && m.max_angular_vel > 0 && m.vehicle_exclude_margin >= 0 &&
       m.ground_grid_res >= 0.2 && m.max_floor_variation > 0 && m.obs_z_min < m.obs_z_max &&
       m.min_range >= 0.1 && m.max_add_range > m.min_range && m.max_carve_range > m.min_range &&
       m.confirm_hits >= 1 && m.confirm_min_age_sec >= 0 &&
       m.carve_confirm_misses >= 1 && m.carve_added_misses >= 1 &&
       m.carve_margin > 0 && m.carve_min_margin > 0 && m.carve_min_margin <= m.carve_margin &&
       m.carve_ray_radius > 0 && m.carve_min_baseline >= 0 &&
       m.pending_ttl_sec >= 0 && m.pending_add_ttl_sec >= 0 && m.carve_miss_ttl_sec >= 0 &&
       m.min_points_per_voxel >= 1 && m.close_density_range >= 0 && m.quarantine_sec >= 0 &&
       m.min_changed_voxels >= 1 && m.min_cluster_voxels >= 1 &&
       m.commit_cooldown_sec >= 0 && m.max_commit_defer_sec >= 0 &&
       m.max_uncommitted_age_sec >= 0 &&
       (!m.pgm.enable || (m.pgm.resolution > 0 && m.pgm.z_min < m.pgm.z_max)));
  if (!map_update_ok || r.cold_start.max_attempts < 0 || !kiss_voxels_ok ||
      !std::isfinite(r.still.cmd_hold_sec) || r.still.cmd_hold_sec < 0 || r.still.max_gyro_mean <= 0 || r.still.max_gyro_std <= 0 ||
      r.still.max_acc_std <= 0 || r.zupt.velocity_sigma <= 0 || r.verify.frames < 0 ||
      r.hold.sigma_pos <= 0 || r.hold.sigma_rot_deg <= 0 || r.hold.max_offset <= 0 || r.hold.max_rot_deg <= 0 ||
      (r.vehicle.enable && (r.vehicle.cloud_topic.empty() || r.vehicle.box_topic.empty() ||
                            r.vehicle.timeout_sec <= 0 || r.vehicle.min_points < 1)) ||
      (r.vehicle.enable && u.enable && (u.start_topic.empty() || u.stop_topic.empty() ||
                                        u.clear_topic.empty() || u.margin < 0 || u.min_range < 0)) ||
      r.verify.min_match_ratio < 0 || r.verify.min_match_ratio > 1 ||
      r.verify.max_still_drift <= 0 || r.verify.max_speed <= 0 ||
      !positive(r.last_pose.max_delta_trans) || !positive(r.last_pose.max_delta_rot_deg) ||
      r.origin_prior.workers < 1 || r.origin_prior.workers > 4 ||
      r.origin_prior.yaw_step_deg <= 0 || r.origin_prior.yaw_step_deg > 360 ||
      r.origin_prior.max_delta_trans <= 0 || r.kiss.min_agreeing_candidates < 1 || r.genz.map_voxel <= 0 ||
      r.genz.max_points_per_voxel < 1 || r.genz.max_iterations < 1 || r.genz.coarse_max_corr <= 0 ||
      r.genz.fine_max_corr <= 0 || r.fc.map_voxel <= 0 || r.fc.inlier_dist <= 0 ||
      r.fc.wall_band_min >= r.fc.wall_band_max || r.fc.min_sector_points < 1)
    throw std::runtime_error("Invalid reloc.* parameters");
  if (g_filter_rate < 1 || g_pub_step < 1 || g_ivox_resolution <= 0 ||
      g_voxel_fliter_size <= 0 || g_kf_max_iterations < 1 ||
      imu_timeout_ <= 0 || lidar_timeout_ <= 0 || still_dropout_max_ < 0)
    throw std::runtime_error("Invalid localization sensor/filter/watchdog parameters");
  if (declare_parameter<bool>("runtime.publish_imu_prediction", true)) {
    prediction_max_horizon_ = declare_parameter<double>(
        "runtime.imu_prediction_max_horizon_sec", prediction_max_horizon_);
    if (!std::isfinite(prediction_max_horizon_) || prediction_max_horizon_ <= 0 ||
        prediction_max_horizon_ > ImuPosePrediction::kHistorySeconds)
      throw std::runtime_error("runtime.imu_prediction_max_horizon_sec must be in (0, 1]");
    prediction_pub_ = create_publisher<nav_msgs::msg::Odometry>(
        "hikari_loc/imu_prediction", rclcpp::SensorDataQoS().keep_last(1));
  }
  loc_state_pub_ = create_publisher<std_msgs::msg::Int32>("hikari_loc/loc_state", 10);
  ndt_status_pub_ = create_publisher<std_msgs::msg::Int32>("hikari_loc/ndt_status", 10);
  loc_status_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>("hikari_loc/status", 10);
  loc_marker_pub_ = create_publisher<visualization_msgs::msg::Marker>("hikari_loc/loc_status", 10);
  global_map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      "/pcdmap", rclcpp::QoS(1).reliable().transient_local());
  map_patch_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      "hikari_loc/map_patch", rclcpp::QoS(1).reliable().transient_local());
  reset_map_srv_ = create_service<std_srvs::srv::Trigger>(
      "~/reset_map_to_origin",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
        if (!reset_map_handler_) {
          res->success = false;
          res->message = "Map reset handler is not initialized";
          return;
        }
        std::string msg;
        res->success = reset_map_handler_(msg);
        res->message = msg;
      });
#ifdef SUPER_LIO_HAS_NAV2_MSGS
  if (r.map_update.pgm.enable && !r.map_update.pgm.reload_service.empty()) {
    nav2_load_map_client_ = create_client<nav2_msgs::srv::LoadMap>(r.map_update.pgm.reload_service);
  }
#endif
  loc_status_timer_ = create_wall_timer(std::chrono::milliseconds(200), [this]() { publishLocStatus(); });
  setupCmdVel();
  setupWheelOdom();
  setupVehicleCloud();
}

std::optional<SE3> ROSWrapper::initialImuPose(const SE3& pose, const M3& level) const {
  if (initial_pose_frame_ == loc_lidar_frame_) return pose * g_lidar_imu.inverse();
  SE3 lidar_base;
  if (initial_pose_frame_ == base_frame_) {
    lidar_base = lidar_base_;
  } else if (!reloc_options_.wheel_odom.use_tf &&
             initial_pose_frame_ == reloc_options_.wheel_odom.frame_id) {
    lidar_base = wheel_lidar_chassis_;
  } else {
    try {
      const auto tf = wheel_tf_buffer_->lookupTransform(loc_lidar_frame_, initial_pose_frame_, tf2::TimePointZero);
      const auto& q = tf.transform.rotation;
      const auto& t = tf.transform.translation;
      lidar_base = SE3(Quat(q.w,q.x,q.y,q.z).normalized(), V3(t.x,t.y,t.z));
    } catch (const tf2::TransformException& e) {
      LOG(WARNING) << "[Reloc] waiting for initialpose TF: " << e.what();
      return std::nullopt;
    }
  }
  const auto T = manualImuPose(pose.matrix().cast<double>(),
      (g_lidar_imu * lidar_base).matrix().cast<double>(), level.cast<double>());
  if (!T.allFinite()) return std::nullopt;
  return SE3(M3(T.topLeftCorner<3,3>().cast<scalar>()), V3(T.topRightCorner<3,1>().cast<scalar>()));
}

void ROSWrapper::setupWheelOdom() {
  const auto& w = reloc_options_.wheel_odom;
  if (w.use_tf || (initial_pose_frame_ != loc_lidar_frame_ && initial_pose_frame_ != base_frame_ &&
                   initial_pose_frame_ != w.frame_id)) {
    wheel_tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    wheel_tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*wheel_tf_buffer_);
  }
  if (!w.use_tf) {
    const auto& a = w.lidar_to_base_xyz_rpy;
    const M3 R = (Eigen::AngleAxis<scalar>(a[5], V3::UnitZ()) *
                  Eigen::AngleAxis<scalar>(a[4], V3::UnitY()) *
                  Eigen::AngleAxis<scalar>(a[3], V3::UnitX())).toRotationMatrix();
    wheel_lidar_chassis_ = SE3(R, V3(a[0], a[1], a[2]));
  }

  if (!w.enable) return;
  using Odom = nav_msgs::msg::Odometry;
  wheel_sub_ = create_subscription<Odom>(
      w.topic, rclcpp::QoS(rclcpp::KeepLast(10)).best_effort(), [this](Odom::ConstSharedPtr msg) {
        const auto& t = msg->twist.twist;
        const auto& stamp = msg->header.stamp;
        if (!std::isfinite(t.linear.x) || !std::isfinite(t.linear.y) || !std::isfinite(t.angular.z) ||
            stamp.sec < 0 || stamp.nanosec >= 1000000000) return;
        const double time = rclcpp::Time(stamp).seconds();
        const auto& cfg = reloc_options_.wheel_odom;
        const double received = now().seconds();
        // A corrupt future stamp must not permanently block motion tracking.
        if (time > received + cfg.timeout_sec) return;
        WheelReading reading{time > 0 ? time : received, std::chrono::steady_clock::now(),
                             t.linear.x, t.linear.y, t.angular.z, msg->child_frame_id};
        std::lock_guard lock(wheel_mutex_);
        motion_.observe(reading, cfg);
        wheel_history_.add(reading);
      });
}

ROSWrapper::WheelOdomSample ROSWrapper::wheelOdomState(std::optional<double> scan_end) const {
  WheelOdomSample out;
  const auto& w = reloc_options_.wheel_odom;
  if (!w.enable) return out;
  std::lock_guard lock(wheel_mutex_);
  const auto selected = wheel_history_.select(scan_end ? *scan_end : now().seconds(), w, motion_.command);
  out.future_only = selected.future_only;
  if (!selected.reading) return out;
  const auto& sample = *selected.reading;
  const std::chrono::duration<double> age = std::chrono::steady_clock::now() - sample.receive_time;
  if (!scan_end && age.count() > w.timeout_sec) return out;
  out.stamp = sample.stamp;
  out.confirmed = selected.confirmed;
  out.fresh = true;
  out.vx = sample.vx;
  out.vy = sample.vy;
  out.wz = sample.wz;
  out.linear_still = sample.linearStill(w);
  out.still = sample.still(w);
  if (!scan_end || out.still) return out;

  if (w.use_tf) {
    std::string frame = w.frame_id.empty() ? sample.child_frame_id : w.frame_id;
    if (frame.empty()) frame = "base_link";
    if (frame != wheel_cached_frame_) {
      try {
        const auto tf = wheel_tf_buffer_->lookupTransform(loc_lidar_frame_, frame, tf2::TimePointZero);
        const auto& q = tf.transform.rotation;
        const auto& t = tf.transform.translation;
        wheel_lidar_chassis_ = SE3(Quat(q.w, q.x, q.y, q.z).normalized(), V3(t.x, t.y, t.z));
        wheel_cached_frame_ = frame;
      } catch (const tf2::TransformException& e) {
        LOG_FIRST_N(WARNING, 1) << "[Wheel] Waiting for " << loc_lidar_frame_ << " <- " << frame
                                << ", skipping chassis velocity fusion: " << e.what();
        return out;
      }
    }
  }
  const SE3 base_to_wheel(SO3(),
                          V3(w.base_to_wheel_xyz[0], w.base_to_wheel_xyz[1], w.base_to_wheel_xyz[2]));
  out.T_imu_chassis = g_lidar_imu * wheel_lidar_chassis_ * base_to_wheel;
  out.has_extrinsic = true;
  return out;
}

void ROSWrapper::setupCmdVel() {
  const auto& still = reloc_options_.still;
  if (still.cmd_vel_topic.empty()) {
    LOG(WARNING) << YELLOW << " ---> [Still] no still.cmd_vel_topic: command fallback disabled, ZUPT needs fresh wheels" << RESET;
    return;
  }
  // Best effort matches both reliable and best-effort publishers.
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().durability_volatile();
  // Idle from startup: a robot nobody has commanded yet is standing.
  auto on_cmd = [this](const geometry_msgs::msg::Twist& twist) {
    constexpr double kZero = 1e-3;
    if (std::abs(twist.linear.x) > kZero || std::abs(twist.linear.y) > kZero ||
        std::abs(twist.angular.z) > kZero) {
      motion_.recordCommand(now().seconds());
      // The robot may move before the next scan: a dropout from here on is not
      // a standstill, even once this command has expired. Same thread as the
      // watchdog and the scans (single-threaded executor).
    }
  };
  if (still.cmd_vel_stamped)
    cmd_vel_stamped_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
        still.cmd_vel_topic, qos,
        [on_cmd](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) { on_cmd(msg->twist); });
  else
    cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        still.cmd_vel_topic, qos, [on_cmd](geometry_msgs::msg::Twist::ConstSharedPtr msg) { on_cmd(*msg); });
  LOG(INFO) << GREEN << " ---> [Still] commanded velocity from " << still.cmd_vel_topic
            << ", hold " << still.cmd_hold_sec << " s" << RESET;
}

ROSWrapper::CmdState ROSWrapper::cmdState() const {
  const std::size_t publishers = cmd_vel_sub_ ? cmd_vel_sub_->get_publisher_count()
                               : cmd_vel_stamped_sub_ ? cmd_vel_stamped_sub_->get_publisher_count() : 0;
  // twist_mux goes quiet when idle, so silence counts as zero command; but with
  // nobody on the topic (wrong name, mux down) there is no evidence at all.
  if (publishers == 0) return CmdState::kUnknown;
  return motion_.command < 0 || now().seconds() - motion_.command >= reloc_options_.still.cmd_hold_sec
      ? CmdState::kIdle : CmdState::kMoving;
}

void ROSWrapper::setupVehicleCloud() {
  const auto& vehicle = reloc_options_.vehicle;
  if (!vehicle.enable) return;
  // Latched on the modeling side: a restarted localization still gets the last run.
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
  vehicle_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      vehicle.cloud_topic, qos, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        vehicle_cloud_msg_ = msg;
        tryAcceptVehicle();
      });
  vehicle_box_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      vehicle.box_topic, qos, [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
        vehicle_box_stamp_ = rclcpp::Time(msg->header.stamp).seconds();
        const auto& q = msg->pose.orientation;
        vehicle_box_yaw_ = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        tryAcceptVehicle();
      });
  LOG(INFO) << GREEN << " ---> [Vehicle] cloud from " << vehicle.cloud_topic << " (with " << vehicle.box_topic
            << "), kept " << vehicle.timeout_sec << " s" << RESET;
  const auto& update = vehicle.update;
  if (!update.enable) return;
  // Best effort matches both reliable and best-effort publishers.
  const auto command_qos = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().durability_volatile();
  auto on_command = [this](const char* name, auto apply) {
    return [this, name, apply](std_msgs::msg::Bool::ConstSharedPtr msg) {
      if (!msg->data) return;
      apply();
      LOG(INFO) << GREEN << " ---> [Vehicle] " << name << ": map update "
                << (vehicle_collecting_ ? "collecting" : "stopped") << RESET;
    };
  };
  // A new start also drops whatever an unfinished previous docking collected.
  vehicle_start_sub_ = create_subscription<std_msgs::msg::Bool>(
      update.start_topic, command_qos, on_command(update.start_topic.c_str(), [this]() {
        vehicle_layer_clear_ = true;
        vehicle_collecting_ = true;
      }));
  // Stop collecting on any /driverseat_in_done completion; if docking failed
  // (false), also drop the partial layer so aborted/drifting scans do not
  // pollute ivox during retract and retry.
  vehicle_stop_sub_ = create_subscription<std_msgs::msg::Bool>(
      update.stop_topic, command_qos,
      [this, name = update.stop_topic](std_msgs::msg::Bool::ConstSharedPtr msg) {
        if (!vehicle_collecting_) return;
        vehicle_collecting_ = false;
        if (!msg->data) vehicle_layer_clear_ = true;
        LOG(INFO) << GREEN << " ---> [Vehicle] " << name << ": map update stopped"
                  << (msg->data ? "" : " (aborted, layer cleared)") << RESET;
      });
  vehicle_layer_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      "hikari_loc/vehicle_layer", rclcpp::QoS(1).reliable().transient_local());
  vehicle_clear_sub_ = create_subscription<std_msgs::msg::Bool>(
      update.clear_topic, command_qos, on_command(update.clear_topic.c_str(), [this]() {
        vehicle_collecting_ = false;
        vehicle_layer_clear_ = true;
      }));
  LOG(INFO) << GREEN << " ---> [Vehicle] map update: " << update.start_topic << " -> " << update.stop_topic
            << ", cleared on " << update.clear_topic << ", margin " << update.margin << " m, min range "
            << update.min_range << " m" << RESET;
}

void ROSWrapper::tryAcceptVehicle() {
  // Both are published in one modeling run with the same stamp; a cloud without
  // its box comes from a failed run and is never used.
  constexpr double kPairTolerance = 0.5;  // s
  if (!vehicle_cloud_msg_ || vehicle_box_stamp_ < 0) return;
  const double stamp = rclcpp::Time(vehicle_cloud_msg_->header.stamp).seconds();
  if (stamp == vehicle_checked_stamp_ || std::abs(stamp - vehicle_box_stamp_) > kPairTolerance) return;
  vehicle_checked_stamp_ = stamp;
  const auto& vehicle = reloc_options_.vehicle;
  const double age = now().seconds() - stamp;
  if (vehicle_cloud_msg_->header.frame_id != map_frame_) {
    LOG(WARNING) << YELLOW << " ---> [Vehicle] cloud ignored: frame " << vehicle_cloud_msg_->header.frame_id
                 << ", expected " << map_frame_ << RESET;
    return;
  }
  if (age > vehicle.timeout_sec) {
    LOG(INFO) << YELLOW << " ---> [Vehicle] cloud ignored: modeled " << age << " s ago (timeout "
              << vehicle.timeout_sec << " s)" << RESET;
    return;
  }
  pcl::PointCloud<pcl::PointXYZ> cloud;
  pcl::fromROSMsg(*vehicle_cloud_msg_, cloud);
  VV3 points;
  points.reserve(cloud.size());
  for (const auto& p : cloud)
    if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) points.emplace_back(p.x, p.y, p.z);
  if (points.size() < static_cast<std::size_t>(vehicle.min_points)) {
    LOG(WARNING) << YELLOW << " ---> [Vehicle] cloud ignored: " << points.size() << " points (min "
                 << vehicle.min_points << ")" << RESET;
    return;
  }
  vehicle_pending_.swap(points);
  vehicle_pending_yaw_ = vehicle_box_yaw_;
  vehicle_pending_set_ = true;
  vehicle_map_stamp_ = stamp;
}

void ROSWrapper::pubVehicleLayer(const VV3& points) {
  if (!vehicle_layer_pub_) return;
  pcl::PointCloud<pcl::PointXYZ> cloud;
  cloud.reserve(points.size());
  for (const auto& p : points) cloud.emplace_back(p.x(), p.y(), p.z());
  sensor_msgs::msg::PointCloud2 msg;
  pcl::toROSMsg(cloud, msg);
  msg.header.frame_id = map_frame_;
  msg.header.stamp = now();
  vehicle_layer_pub_->publish(msg);
}

void ROSWrapper::pubMapPatch(const CloudPtr& cloud) {
  if (!map_patch_pub_ || !cloud) return;
  sensor_msgs::msg::PointCloud2 msg;
  pcl::toROSMsg(*cloud, msg);
  msg.header.frame_id = map_frame_;
  msg.header.stamp = now();
  map_patch_pub_->publish(msg);
}

void ROSWrapper::notifyNav2MapReload(const std::string& yaml_path) {
  if (yaml_path.empty()) return;
#ifdef SUPER_LIO_HAS_NAV2_MSGS
  if (!nav2_load_map_client_ || !nav2_load_map_client_->service_is_ready()) return;
  auto req = std::make_shared<nav2_msgs::srv::LoadMap::Request>();
  req->map_url = yaml_path;
  nav2_load_map_client_->async_send_request(
      req, [yaml_path](rclcpp::Client<nav2_msgs::srv::LoadMap>::SharedFuture fut) {
        try {
          const auto resp = fut.get();
          if (resp && resp->result == nav2_msgs::srv::LoadMap::Response::RESULT_SUCCESS) {
            LOG(INFO) << GREEN << " ---> [MapUpdate] Nav2 map_server reloaded " << yaml_path << RESET;
          } else {
            LOG(WARNING) << YELLOW << " ---> [MapUpdate] Nav2 map_server reload returned code "
                         << (resp ? static_cast<int>(resp->result) : -1) << RESET;
          }
        } catch (const std::exception& e) {
          LOG(WARNING) << YELLOW << " ---> [MapUpdate] Nav2 reload exception: " << e.what() << RESET;
        }
      });
#else
  (void)yaml_path;
#endif
}

bool ROSWrapper::takeVehicleUpdate(VV3& points, scalar& yaw) {
  if (vehicle_pending_set_) {
    points.swap(vehicle_pending_);
    yaw = vehicle_pending_yaw_;
    vehicle_pending_.clear();
    vehicle_pending_set_ = false;
    return true;
  }
  if (vehicle_map_stamp_ < 0 || now().seconds() - vehicle_map_stamp_ <= reloc_options_.vehicle.timeout_sec)
    return false;
  vehicle_map_stamp_ = -1;
  points.clear();
  return true;
}

void ROSWrapper::reportLidarTiming(double pose_stamp) {
  if (!synchronized_lidar_timing_) return;
  const auto timing = std::exchange(synchronized_lidar_timing_, std::nullopt).value();
  const auto output = LidarData::Timing::Clock::now();
  const auto millis = [](auto elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
  };
  const double output_interval_ms = last_timed_scan_end_ >= 0
      ? millis(output - last_timed_lidar_output_) : -1.0;
  const double scan_interval_ms = last_timed_scan_end_ >= 0
      ? (synchronized_scan_end_ - last_timed_scan_end_) * 1000.0 : -1.0;
  last_timed_lidar_output_ = output;
  last_timed_scan_end_ = synchronized_scan_end_;

  const double pose_age_ms = (now().seconds() - pose_stamp) * 1000.0;
  const double callback_age_ms = (timing.callback_ros_time - synchronized_scan_end_) * 1000.0;
  const double queue_ms = millis(timing.synchronized - timing.enqueued);
  const bool delayed = pose_age_ms >= 200 || output_interval_ms >= 180 ||
                       callback_age_ms >= 150 || queue_ms >= 100;
  if (output - last_lidar_timing_log_ <
      (delayed ? std::chrono::milliseconds(250) : std::chrono::milliseconds(10000))) return;
  last_lidar_timing_log_ = output;

  // DDS write time uses the publisher's system clock, while steady durations
  // below measure only work and waiting inside this process.
  const double dds_to_callback_ms = timing.dds_write_ns > 0
      ? (timing.callback_system_ns - timing.dds_write_ns) / 1e6 : -1.0;
  RCLCPP_INFO(get_logger(),
      "[LidarTiming] scan_end=%.6f dds_write_ns=%lld callback_ros=%.6f dds_to_callback_ms=%.1f "
      "callback_age_ms=%.1f preprocess_ms=%.1f queue_ms=%.1f sync_to_output_ms=%.1f "
      "imu_at_enqueue=%.6f imu_at_sync=%.6f queue_at_sync=%zu "
      "pose_stamp=%.6f pose_age_ms=%.1f scan_interval_ms=%.1f output_interval_ms=%.1f",
      synchronized_scan_end_, static_cast<long long>(timing.dds_write_ns), timing.callback_ros_time,
      dds_to_callback_ms, callback_age_ms, millis(timing.enqueued - timing.callback),
      queue_ms, millis(output - timing.synchronized), timing.imu_at_enqueue, timing.imu_at_sync,
      timing.queue_at_sync, pose_stamp, pose_age_ms, scan_interval_ms, output_interval_ms);
}

void ROSWrapper::publishImuPrediction(bool corrected) {
  if (!prediction_pub_ || loc_state_ != 2) return;
  if (corrected) {
    imu_prediction_.anchor(eskf_->GetSysState(), eskf_->GetImuScale(), eskf_->GetGravity(),
                           prediction_max_horizon_);
  }
  const auto& estimate = imu_prediction_.estimate();
  if (!estimate || estimate->timestamp <= imu_prediction_.anchorTime()) {
    if (corrected) {
      RCLCPP_INFO_THROTTLE(get_logger(), diagnostic_clock_, 1000,
          "[ImuPrediction] result=unavailable anchor=%.6f latest_imu=%.6f",
          imu_prediction_.anchorTime(), last_timestamp_imu_);
    }
    return;
  }

  const double age = now().seconds() - estimate->timestamp;
  if (age > 0.1 || age < -0.05) {
    RCLCPP_WARN_THROTTLE(get_logger(), diagnostic_clock_, 250,
        "[ImuPrediction] result=stale_imu age_ms=%.1f", age * 1000.0);
    return;
  }

  const bool can_publish =
      last_prediction_stamp_ < 0 || estimate->timestamp - last_prediction_stamp_ >= 0.02;
  if (!corrected && !can_publish) return;
  const SE3 map_base = estimate->GetSE3() * g_lidar_imu * lidar_base_;
  if (corrected) {
    const SE3 corrected_base = eskf_->GetNavState().GetSE3() * g_lidar_imu * lidar_base_;
    const auto offset = map_base.t_ - corrected_base.t_;
    const auto angle = Quat(map_base.R_).angularDistance(Quat(corrected_base.R_));
    RCLCPP_INFO_THROTTLE(get_logger(), diagnostic_clock_, 250,
        "[ImuPrediction] anchor=%.6f predicted_stamp=%.6f corrected_age_ms=%.1f "
        "predicted_age_ms=%.1f horizon_ms=%.1f dx_m=%.4f dy_m=%.4f dz_m=%.4f angle_deg=%.3f",
        imu_prediction_.anchorTime(), estimate->timestamp,
        (age + estimate->timestamp - imu_prediction_.anchorTime()) * 1000.0,
        age * 1000.0, (estimate->timestamp - imu_prediction_.anchorTime()) * 1000.0,
        offset.x(), offset.y(), offset.z(), angle * 180.0 / M_PI);
  }

  // Use real IMU timestamps, capped at 50 Hz on the diagnostic odometry topic.
  if (!can_publish) return;
  nav_msgs::msg::Odometry msg;
  msg.header.stamp = rclcpp::Time(static_cast<int64_t>(estimate->timestamp * 1e9));
  msg.header.frame_id = map_frame_;
  msg.child_frame_id = base_frame_;
  const Quat rotation(map_base.R_);
  msg.pose.pose.position.x = map_base.t_.x();
  msg.pose.pose.position.y = map_base.t_.y();
  msg.pose.pose.position.z = map_base.t_.z();
  msg.pose.pose.orientation.x = rotation.x();
  msg.pose.pose.orientation.y = rotation.y();
  msg.pose.pose.orientation.z = rotation.z();
  msg.pose.pose.orientation.w = rotation.w();
  for (const auto index : {0, 7, 14, 21, 28, 35}) {
    msg.pose.covariance[index] = 1e6;  // Diagnostic only; covariance is not propagated.
    msg.twist.covariance[index] = 1e6;
  }
  prediction_pub_->publish(msg);
  last_prediction_stamp_ = estimate->timestamp;
}

void ROSWrapper::publishLocalization(const NavState& state) {
  const builtin_interfaces::msg::Time stamp = rclcpp::Time(static_cast<int64_t>(state.timestamp * 1e9));
  if (cb_probe_) {
    const double pose_age_ms = (now().seconds() - state.timestamp) * 1000.0;
    if (pose_age_ms >= 200) {
      RCLCPP_WARN_THROTTLE(get_logger(), diagnostic_clock_, 250,
          "[LocLatency] output_pose_age_ms=%.1f lidar_queue=%zu imu_queue=%zu",
          pose_age_ms, lidar_buffer_.size(), imu_buffer_.size());
    }
  }
  const SE3 map_lidar = SE3(state.R, state.p) * g_lidar_imu;
  const Quat q(map_lidar.R_);
  nav_msgs::msg::Odometry odom;
  odom.header.stamp = stamp;
  odom.header.frame_id = map_frame_;
  odom.child_frame_id = loc_lidar_frame_;
  odom.pose.pose.position.x = map_lidar.t_.x();
  odom.pose.pose.position.y = map_lidar.t_.y();
  odom.pose.pose.position.z = map_lidar.t_.z();
  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();
  // Same convention as hikari_loclite: world IMU velocity rotated into lidar.
  const V3 velocity = map_lidar.R_.transpose() * state.v;
  odom.twist.twist.linear.x = velocity.x();
  odom.twist.twist.linear.y = velocity.y();
  odom.twist.twist.linear.z = velocity.z();
  if (publish_odom_) pub_odom_->publish(odom);
  if (publish_path_ && (last_path_stamp_ < 0 || state.timestamp - last_path_stamp_ >= 0.1)) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = odom.header;
    pose.pose = odom.pose.pose;
    path_.header = odom.header;
    path_.poses.push_back(pose);
    if (path_.poses.size() > 5000) path_.poses.erase(path_.poses.begin());
    pub_path_->publish(path_);
    last_path_stamp_ = state.timestamp;
  }
  if (last_output_stamp_ >= 0 && state.timestamp > last_output_stamp_)
    fps_ = 1.0 / (state.timestamp - last_output_stamp_);
  last_output_stamp_ = state.timestamp;
  output_since_degraded_ = true;
  if (!publish_tf_) {
    reportLidarTiming(state.timestamp);
    publishImuPrediction(true);
    return;
  }
  auto send = [&](const std::string& parent, const std::string& child, const SE3& pose) {
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = stamp;
    tf.header.frame_id = parent;
    tf.child_frame_id = child;
    tf.transform.translation.x = pose.t_.x();
    tf.transform.translation.y = pose.t_.y();
    tf.transform.translation.z = pose.t_.z();
    const Quat rotation(pose.R_);
    tf.transform.rotation.x = rotation.x();
    tf.transform.rotation.y = rotation.y();
    tf.transform.rotation.z = rotation.z();
    tf.transform.rotation.w = rotation.w();
    tf_broadcaster_->sendTransform(tf);
  };
  send(map_frame_, base_frame_, map_lidar * lidar_base_);
  reportLidarTiming(state.timestamp);
  // Preserve lidar yaw while removing roll/pitch in the gravity-aligned map.
  const scalar yaw = std::atan2(map_lidar.R_(1, 0), map_lidar.R_(0, 0));
  const M3 map_level = Eigen::AngleAxis<scalar>(yaw, V3::UnitZ()).toRotationMatrix();
  send(loc_lidar_frame_, level_frame_, SE3(M3(map_lidar.R_.transpose() * map_level), V3::Zero()));
  publishImuPrediction(true);
}

void ROSWrapper::publishLocStatus() {
  const double time = now().seconds();
  const double imu_age = last_imu_received_ < 0 ? -1 : std::max(0.0, time - last_imu_received_);
  const double lidar_age = last_lidar_received_ < 0 ? -1 : std::max(0.0, time - last_lidar_received_);
  const bool timed_out = imu_age < 0 || lidar_age < 0 || imu_age > imu_timeout_ || lidar_age > lidar_timeout_;
  // A dropout while standing (ZUPT / pose hold at the last scan, command still
  // idle) cannot move the pose: keep it, DEGRADED, for up to still_dropout_max_.
  const auto wheel = wheelOdomState();
  // A late packet predating a confirmed stop cannot revoke it. Any newer
  // motion event is retained by the timeline even after the sample expires.
  const bool motion_idle = wheel.fresh
      ? wheel.still || wheel.stamp < motion_.rest_stamp
      : !wheel.future_only && cmdState() == CmdState::kIdle;
  const bool ride_out = motion_.standing() && motion_idle && imu_age >= 0 && lidar_age >= 0 &&
                        std::max(imu_age, lidar_age) <= still_dropout_max_;
  if (!is_active()) loc_state_ = 5;
  else if (loc_state_ == 2 && timed_out && ride_out) {
    loc_state_ = 3;
    degraded_since_ = time;
    output_since_degraded_ = false;
    LOG(WARNING) << YELLOW << " ---> [Loc] DEGRADED: sensor timeout while standing still, pose kept; imu_age="
                 << imu_age << " s (limit " << imu_timeout_ << "), lidar_age=" << lidar_age << " s (limit "
                 << lidar_timeout_ << "); LOST if the robot is commanded or no data for " << still_dropout_max_
                 << " s" << RESET;
  } else if (loc_state_ == 3 && !timed_out && output_since_degraded_) {
    loc_state_ = 2;
    LOG(WARNING) << GREEN << " ---> [Loc] GOOD again: sensor data back and tracking, DEGRADED for "
                 << time - degraded_since_ << " s" << RESET;
  } else if ((loc_state_ == 2 || loc_state_ == 3) && timed_out && !ride_out) {
    const char* reason = loc_state_ == 2 ? "" : cmdState() != CmdState::kIdle ? " after DEGRADED (robot commanded)"
                                                                               : " after DEGRADED (dropout too long)";
    loc_state_ = 4;
    LOG(WARNING) << RED << " ---> [Loc] LOST: sensor timeout" << reason << ", imu_age=" << imu_age << " s (limit "
                 << imu_timeout_ << "), lidar_age=" << lidar_age << " s (limit " << lidar_timeout_ << ")" << RESET;
  }
  std_msgs::msg::Int32 state;
  state.data = loc_state_;
  loc_state_pub_->publish(state);
  state.data = 0;
  ndt_status_pub_->publish(state);
  std_msgs::msg::Float32MultiArray status;
  status.layout.dim.resize(1);
  status.layout.dim[0].label = "state;ndt_conf;imu_age_s;lidar_age_s;fps;in_map";
  status.layout.dim[0].size = status.layout.dim[0].stride = 6;
  // PCL fitness is not hikari's NDT confidence: explicitly report unavailable.
  status.data = {static_cast<float>(loc_state_), -1.f, static_cast<float>(imu_age),
                static_cast<float>(lidar_age), loc_state_ == 2 ? static_cast<float>(fps_) : 0.f,
                loc_state_ == 2 || loc_state_ == 3 ? 1.f : 0.f};
  loc_status_pub_->publish(status);
  visualization_msgs::msg::Marker marker;
  marker.header.frame_id = map_frame_;
  marker.header.stamp = now();
  marker.ns = "loc_status";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
  marker.action = visualization_msgs::msg::Marker::ADD;
  if (!path_.poses.empty()) marker.pose.position = path_.poses.back().pose.position;
  marker.pose.position.z += 2;
  marker.pose.orientation.w = 1;
  marker.scale.z = 1.5;
  marker.color.a = 1;
  marker.color.r = loc_state_ == 2 ? 0 : 1;
  marker.color.g = loc_state_ == 2 || loc_state_ == 3 ? 1 : 0;
  marker.text = loc_state_ == 2 ? "GOOD" : loc_state_ == 1 ? "INIT" : loc_state_ == 3 ? "DEGRADED" :
                loc_state_ == 4 ? "LOST" : "WAIT FOR /initialpose";
  loc_marker_pub_->publish(marker);
}
}  // namespace LI2Sup
