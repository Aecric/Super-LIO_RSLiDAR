#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>
#include <Eigen/Geometry>
#include "lio/reloc/reloc_options.h"

namespace LI2Sup {

// A planar base pose specifies heading, not the attitude of a tilted LiDAR.
// Solve yaw after levelling the IMU, then apply the full lever arm.
inline Eigen::Matrix4d manualImuPose(const Eigen::Matrix4d& map_base,
                                     const Eigen::Matrix4d& imu_base,
                                     const Eigen::Matrix3d& level) {
  Eigen::Matrix4d result = map_base * imu_base.inverse();
  if (map_base(2,2) > 0 && map_base.block<1,2>(2,0).norm() < 1e-6) {
    const Eigen::Vector3d forward = level * imu_base.topLeftCorner<3,3>().col(0);
    const double yaw = std::atan2(map_base(1,0), map_base(0,0)) - std::atan2(forward.y(), forward.x());
    result.topLeftCorner<3,3>() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * level;
    result.topRightCorner<3,1>() = map_base.topRightCorner<3,1>() -
        result.topLeftCorner<3,3>() * imu_base.topRightCorner<3,1>();
  }
  return result;
}

// Only called after FC, agreement and ambiguity checks. Never extend an
// explicitly shorter window, including the documented zero-frame override.
inline int originVerifyFrames(int frames, bool adaptive, int attempt, double inlier,
                              double wall, double coverage, double rmse,
                              double translation, double rotation_deg) {
  if (!adaptive || attempt != 1) return frames;
  if (inlier >= 0.95 && wall >= 0.90 && coverage >= 0.875 && rmse <= 0.05 &&
      translation <= 0.5 && rotation_deg <= 5.0) return std::min(frames, 3);
  if (inlier >= 0.90 && wall >= 0.85 && coverage >= 0.75 && rmse <= 0.065 &&
      translation <= 1.0 && rotation_deg <= 10.0) return std::min(frames, 5);
  return frames;
}

// Manual alignment is handled separately. A failed local verification may
// skip the seeds, but must not disable the independent physical bound.
enum class Search { Startup, Predicted, Verified, Global, Wait };
inline Search recoverySearch(bool tracked, bool allow_local, bool predicted, bool verified, bool kiss) {
  if (!tracked) return Search::Startup;
  if (allow_local && predicted) return Search::Predicted;
  if (allow_local && verified) return Search::Verified;
  return kiss ? Search::Global : Search::Wait;
}

// Immutable snapshot for the alignment worker. All transforms are map <- IMU.
// Distances are measured from the prediction, never from an offset search seed.
struct RecoveryPrior {
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  double radius = 0;
  double angle_deg = 0;

  double distance(const Eigen::Matrix4d& candidate) const {
    return (candidate.topRightCorner<3,1>() - pose.topRightCorner<3,1>()).norm();
  }

  double rotation(const Eigen::Matrix4d& candidate) const {
    const Eigen::Matrix3d delta = pose.topLeftCorner<3,3>().transpose() * candidate.topLeftCorner<3,3>();
    return Eigen::AngleAxisd(delta).angle() * 180.0 / M_PI;
  }

  bool accepts(const Eigen::Matrix4d& candidate) const {
    return candidate.allFinite() && distance(candidate) <= radius && rotation(candidate) <= angle_deg;
  }

  std::vector<Eigen::Matrix4d> seeds(const Eigen::Matrix3d& level) const {
    const Eigen::Matrix3d flat = pose.topLeftCorner<3,3>() * level.transpose();
    const double yaw = std::atan2(flat(1,0), flat(0,0));
    std::vector<Eigen::Matrix4d> guesses;
    for (int side : {0, -1, 1}) {
      const double delta = side * std::min(10.0, angle_deg * 0.5) * M_PI / 180.0;
      Eigen::Matrix4d guess = pose;
      guess.topLeftCorner<3,3>() =
          Eigen::AngleAxisd(yaw + delta, Eigen::Vector3d::UnitZ()).toRotationMatrix() * level;
      guesses.push_back(guess);
    }
    return guesses;
  }
};

// Scan-time velocity of the IMU origin, independent of the filter's velocity.
// A missing transform, stale wheel sample or inconsistent yaw yields no evidence.
struct RecoveryMotion {
  Eigen::Vector3d velocity;
  Eigen::Vector3d omega;

  static std::optional<RecoveryMotion> moving(const Eigen::Vector3d& wheel_velocity,
      double wheel_yaw, const Eigen::Matrix3d& imu_chassis, const Eigen::Vector3d& lever,
      const Eigen::Vector3d& gyro, const RelocOptions::WheelOdom& w) {
    const double yaw = imu_chassis.col(2).dot(gyro);
    const Eigen::Vector3d v = imu_chassis * wheel_velocity - gyro.cross(lever);
    if (!v.allFinite() || !gyro.allFinite() || !std::isfinite(wheel_yaw) ||
        std::abs(yaw - wheel_yaw) > w.max_yaw_error ||
        (std::abs(wheel_yaw) > w.still_angular_thresh && yaw * wheel_yaw <= 0)) return {};
    return RecoveryMotion{v, gyro};
  }
};

class RecoveryTrack {
 public:
  // Called before scan matching. Do not feed the corrected velocity back into
  // this integrator: a diverging ESKF can reject perfectly good wheel readings.
  void propagate(double stamp, const std::optional<RecoveryMotion>& motion, const RelocOptions& o) {
    const double dt = stamp - stamp_;
    stamp_ = stamp;
    if (!prior_) return;
    if (!motion || !(dt > 0 && dt <= 0.5)) {
      invalidate();
      return;
    }
    // Keep a stationary anchor as a drift guard even after its recovery prior
    // expires (current() still becomes false) until independent motion arrives.
    const bool stationary = travel_ == 0 && turning_ == 0 &&
                            motion->velocity.isZero() && motion->omega.isZero();
    if (!stationary && stamp - anchor_time_ > o.recovery.max_age) {
      invalidate();
      return;
    }
    auto R = prior_->pose.topLeftCorner<3,3>();
    const Eigen::Vector3d half = motion->omega * (0.5 * dt);
    const Eigen::Matrix3d step = half.isZero() ? Eigen::Matrix3d::Identity().eval()
        : Eigen::AngleAxisd(half.norm(), half.normalized()).toRotationMatrix();
    prior_->pose.topRightCorner<3,1>() += R * step * motion->velocity * dt;
    R = (R * step * step).eval();
    travel_ += motion->velocity.norm() * dt;
    turning_ += motion->omega.norm() * dt;
    prior_->radius = std::min(o.last_pose.max_delta_trans,
                             o.recovery.base_radius + o.recovery.travel_error * travel_);
  }

  // Reject sustained disagreement before the 10-point LOST threshold. A
  // single bad scan never advances the anchor or contributes to map learning.
  enum class Decision { Accept, Suspect, Lost };
  Decision check(const Eigen::Matrix4d& pose, const Eigen::Vector3d& velocity,
                 const std::optional<RecoveryMotion>& motion, const RelocOptions& o) {
    const bool conflict = motion && (!consistentVelocity(pose, velocity, *motion, o) ||
                                      (prior_ && !prior_->accepts(pose)));
    conflicts_ = conflict ? conflicts_ + 1 : 0;
    if (conflicts_ >= o.recovery.conflict_frames) return Decision::Lost;
    return conflict ? Decision::Suspect : Decision::Accept;
  }

  // Only promote good base-map scans. Between promotions the search center
  // moves solely by wheel/gyro integration, including after fusion vetoes.
  void observe(const Eigen::Matrix4d& pose, bool supported, bool reliable, const RelocOptions& o) {
    if (!supported || !reliable || conflicts_ || !pose.allFinite()) {
      streak_ = 0;
      return;
    }
    if (++streak_ < o.recovery.trust_frames) return;
    streak_ = 0;
    // Do not chase a sliding solution while stopped.
    if (prior_ && travel_ == 0 && turning_ == 0) {
      if (prior_->distance(pose) < 0.03 && prior_->rotation(pose) < 2.0) anchor_time_ = stamp_;
      return;
    }
    seed(pose, stamp_, o);
  }

  void seed(const Eigen::Matrix4d& pose, double stamp, const RelocOptions& o) {
    stamp_ = anchor_time_ = stamp;
    conflicts_ = streak_ = 0;
    travel_ = turning_ = 0;
    prior_ = RecoveryPrior{pose, std::min(o.last_pose.max_delta_trans, o.recovery.base_radius),
                           o.last_pose.max_delta_rot_deg};
  }

  const std::optional<RecoveryPrior>& prior() const { return prior_; }
  double stamp() const { return stamp_; }
  void invalidate() { prior_.reset(); streak_ = 0; }
  bool current(double now, const RelocOptions& o) const {
    return prior_ && now >= stamp_ && now - anchor_time_ <= o.recovery.max_age;
  }

 private:
  static bool consistentVelocity(const Eigen::Matrix4d& pose, const Eigen::Vector3d& velocity,
                                 const RecoveryMotion& motion, const RelocOptions& o) {
    return (pose.topLeftCorner<3,3>().transpose() * velocity - motion.velocity).norm()
           <= o.recovery.max_velocity_error;
  }
  std::optional<RecoveryPrior> prior_;
  double stamp_ = -1, anchor_time_ = -1, travel_ = 0, turning_ = 0;
  int conflicts_ = 0, streak_ = 0;
};

}  // namespace LI2Sup
