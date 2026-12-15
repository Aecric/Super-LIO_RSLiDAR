#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <string>
#include "lio/reloc/reloc_options.h"

namespace LI2Sup {

struct WheelReading {
  double stamp;
  std::chrono::steady_clock::time_point receive_time;
  double vx, vy, wz;
  std::string child_frame_id;

  bool linearStill(const RelocOptions::WheelOdom& w) const {
    return std::hypot(vx, vy) <= w.still_linear_thresh;
  }
  bool still(const RelocOptions::WheelOdom& w) const {
    return linearStill(w) && std::abs(wz) <= w.still_angular_thresh;
  }
};

class WheelHistory {
 public:
  void clear() { readings_.clear(); }

  void add(const WheelReading& reading) {
    auto it = std::lower_bound(readings_.begin(), readings_.end(), reading.stamp,
        [](const WheelReading& r, double t) { return r.stamp < t; });
    if (it != readings_.end() && it->stamp == reading.stamp) *it = reading;
    else readings_.insert(it, reading);
    if (readings_.size() > 512) readings_.pop_front();
  }

  struct Selection {
    const WheelReading* reading = nullptr;
    bool confirmed = false;
    bool future_only = false;
  };

  // Use sensor time for queued scans. A later stop must never constrain an earlier scan.
  Selection select(double end, const RelocOptions::WheelOdom& w, double after = -1) const {
    auto it = std::upper_bound(readings_.begin(), readings_.end(), end,
        [](double t, const WheelReading& r) { return t < r.stamp; });
    const bool future = it != readings_.end() && it->stamp - end <= w.timeout_sec;
    if (it == readings_.begin() || end - (it - 1)->stamp > w.timeout_sec)
      return {nullptr, false, future};
    const auto& sample = *--it;
    while (it->stamp > after && it->still(w) && it->child_frame_id == sample.child_frame_id) {
      if (sample.stamp - it->stamp + 1e-6 >= w.still_hold_sec) return {&sample, true};
      if (it == readings_.begin() || it->stamp - (it - 1)->stamp > w.timeout_sec) break;
      --it;
    }
    return {&sample, false};
  }

 private:
  std::deque<WheelReading> readings_;
};

// All stamps here are in the ROS time domain. The watchdog must never be
// re-armed by a queued scan from before the most recent motion event.
struct MotionTimeline {
  double command = -1;
  double wheel_motion = -1;
  double wheel_sample = -1;
  double rest_stamp = -1;
  std::deque<double> commands;

  void recordCommand(double stamp) {
    if (stamp < command) commands.clear();
    command = stamp;
    commands.push_back(stamp);
    if (commands.size() > 512) commands.pop_front();
  }

  bool commandedAt(double end, double hold) const {
    const auto it = std::upper_bound(commands.begin(), commands.end(), end);
    return it != commands.begin() && end - *(it - 1) <= hold;
  }

  void recordScan(bool stationary, double end, double wheel_stamp = -1) {
    // A delayed motion packet between the last wheel and scan timestamps
    // supersedes the wheel evidence even if it predates the scan end.
    rest_stamp = stationary ? (wheel_stamp >= 0 ? wheel_stamp : end) : -1;
  }

  bool standing() const {
    return rest_stamp >= 0 && stationarySince(rest_stamp);
  }

  void observe(const WheelReading& r, const RelocOptions::WheelOdom& w) {
    wheel_sample = std::max(wheel_sample, r.stamp);
    if (!r.still(w)) wheel_motion = std::max(wheel_motion, r.stamp);
  }

  bool stationarySince(double start) const {
    return start > std::max(command, wheel_motion);
  }

  bool fallbackReady(double end, const RelocOptions& options) const {
    const auto& w = options.wheel_odom;
    return (command < 0 || end - command >= options.still.cmd_hold_sec) &&
           (wheel_sample < 0 || end - wheel_sample >= w.timeout_sec + w.still_hold_sec);
  }
};

struct WheelSample {
  bool confirmed = false, future_only = false;
  bool fresh = false, still = false, linear_still = false, has_extrinsic = false;
  double stamp = -1, vx = 0, vy = 0, wz = 0;
};

enum class WheelMode { Skip, Rotate, Drive };

// Observations are chosen before LiDAR correction. A missing transform can
// prevent fusion without invalidating other evidence of motion.
struct MotionInput {
  double end;
  bool command_idle;
  bool imu_valid;
  bool imu_still;
  double speed;
  double yaw_rate;    // bias corrected, in the chassis frame
  double innovation;
};

struct MotionDecision {
  WheelMode mode = WheelMode::Skip;
  bool apply_standstill = false;
  bool motion_confirmed = false;
  bool allow_translation = false;
  bool allow_rotation = false;
  bool collect_map = false;
};

class WheelFusion {
 public:
  MotionDecision decide(const WheelSample& sample, const MotionTimeline& timeline,
                        const MotionInput& input, const RelocOptions& options) {
    MotionDecision result;
    const auto& w = options.wheel_odom;
    if (!input.imu_valid || !std::isfinite(input.speed)) return result;
    if (!sample.fresh || sample.still) {
      const bool idle = sample.fresh
          ? sample.confirmed && timeline.stationarySince(sample.stamp)
          : !sample.future_only && input.command_idle && timeline.fallbackReady(input.end, options);
      result.apply_standstill = idle && input.imu_still && input.speed <= w.still_max_speed &&
          (w.max_innovation == 0 || input.speed <= w.max_innovation);
      if (!sample.fresh && !sample.future_only && !result.apply_standstill) {
        // Filter position and velocity are correlated. Do not let drift alone
        // certify translation in the absence of a motion command.
        result.allow_translation = timeline.commandedAt(input.end, options.still.cmd_hold_sec);
        result.allow_rotation = true;  // also needs independent gyro agreement
      }
      return result;
    }

    // Only a missing prerequisite may be retried. A rejected timestamp stays
    // rejected, even if a later scan has a smaller innovation.
    const bool held = sample.stamp == evaluated_;
    if (sample.stamp < evaluated_ || (held && !accepted_)) return result;
    if (!sample.has_extrinsic) {
      // Wheel speed magnitude does not require a frame rotation. Still need
      // two consistent corrected poses before confirming movement.
      const double speed_error = std::abs(std::hypot(sample.vx, sample.vy) - input.speed);
      result.allow_translation = !sample.linear_still &&
          (w.max_innovation == 0 || speed_error <= w.max_innovation);
      result.allow_rotation = std::abs(sample.wz) > w.still_angular_thresh;
      return result;
    }

    // Recheck held samples against this scan without adding information twice.
    evaluated_ = sample.stamp;
    accepted_ = false;
    if (!std::isfinite(input.yaw_rate) || !std::isfinite(input.innovation) ||
        (w.max_innovation > 0 && input.innovation > w.max_innovation) ||
        std::abs(sample.wz - input.yaw_rate) > w.max_yaw_error) return result;
    const bool turning = std::abs(sample.wz) > w.still_angular_thresh;
    if (turning && (sample.wz * input.yaw_rate <= 0 ||
                    std::abs(input.yaw_rate) <= w.still_angular_thresh)) return result;

    accepted_ = true;
    result.motion_confirmed = true;
    if (!held) result.mode = sample.linear_still ? WheelMode::Rotate : WheelMode::Drive;
    return result;
  }

 private:
  double evaluated_ = -1;
  bool accepted_ = false;
};

}  // namespace LI2Sup
