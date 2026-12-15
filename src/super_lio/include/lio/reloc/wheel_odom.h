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
  Selection select(double end, const RelocOptions::WheelOdom& w) const {
    auto it = std::upper_bound(readings_.begin(), readings_.end(), end,
        [](double t, const WheelReading& r) { return t < r.stamp; });
    const bool future = it != readings_.end() && it->stamp - end <= w.timeout_sec;
    if (it == readings_.begin() || end - (it - 1)->stamp > w.timeout_sec)
      return {nullptr, false, future};
    const auto& sample = *--it;
    while (it->still(w) && it->child_frame_id == sample.child_frame_id) {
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

  void observe(const WheelReading& r, const RelocOptions::WheelOdom& w) {
    wheel_sample = std::max(wheel_sample, r.stamp);
    if (!r.still(w)) wheel_motion = std::max(wheel_motion, r.stamp);
  }

  bool stationarySince(double start) const {
    return start > std::max(command, wheel_motion);
  }

  bool wheelRestReady(double stamp, const RelocOptions::WheelOdom& w) const {
    // Do not count the pre-command part of a stationary sample sequence.
    return stationarySince(stamp) && (command < 0 || stamp - command >= w.still_hold_sec);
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

enum class MotionState { Unknown, Stationary, Moving };
enum class WheelMode { Skip, Standstill, Rotate, Drive };

struct MotionDecision {
  MotionState state = MotionState::Unknown;
  WheelMode mode = WheelMode::Skip;
};

class WheelFusion {
 public:
  // yaw_rate is bias corrected and expressed in the chassis frame.
  MotionDecision decide(const WheelSample& sample, const MotionTimeline& timeline,
                        double end, bool command_idle, bool imu_still, double speed,
                        double yaw_rate, double innovation, const RelocOptions& options) {
    const auto& w = options.wheel_odom;
    if (!sample.fresh || sample.still) {
      const bool idle = sample.fresh
          ? sample.confirmed && timeline.wheelRestReady(sample.stamp, w)
          : !sample.future_only && command_idle && timeline.fallbackReady(end, options);
      if (!idle || !imu_still || !std::isfinite(speed) || speed > w.still_max_speed ||
          (w.max_innovation > 0 && speed > w.max_innovation)) return {};
      return {MotionState::Stationary, WheelMode::Standstill};
    }

    if (!sample.has_extrinsic || !std::isfinite(yaw_rate) || !std::isfinite(innovation) ||
        (w.max_innovation > 0 && innovation > w.max_innovation)) return {};
    if (sample.linear_still &&
        (sample.wz * yaw_rate <= 0 || std::abs(yaw_rate) <= w.still_angular_thresh ||
         std::abs(sample.wz - yaw_rate) > w.max_yaw_error)) return {};

    // A held reading is evidence of motion, not another independent observation.
    if (sample.stamp <= last_fused_) return {MotionState::Moving, WheelMode::Skip};
    last_fused_ = sample.stamp;
    return {MotionState::Moving, sample.linear_still ? WheelMode::Rotate : WheelMode::Drive};
  }

 private:
  double last_fused_ = -1;
};

}  // namespace LI2Sup
