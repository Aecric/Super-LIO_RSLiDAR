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

enum class WheelMode { Skip, Standstill, Rotate, Drive };

inline WheelMode wheelMode(bool linear_still, bool still, bool confirmed, bool imu_still,
                           double predicted_speed, const RelocOptions::WheelOdom& w) {
  if (!still) return linear_still ? WheelMode::Rotate : WheelMode::Drive;
  // At rest the zero-velocity innovation is the propagated IMU speed.
  if (!confirmed || !imu_still || !std::isfinite(predicted_speed) ||
      predicted_speed > w.still_max_speed ||
      (w.max_innovation > 0 && predicted_speed > w.max_innovation)) return WheelMode::Skip;
  return WheelMode::Standstill;
}

}  // namespace LI2Sup
