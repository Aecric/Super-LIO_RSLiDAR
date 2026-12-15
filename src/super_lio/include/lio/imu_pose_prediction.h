#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <iterator>
#include <optional>

#include "common/ds.h"

namespace LI2Sup {

// Diagnostic propagation in the map frame. Owns its history and never writes
// to the scan filter. All methods run on the localization executor.
class ImuPosePrediction {
 public:
  static constexpr double kMaxImuStep = 0.05;
  static constexpr double kHistorySeconds = 1.0;

  void clear() {
    samples_.clear();
    estimate_.reset();
  }

  void addImu(const IMUData& imu) {
    if (!std::isfinite(imu.secs) || !imu.acc.allFinite() || !imu.gyr.allFinite()) {
      clear();
      return;
    }
    if (!samples_.empty() && imu.secs <= samples_.back().secs) return;
    if (estimate_ && !samples_.empty()) integrate(samples_.back(), imu);
    samples_.push_back(imu);
    // Keep one sample before the history boundary to interpolate the anchor.
    while (samples_.size() > 2 && samples_[1].secs < imu.secs - kHistorySeconds) {
      samples_.pop_front();
    }
    while (samples_.size() > 2000) samples_.pop_front();
  }

  void anchor(const SysState& corrected, float acceleration_scale,
              const BASIC::V3& gravity, double max_horizon) {
    estimate_.reset();
    max_horizon_ = max_horizon;
    anchor_time_ = corrected.timestamp;
    if (samples_.empty() || !std::isfinite(anchor_time_) || anchor_time_ < 0 ||
        samples_.back().secs - anchor_time_ > max_horizon_ ||
        !corrected.R.R_.allFinite() || !corrected.p.allFinite() ||
        !corrected.v.allFinite() || !gravity.allFinite() ||
        !corrected.ba.allFinite() || !corrected.bg.allFinite() ||
        !std::isfinite(acceleration_scale) || acceleration_scale <= 0) return;

    auto next = std::upper_bound(samples_.begin(), samples_.end(), anchor_time_,
        [](double stamp, const IMUData& sample) { return stamp < sample.secs; });
    if (next == samples_.begin() || anchor_time_ > std::prev(next)->secs + kMaxImuStep) return;

    scale_ = acceleration_scale;
    gravity_ = gravity;
    acc_bias_ = corrected.ba;
    gyro_bias_ = corrected.bg;
    estimate_.emplace(anchor_time_, corrected.R, corrected.p, corrected.v);
    for (; next != samples_.end() && estimate_; ++next) integrate(*std::prev(next), *next);
  }

  const std::optional<NavState>& estimate() const { return estimate_; }
  double anchorTime() const { return anchor_time_; }

 private:
  void integrate(const IMUData& left, const IMUData& right) {
    auto& pose = *estimate_;
    const double dt = right.secs - pose.timestamp;
    const double interval = right.secs - left.secs;
    if (dt <= 0 || interval <= 0 || interval > kMaxImuStep || dt > kMaxImuStep ||
        right.secs - anchor_time_ > max_horizon_) {
      estimate_.reset();
      return;
    }

    const double start = std::clamp((pose.timestamp - left.secs) / interval, 0.0, 1.0);
    const auto weight = static_cast<BASIC::scalar>(0.5 * (1.0 + start));
    const BASIC::V3 acc = scale_ * (left.acc + weight * (right.acc - left.acc)) - acc_bias_;
    const BASIC::V3 gyro = left.gyr + weight * (right.gyr - left.gyr) - gyro_bias_;
    const BASIC::SO3 half_rotation = pose.R * BASIC::SO3::Exp(gyro, dt * 0.5);
    const BASIC::V3 acceleration = half_rotation.R_ * acc + gravity_;
    pose.p += pose.v * dt + 0.5 * acceleration * dt * dt;
    pose.v += acceleration * dt;
    const BASIC::Quat rotation((pose.R * BASIC::SO3::Exp(gyro, dt)).R_);
    pose.R = BASIC::SO3(rotation.normalized().toRotationMatrix());
    pose.timestamp = right.secs;
    if (!pose.R.R_.allFinite() || !pose.p.allFinite() || !pose.v.allFinite()) estimate_.reset();
  }

  std::deque<IMUData> samples_;
  std::optional<NavState> estimate_;
  double max_horizon_ = 0.5;
  double anchor_time_ = -1;
  float scale_ = 1;
  BASIC::V3 gravity_ = BASIC::V3::Zero();
  BASIC::V3 acc_bias_ = BASIC::V3::Zero();
  BASIC::V3 gyro_bias_ = BASIC::V3::Zero();
};

}  // namespace LI2Sup
