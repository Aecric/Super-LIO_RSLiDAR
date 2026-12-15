#pragma once

#include "common/ds.h"
#include "lio/reloc/wheel_odom.h"

namespace LI2Sup {

// Runs after scan matching, including during verification and while the map
// worker is busy. Never feed a pose correction back into this scan's ESKF.
class ScanMotion {
 public:
  void reset(double stamp, const NavState& state) {
    previous_ = state;
    previous_time_ = stamp;
    last_translation_.setZero();
    last_rotation_.setZero();
  }

  void finish(MotionDecision& decision, double end, const NavState& state,
              const RelocOptions& options, const BASIC::V3& gyro = BASIC::V3::Zero()) {
    const double dt = end - previous_time_;
    const auto& w = options.wheel_odom;
    BASIC::V3 translation = BASIC::V3::Zero(), rotation = BASIC::V3::Zero();
    if (previous_time_ >= 0 && dt > 0 && dt <= 0.5 && state.v.allFinite() &&
        state.p.allFinite() && previous_.p.allFinite() && state.v.norm() <= options.verify.max_speed &&
        previous_.R.R_.allFinite() && state.R.R_.allFinite()) {
      const BASIC::V3 delta = state.p - previous_.p;
      const double distance = delta.norm();
      const double speed = state.v.norm();
      // Require a measurable displacement along the estimated velocity.
      if (speed > w.still_linear_thresh && distance > std::max(0.001, w.still_linear_thresh * dt) &&
          aligned(delta, state.v) &&
          std::abs(distance / dt - speed) <= std::max(w.sigma_vx, speed * 0.5))
        translation = delta;

      const BASIC::V3 angle = (previous_.R.inverse() * state.R).log_vee();
      if (angle.norm() > std::max(0.001, w.still_angular_thresh * dt) &&
          gyro.allFinite() && gyro.norm() > w.still_angular_thresh && aligned(angle, gyro) &&
          (angle / dt - gyro).norm() <= w.max_yaw_error)
        rotation = angle;
    }

    // No fallback on one jump, reversing jitter, or translation followed by rotation.
    const bool displaced = !translation.isZero() || !rotation.isZero();
    if (!decision.allow_translation) translation.setZero();
    if (!decision.allow_rotation) rotation.setZero();
    if (aligned(translation, last_translation_) || aligned(rotation, last_rotation_))
      decision.motion_confirmed = true;
    decision.collect_map = decision.motion_confirmed && displaced;
    last_translation_ = translation;
    last_rotation_ = rotation;
    previous_ = state;
    previous_time_ = end;
  }

 private:
  static bool aligned(const BASIC::V3& a, const BASIC::V3& b) {
    return a.dot(b) > 0.7 * a.norm() * b.norm();
  }

  NavState previous_;
  double previous_time_ = -1;
  BASIC::V3 last_translation_ = BASIC::V3::Zero();
  BASIC::V3 last_rotation_ = BASIC::V3::Zero();
};

}  // namespace LI2Sup
