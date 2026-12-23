#include <gtest/gtest.h>
#include <limits>

#include "lio/ESKF.h"
#include "lio/reloc/motion_policy.h"
#include "lio/imu_pose_prediction.h"

namespace LI2Sup {
namespace {

using namespace BASIC;

constexpr int kSteps = 50000;
constexpr double kImuDt = 0.005;
constexpr scalar kYawRate = 0.032f;
constexpr scalar kYawStep = kYawRate * kImuDt;

void ExpectRotation(const M3& rotation) {
  EXPECT_NEAR(rotation.determinant(), 1.0, 2e-6);
  EXPECT_LT((rotation.transpose() * rotation - M3::Identity()).norm(), 2e-6);
  const M3 expected = Eigen::AngleAxis<scalar>(kSteps * kYawStep, V3::UnitZ()).toRotationMatrix();
  EXPECT_LT((rotation - expected).norm(), 1e-3);
}

TEST(ImuPosePrediction, ReplaysBufferedImuFromAnOlderCorrection) {
  ImuPosePrediction prediction;
  IMUData imu;
  imu.acc = V3(2, 0, 10);
  for (int step = 0; step <= 40; ++step) {
    imu.secs = 10.0 + step * 0.01;
    prediction.addImu(imu);
  }
  SysState corrected(10.105, SO3(), V3(1, 0, 0), V3(0.5, 0, 0));
  prediction.anchor(corrected, 1.0f, V3(0, 0, -10), 0.5);
  ASSERT_TRUE(prediction.estimate());
  const double dt = imu.secs - corrected.timestamp;
  EXPECT_DOUBLE_EQ(prediction.estimate()->timestamp, imu.secs);
  EXPECT_NEAR(prediction.estimate()->p.x(), 1 + 0.5 * dt + dt * dt, 1e-5);
  EXPECT_NEAR(prediction.estimate()->p.z(), 0, 1e-5);
  EXPECT_NEAR(prediction.estimate()->v.x(), 0.5 + 2 * dt, 1e-5);

  corrected.p.x() += 2;
  prediction.anchor(corrected, 1.0f, V3(0, 0, -10), 0.5);
  ASSERT_TRUE(prediction.estimate());
  EXPECT_NEAR(prediction.estimate()->p.x(), 3 + 0.5 * dt + dt * dt, 1e-5);
}

TEST(ImuPosePrediction, SuppressesOutputAcrossGapsAndBeyondHorizon) {
  ImuPosePrediction prediction;
  IMUData imu;
  imu.secs = 10.0;
  prediction.addImu(imu);
  imu.secs = 10.1;
  prediction.addImu(imu);
  prediction.anchor(SysState(10.0), 1.0f, V3::Zero(), 0.5);
  EXPECT_FALSE(prediction.estimate());

  prediction.anchor(SysState(9.0), 1.0f, V3::Zero(), 0.5);
  EXPECT_FALSE(prediction.estimate());
  prediction.anchor(SysState(10.1), 1.0f, V3::Zero(), 0.05);
  ASSERT_TRUE(prediction.estimate());
  imu.secs = 10.13;
  prediction.addImu(imu);
  ASSERT_TRUE(prediction.estimate());
  imu.secs = 10.16;
  prediction.addImu(imu);
  EXPECT_FALSE(prediction.estimate());

  prediction.clear();
  prediction.anchor(SysState(10.16), 1.0f, V3::Zero(), 0.5);
  EXPECT_FALSE(prediction.estimate());
}

TEST(EskfRotation, ScanPropagationMaintainsOrthonormality) {
  ESKF filter;
  IMUData imu;
  imu.gyr.z() = kYawRate;
  filter.SetObsTime((kSteps + 1) * kImuDt);
  imu.secs = kImuDt;
  ASSERT_FALSE(filter.Predict(imu));
  for (int step = 1; step <= kSteps; ++step) {
    imu.secs = (step + 1) * kImuDt;
    ASSERT_TRUE(filter.Predict(imu));
  }
  ExpectRotation(filter.GetDynamicState().R);
}

TEST(EskfRotation, ForwardPropagationMaintainsOrthonormality) {
  ESKF filter;
  filter.init_ = true;
  IMUData imu;
  imu.gyr.z() = kYawRate;
  DynamicState imu_state;
  DynamicState robot_state;
  ASSERT_FALSE(filter.Predict(imu, imu_state, robot_state));
  for (int step = 1; step <= kSteps; ++step) {
    imu.secs = step * kImuDt;
    ASSERT_TRUE(filter.Predict(imu, imu_state, robot_state));
  }
  ExpectRotation(imu_state.R);
}

TEST(EskfRotation, ObservationCorrectionsMaintainOrthonormality) {
  ESKF::Options options;
  options.num_iterations_ = 1;
  ESKF filter(options);
  for (int step = 0; step < kSteps; ++step) {
    filter.SetCov(ESKF::COV::Identity());
    ASSERT_TRUE(filter.UpdateObserve([](const ESKF::KFState&, M6& information, V6& residual) {
      information.setIdentity();
      residual.setZero();
      residual.z() = 2 * kYawStep;
    }));
  }
  ExpectRotation(filter.GetDynamicState().R);
}

TEST(WheelHistory, DelayedScanIgnoresFutureBrakeAndAcceptsReorderedData) {
  RelocOptions::WheelOdom w;
  WheelHistory history;
  history.add({10.10, {}, 0, 0, 0, "base_link"});
  EXPECT_TRUE(history.select(10.0, w).future_only);
  EXPECT_FALSE(history.select(10.0, w).reading);
  history.add({9.98, {}, 0.3, 0, 0, "base_link"});
  auto scan = history.select(10.0, w);
  ASSERT_TRUE(scan.reading);
  EXPECT_DOUBLE_EQ(scan.reading->vx, 0.3);
  EXPECT_FALSE(history.select(10.1, w).confirmed);
  EXPECT_FALSE(history.select(10.36, w).reading);
  history.clear();
  EXPECT_FALSE(history.select(10.1, w).reading);
}

TEST(WheelHistory, RequiresDistinctStationarySamplesWithoutGapsOrMotion) {
  RelocOptions::WheelOdom w;
  WheelHistory history;
  history.add({1, {}, 0, 0, 0, "base_link"});
  EXPECT_FALSE(history.select(1.2, w).confirmed);
  history.add({1.2, {}, 0, 0, 0, "base_link"});
  EXPECT_TRUE(history.select(1.2, w).confirmed);
  history.add({1.1, {}, 0, 0, 0.3, "base_link"});
  EXPECT_FALSE(history.select(1.2, w).confirmed);
  history.add({1.6, {}, 0, 0, 0, "base_link"});
  EXPECT_FALSE(history.select(1.6, w).confirmed);
}

class WheelFusionTest : public ::testing::Test {
 protected:
  RelocOptions options;
  MotionTimeline timeline;
  WheelFusion fusion;
  WheelSample sample;
  double end = 10;
  bool idle = true;

  MotionDecision decide(double speed = 0, bool quiet = true, double yaw = 0, double error = 0) {
    const MotionInput input{end, idle, true, quiet, speed, yaw, error};
    return fusion.decide(sample, timeline, input, options);
  }
  void stationary() {
    sample.fresh = sample.still = sample.linear_still = sample.confirmed = true;
    sample.stamp = end;
  }
};

TEST_F(WheelFusionTest, ImuVetoCannotBecomePureRotation) {
  stationary();
  EXPECT_FALSE(decide(0.01, false).apply_standstill);
  sample.still = sample.confirmed = false;
  sample.has_extrinsic = true;
  sample.wz = 0.6;
  EXPECT_EQ(decide(0.01, false, 0.6).mode, WheelMode::Rotate);
}

TEST_F(WheelFusionTest, StationaryConstraintsRespectSpeedAndInnovation) {
  stationary();
  sample.confirmed = false;
  EXPECT_FALSE(decide().apply_standstill);
  sample.confirmed = true;
  EXPECT_FALSE(decide(0.15).apply_standstill);
  EXPECT_TRUE(decide(0.01).apply_standstill);
  options.wheel_odom.max_innovation = 0.02;
  EXPECT_FALSE(decide(0.03).apply_standstill);
  options.wheel_odom.max_innovation = 0;
  EXPECT_TRUE(decide(0.03).apply_standstill);
  EXPECT_FALSE(decide(0.5).apply_standstill);
}

TEST_F(WheelFusionTest, TimeoutDoesNotBypassSpeedAndRequiresSettling) {
  timeline.wheel_sample = 10;
  end = 10.26;
  EXPECT_FALSE(decide(0.3).apply_standstill);
  EXPECT_FALSE(decide().apply_standstill);
  end = 10.5;
  EXPECT_FALSE(decide(0.3).apply_standstill);
  EXPECT_TRUE(decide().apply_standstill);
  options.wheel_odom.max_innovation = 0.02;
  EXPECT_FALSE(decide(0.03).apply_standstill);
  timeline.recordCommand(10.1);
  EXPECT_FALSE(decide().apply_standstill);
  end = 11.2;
  EXPECT_TRUE(decide().apply_standstill);
  idle = false;
  EXPECT_FALSE(decide().apply_standstill);
}

TEST_F(WheelFusionTest, StartingCommandInvalidatesOldRestAndQueuedScans) {
  stationary();
  EXPECT_TRUE(decide().apply_standstill);
  timeline.recordCommand(10.05);
  idle = false;
  EXPECT_FALSE(timeline.stationarySince(10));
  EXPECT_FALSE(decide(0.06).apply_standstill);
  sample.stamp = end = 10.1;
  sample.confirmed = false;
  EXPECT_FALSE(decide().apply_standstill);
  sample.stamp = end = 10.3;
  sample.confirmed = true;
  EXPECT_TRUE(decide().apply_standstill);
}

TEST_F(WheelFusionTest, MotionVetoSurvivesReorderingAndLaterIdleWheels) {
  stationary();
  const double window_start = 9;
  EXPECT_TRUE(timeline.stationarySince(window_start));
  timeline.observe({10.1, {}, 0.2, 0, 0, "base"}, options.wheel_odom);
  timeline.observe({9.9, {}, 0, 0, -0.3, "base"}, options.wheel_odom);
  timeline.observe({10.4, {}, 0, 0, 0, "base"}, options.wheel_odom);
  EXPECT_FALSE(timeline.stationarySince(window_start));  // initialization or async alignment
  EXPECT_FALSE(timeline.stationarySince(10));            // watchdog processing older scan
  EXPECT_FALSE(decide().apply_standstill);
  EXPECT_TRUE(timeline.stationarySince(10.3));
}

TEST_F(WheelFusionTest, RejectionIsFinalForEachTimestamp) {
  sample.fresh = sample.has_extrinsic = true;
  sample.vx = 0.8;
  sample.stamp = end;
  EXPECT_EQ(decide(0, true, 0, 0.8).mode, WheelMode::Skip);
  end += 0.2;
  const auto retry = decide(0.35, true, 0, 0.45);
  EXPECT_EQ(retry.mode, WheelMode::Skip);
  EXPECT_FALSE(retry.motion_confirmed);
  sample.stamp = end;
  EXPECT_EQ(decide(0.35, true, 0, 0.45).mode, WheelMode::Drive);
}

TEST_F(WheelFusionTest, RequireConsistentYawOnBothSidesOfLinearThreshold) {
  sample.fresh = sample.has_extrinsic = true;
  sample.wz = 1;
  for (double vx : {0., 0.008, 0.009, 0.3}) {
    sample.vx = vx;
    sample.linear_still = vx <= options.wheel_odom.still_linear_thresh;
    for (double yaw : {0., -1., 0.5, std::numeric_limits<double>::quiet_NaN()}) {
      sample.stamp = (end += 0.1);
      EXPECT_FALSE(decide(0.2, false, yaw).motion_confirmed);
      EXPECT_EQ(decide(0.2, false, 0.95).mode, WheelMode::Skip);
    }
    sample.stamp = (end += 0.1);
    EXPECT_EQ(decide(0.2, false, 0.95).mode,
              sample.linear_still ? WheelMode::Rotate : WheelMode::Drive);
    EXPECT_EQ(decide(0.2, false, 0.95).mode, WheelMode::Skip);
  }
}

TEST_F(WheelFusionTest, MissingTransformMayRecoverWithoutNewWheelData) {
  sample.fresh = true;
  sample.vx = 0.3;
  sample.stamp = end;
  const auto missing = decide(0.3);
  EXPECT_TRUE(missing.allow_translation);
  EXPECT_EQ(missing.mode, WheelMode::Skip);
  sample.has_extrinsic = true;
  EXPECT_EQ(decide(0.3).mode, WheelMode::Drive);
}

TEST_F(WheelFusionTest, RestRequiresSamplesEntirelyAfterCommand) {
  WheelHistory history;
  history.add({9.99, {}, 0, 0, 0, "base"});
  timeline.recordCommand(10);
  history.add({10.21, {}, 0, 0, 0, "base"});
  EXPECT_FALSE(history.select(10.21, options.wheel_odom, timeline.command).confirmed);
  history.add({10.41, {}, 0, 0, 0, "base"});
  EXPECT_TRUE(history.select(10.41, options.wheel_odom, timeline.command).confirmed);
}

TEST_F(WheelFusionTest, WatchdogUsesEventOrderInsteadOfArrivalOrder) {
  timeline.recordScan(true, 10);
  timeline.observe({9.9, {}, 0.3, 0, 0, "base"}, options.wheel_odom);
  EXPECT_TRUE(timeline.standing());
  timeline.observe({10.1, {}, 0.3, 0, 0, "base"}, options.wheel_odom);
  EXPECT_FALSE(timeline.standing());
  timeline.recordScan(true, 10);
  EXPECT_FALSE(timeline.standing());
  timeline.recordScan(true, 10.5);
  EXPECT_TRUE(timeline.standing());
  timeline.recordCommand(10.6);
  EXPECT_FALSE(timeline.standing());
}

TEST_F(WheelFusionTest, LateMotionAfterLastWheelSupersedesRestBeforeScanEnd) {
  timeline.recordScan(true, 10, 9.8);
  timeline.observe({9.7, {}, 0.3, 0, 0, "base"}, options.wheel_odom);
  EXPECT_TRUE(timeline.standing());
  timeline.observe({9.95, {}, 0.3, 0, 0, "base"}, options.wheel_odom);
  EXPECT_FALSE(timeline.standing());
}

TEST_F(WheelFusionTest, MovingWithoutWheelsOrTfKeepsVerificationAndMappingAvailable) {
  for (bool missing_tf : {false, true}) {
    options.wheel_odom.enable = missing_tf;
    sample.fresh = missing_tf;
    sample.vx = 0.3;
    idle = false;
    ScanMotion scans;
    scans.reset(10, NavState());
    bool check_drift = true;
    for (int i = 1; i <= 10; ++i) {
      sample.stamp = end = 10 + i * 0.1;
      timeline.recordCommand(end);
      auto action = decide(0.3);
      EXPECT_EQ(action.mode, WheelMode::Skip);
      const NavState nav(end, SO3(), V3(0.03*i, 0, 0), V3(0.3, 0, 0));
      scans.finish(action, end, nav, options);
      if (action.motion_confirmed) check_drift = false;
      EXPECT_FALSE(check_drift && nav.p.norm() > options.verify.max_still_drift);
      EXPECT_EQ(action.collect_map, i >= 2);
    }
  }
}

TEST_F(WheelFusionTest, CommandOrPoseJumpAloneCannotOpenMap) {
  ScanMotion scans;
  scans.reset(10, NavState());
  idle = false;
  for (int i = 1; i <= 5; ++i) {
    timeline.recordCommand(end = 10 + i * 0.1);
    if (i >= 3) stationary();
    auto action = decide();
    const NavState nav(end, SO3(), V3(0.2, 0, 0), V3::Zero());
    scans.finish(action, end, nav, options);
    EXPECT_FALSE(action.motion_confirmed);
    EXPECT_FALSE(action.collect_map);
    EXPECT_FALSE(action.apply_standstill);
  }
}

TEST_F(WheelFusionTest, WheelSpinWithoutPoseChangeCannotOpenMap) {
  ScanMotion scans;
  scans.reset(9.9, NavState());
  sample.fresh = sample.has_extrinsic = true;
  sample.stamp = end;
  sample.vx = 0.3;
  auto action = decide();
  scans.finish(action, end, NavState(), options);
  EXPECT_TRUE(action.motion_confirmed);
  EXPECT_FALSE(action.collect_map);
}

TEST_F(WheelFusionTest, HeldTurnMustStillAgreeWithCurrentGyro) {
  sample.fresh = sample.has_extrinsic = sample.linear_still = true;
  sample.wz = 0.5;
  sample.stamp = end;
  EXPECT_EQ(decide(0, false, 0.5).mode, WheelMode::Rotate);
  end += 0.1;
  const auto changed = decide(0, false, -0.5);
  EXPECT_FALSE(changed.motion_confirmed);
  EXPECT_EQ(changed.mode, WheelMode::Skip);
}

TEST_F(WheelFusionTest, AlternatingCorrectionsCannotConfirmTranslation) {
  idle = false;
  ScanMotion scans;
  scans.reset(10, NavState());
  for (int i = 1; i <= 4; ++i) {
    end = 10 + i * 0.1;
    timeline.recordCommand(end);
    auto action = decide(0.02);
    const NavState nav(end, SO3(), V3(i%2 ? 0.002 : 0, 0, 0), V3(i%2 ? 0.02 : -0.02, 0, 0));
    scans.finish(action, end, nav, options);
    EXPECT_FALSE(action.motion_confirmed);
    EXPECT_FALSE(action.collect_map);
  }
}

TEST_F(WheelFusionTest, SilentSourcesCannotExplainFilterDrift) {
  idle = false;  // no publisher, no command observed
  ScanMotion scans;
  scans.reset(10, NavState());
  for (int i = 1; i <= 3; ++i) {
    end = 10 + i * 0.1;
    auto action = decide(0.3);
    const NavState nav(end, SO3(), V3(i*0.03, 0, 0), V3(0.3, 0, 0));
    scans.finish(action, end, nav, options);
    EXPECT_FALSE(action.motion_confirmed);
    EXPECT_FALSE(action.collect_map);
  }
}

TEST_F(WheelFusionTest, QueuedScanUsesOnlyCommandsAtOrBeforeItsEnd) {
  timeline.recordCommand(9.9);
  timeline.recordCommand(10.1);
  EXPECT_FALSE(timeline.commandedAt(9.8, 1.0));
  EXPECT_TRUE(timeline.commandedAt(10, 1.0));
  EXPECT_FALSE(timeline.commandedAt(11.2, 1.0));
}

TEST_F(WheelFusionTest, RotationFallbackRequiresConsistentGyroDirection) {
  for (double sign : {-1., 1.}) {
    ScanMotion scans;
    scans.reset(10, NavState());
    for (int i = 1; i <= 2; ++i) {
      end = 10 + 0.1*i;
      auto action = decide(0, false);
      const NavState nav(end, SO3(Eigen::AngleAxis<scalar>(0.05*i, V3::UnitZ()).toRotationMatrix()));
      scans.finish(action, end, nav, options, V3(0,0,0.5*sign));
      EXPECT_EQ(action.motion_confirmed, sign > 0 && i == 2);
      EXPECT_EQ(action.collect_map, action.motion_confirmed);
    }
  }
}

void NoLidarObservation(const ESKF::KFState&, M6& info, V6& residual) {
  info.setZero();
  residual.setZero();
}

TEST_F(WheelFusionTest, RepeatedReadingAddsInformationOnlyOnce) {
  ESKF filter;
  filter.SetX(SysState(0, SO3(), V3::Zero(), V3::Zero()));
  filter.SetCov(ESKF::COV::Identity() * 0.0025);
  sample.fresh = sample.has_extrinsic = true;
  sample.stamp = 10;
  sample.vx = 0.4;
  for (double scan : {10., 10.1, 10.2}) {
    end = scan;
    const V3 velocity(sample.vx, 0, 0);
    const auto error = (velocity - filter.PredictBodyVelocity(SE3(), V3::Zero())).norm();
    const auto action = decide(filter.GetNavState().v.norm(), true, 0, error);
    EXPECT_TRUE(action.motion_confirmed);
    if (action.mode == WheelMode::Drive)
      filter.SetBodyVelocityObs(SE3(), velocity, V3::Zero(), V3::Constant(0.05), 0.5);
    ASSERT_TRUE(filter.UpdateObserve(NoLidarObservation));
    EXPECT_EQ(filter.lastWheelAccepted(), action.mode == WheelMode::Drive);
    EXPECT_NEAR(filter.GetNavState().v.x(), 0.2, 1e-5);
    EXPECT_NEAR(filter.GetCov()(6, 6), 0.00125, 1e-7);
  }
  sample.stamp = end = 10.21;
  EXPECT_EQ(decide().mode, WheelMode::Drive);
}

TEST(EskfBodyVelocity, RotatedChassisWithLeverArmConstrainsLateralVelocity) {
  ESKF filter;
  const M3 quarter_turn = Eigen::AngleAxis<scalar>(M_PI / 2, V3::UnitZ()).toRotationMatrix();
  const SE3 extrinsic(quarter_turn, V3(0.2, 0, 0));
  filter.SetX(SysState(0, SO3(quarter_turn), V3::Zero(), V3(-0.2, 0.15, 0.05)));
  filter.SetCov(ESKF::COV::Identity());
  filter.SetBodyVelocityObs(extrinsic, V3(0.5, 0, 0), V3(0, 0, 0.5), V3(0.05, 0.03, 0.05), 0.5);
  ASSERT_TRUE(filter.UpdateObserve([](const ESKF::KFState&, M6& info, V6& residual) {
    info = 1e5f * M6::Identity();  // well-constrained LiDAR pose
    residual.setZero();
  }));
  // Two quarter turns put forward along -world X. The lever arm contributes 0.1 m/s.
  EXPECT_LT((filter.GetSysState().v - V3(-0.4, 0, 0)).norm(), 0.001);
  const auto cov = filter.GetCov();
  ASSERT_TRUE(filter.UpdateObserve(NoLidarObservation));
  EXPECT_TRUE(filter.GetCov().isApprox(cov));  // observation consumed once
}

TEST(EskfBodyVelocity, PureRotationKeepsChassisOriginStationary) {
  ESKF filter;
  filter.SetX(SysState(0, SO3(), V3::Zero(), V3(0.1, 0.05, -0.02)));
  filter.SetCov(ESKF::COV::Identity());
  const SE3 extrinsic(SO3(), V3(0.1, 0, 0));
  const V3 omega(0, 0, 1);
  filter.SetBodyVelocityObs(extrinsic, V3::Zero(), omega, V3::Constant(0.01), 0.5);
  ASSERT_TRUE(filter.UpdateObserve(NoLidarObservation));
  const auto state = filter.GetSysState();
  EXPECT_LT((state.R.R_.transpose() * state.v + omega.cross(extrinsic.t_)).norm(), 1e-4);
}

TEST(EskfBodyVelocity, RejectsSlipWithoutAddingInformation) {
  ESKF filter;
  const V3 v(0.3, 0, 0);
  filter.SetX(SysState(0, SO3(), V3::Zero(), v));
  filter.SetCov(ESKF::COV::Identity());
  filter.SetBodyVelocityObs(SE3(), V3(5, 0, 0), V3::Zero(), V3::Constant(0.01), 0.5);
  ASSERT_TRUE(filter.UpdateObserve(NoLidarObservation));
  EXPECT_FALSE(filter.lastWheelAccepted());
  EXPECT_TRUE(filter.GetSysState().v.isApprox(v));
  EXPECT_TRUE(filter.GetCov().isIdentity());
}

TEST(EskfZupt, StandstillZeroVelocityAndAccelDampsResidualVelocityAndBias) {
  ESKF::Options options;
  options.num_iterations_ = 4;
  options.quit_eps_ = 1e-3;
  options.gyro_var_ = 0.1;
  options.acce_var_ = 0.1;
  options.bias_gyro_var_ = 1e-4;
  options.bias_acce_var_ = 1e-4;

  const V3 gravity(0.0f, 0.0f, -static_cast<scalar>(g_gravity_norm));
  // Simulate a stationary robot whose filter entered standstill with a
  // residual -0.10 m/s velocity and a 0.5 m/s^2 horizontal accel bias error.
  ESKF filter;
  filter.SetInitialConditions(options, V3::Zero(), V3(0.0f, 0.5f, 0.0f), 1.0f, gravity);
  SysState init_state(0.0, SO3(), V3::Zero(), V3(0.0f, -0.10f, 0.0f), V3::Zero(), V3(0.0f, 0.5f, 0.0f));
  filter.SetX(init_state);
  filter.SetLastObsTime(0.0);

  const V3 still_acc(0.0f, 0.0f, static_cast<scalar>(g_gravity_norm));
  double t = 0.0;
  for (int scan = 1; scan <= 24; ++scan) {
    const double scan_end = scan * 0.1;
    filter.SetObsTime(scan_end);
    for (int step = 0; step < 20; ++step) {
      t += kImuDt;
      IMUData imu;
      imu.secs = t;
      imu.acc = still_acc;
      imu.gyr = V3::Zero();
      filter.Predict(imu);
    }
    filter.SetZeroVelocityObs(0.005f);
    filter.SetZeroAccelerationObs(still_acc, 0.05f);
    filter.SetPoseObs(SO3(), V3::Zero(), static_cast<scalar>(0.2 * M_PI / 180.0), 0.01f);
    ASSERT_TRUE(filter.UpdateObserve([](const ESKF::KFState&, M6& info, V6& res) {
      info.setZero();
      res.setZero();
    }));

    if (scan == 5) {
      EXPECT_LT(filter.GetNavState().v.norm(), 0.02f);
    }
  }

  const SysState final_state = filter.GetSysState();
  const V3 residual_world_acc = final_state.R.R_ * (still_acc - final_state.ba) + filter.GetGravity();
  EXPECT_LT(final_state.v.norm(), 0.01f);
  EXPECT_LT(final_state.p.norm(), 0.005f);
  EXPECT_LT(residual_world_acc.norm(), 0.15f);
  EXPECT_LT(std::abs(final_state.ba.y()), 0.40f);
}

}  // namespace
}  // namespace LI2Sup
