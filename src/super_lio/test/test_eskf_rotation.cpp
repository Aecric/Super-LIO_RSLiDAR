#include <gtest/gtest.h>

#include "lio/ESKF.h"
#include "lio/reloc/wheel_odom.h"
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

TEST(WheelMode, ImuVetoCannotBecomePureRotation) {
  RelocOptions::WheelOdom w;
  EXPECT_EQ(wheelMode(true, true, true, false, 0.01, w), WheelMode::Skip);
  EXPECT_EQ(wheelMode(true, false, false, false, 0.01, w), WheelMode::Rotate);
  EXPECT_EQ(wheelMode(false, false, false, false, 0.3, w), WheelMode::Drive);
}

TEST(WheelMode, StationaryConstraintsRespectSpeedAndInnovation) {
  RelocOptions::WheelOdom w;
  EXPECT_EQ(wheelMode(true, true, false, true, 0, w), WheelMode::Skip);
  EXPECT_EQ(wheelMode(true, true, true, true, 0.15, w), WheelMode::Skip);
  EXPECT_EQ(wheelMode(true, true, true, true, 0.01, w), WheelMode::Standstill);
  w.max_innovation = 0.02;
  EXPECT_EQ(wheelMode(true, true, true, true, 0.03, w), WheelMode::Skip);
  w.max_innovation = 0;
  EXPECT_EQ(wheelMode(true, true, true, true, 0.03, w), WheelMode::Standstill);
  EXPECT_EQ(wheelMode(true, true, true, true, 0.5, w), WheelMode::Skip);
}

void NoLidarObservation(const ESKF::KFState&, M6& info, V6& residual) {
  info.setZero();
  residual.setZero();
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
