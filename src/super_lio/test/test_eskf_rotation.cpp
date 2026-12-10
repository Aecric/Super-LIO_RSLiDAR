#include <gtest/gtest.h>

#include "lio/ESKF.h"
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

}  // namespace
}  // namespace LI2Sup
