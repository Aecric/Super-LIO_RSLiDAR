#include <gtest/gtest.h>

#include "lio/ESKF.h"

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
