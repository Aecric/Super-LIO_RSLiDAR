#include <gtest/gtest.h>
#include "lio/reloc/recovery.h"

namespace LI2Sup {
namespace {
using Eigen::Matrix4d;
using Eigen::Vector3d;
using Decision = RecoveryTrack::Decision;

Matrix4d at(double x, double y, double yaw = 0) {
  Matrix4d pose = Matrix4d::Identity();
  pose.topLeftCorner<3,3>() = Eigen::AngleAxisd(yaw, Vector3d::UnitZ()).toRotationMatrix();
  pose(0,3) = x;
  pose(1,3) = y;
  return pose;
}

TEST(Recovery, BaseYawWithTiltAndTranslationRoundTrips) {
  Matrix4d imu_base = at(0.15,-0.04,M_PI_2);
  imu_base(2,3) = 0.25;
  imu_base.topLeftCorner<3,3>() = Eigen::AngleAxisd(0.38,Vector3d::UnitX()).toRotationMatrix()
      * imu_base.topLeftCorner<3,3>().eval();
  const auto base = at(12,9,-1.77);
  const Eigen::Matrix3d level = Eigen::AngleAxisd(-0.38,Vector3d::UnitX()).toRotationMatrix();
  const auto imu = manualImuPose(base,imu_base,level);
  EXPECT_TRUE((imu * imu_base).isApprox(base,1e-9));
  const auto tilted = manualImuPose(base,imu_base,Eigen::Matrix3d::Identity());
  const Matrix4d back = tilted * imu_base;
  EXPECT_NEAR(std::atan2(back(1,0),back(0,0)), -1.77, 1e-9);
  EXPECT_TRUE(back.col(3).isApprox(base.col(3)));
  EXPECT_TRUE(manualImuPose(back,imu_base,level).isApprox(tilted,1e-9));
}

TEST(Recovery, OriginConfidenceRequiresAllMetrics) {
  EXPECT_EQ(originVerifyFrames(10,true,1,.95,.90,.875,.05,.5,5),3);
  EXPECT_EQ(originVerifyFrames(10,true,1,.90,.85,.75,.065,1,10),5);
  EXPECT_EQ(originVerifyFrames(10,true,1,.95,.90,.875,.06,.5,5),5);
  EXPECT_EQ(originVerifyFrames(10,true,1,.99,.99,.70,.01,0,0),10);
  EXPECT_EQ(originVerifyFrames(10,true,1,.99,.99,1,.01,0,11),10);
  EXPECT_EQ(originVerifyFrames(10,true,1,.99,.99,1,.01,1.1,0),10);
  EXPECT_EQ(originVerifyFrames(10,true,1,.89,.99,1,.01,0,0),10);
  EXPECT_EQ(originVerifyFrames(10,true,1,.99,.84,1,.01,0,0),10);
}

TEST(Recovery, OriginVerifyHonorsRetryAndConfiguredWindow) {
  EXPECT_EQ(originVerifyFrames(10,false,1,1,1,1,0,0,0),10);
  EXPECT_EQ(originVerifyFrames(10,true,2,1,1,1,0,0,0),10);
  EXPECT_EQ(originVerifyFrames(2,true,1,1,1,1,0,0,0),2);
  EXPECT_EQ(originVerifyFrames(0,true,1,1,1,1,0,0,0),0);
}

TEST(Recovery, OriginOnlyAtStartup) {
  EXPECT_EQ(recoverySearch(false, true, false, false, true), Search::Startup);
  EXPECT_EQ(recoverySearch(true, true, true, true, true), Search::Predicted);
  EXPECT_EQ(recoverySearch(true, true, false, true, false), Search::Verified);
  EXPECT_EQ(recoverySearch(true, false, true, true, true), Search::Global);
  EXPECT_EQ(recoverySearch(true, true, false, false, true), Search::Global);
  EXPECT_EQ(recoverySearch(true, true, false, false, false), Search::Wait);
  EXPECT_EQ(recoverySearch(true, false, true, true, false), Search::Wait);
}

const RecoveryMotion rest{Vector3d::Zero(), Vector3d::Zero()};

TEST(Recovery, ReverseThenStandstillCannotReturnToOrigin) {
  RelocOptions options;
  RecoveryTrack track;
  track.seed(at(0.9,5.49,-M_PI_2), 0, options);
  RecoveryMotion reverse{Vector3d(-0.11,0,0), Vector3d::Zero()};
  for (int i=1; i<=50; ++i) track.propagate(i*0.1, reverse, options);
  for (int i=51; i<=150; ++i) track.propagate(i*0.1, rest, options);
  ASSERT_TRUE(track.prior());
  const auto& prior = *track.prior();
  EXPECT_NEAR(prior.pose(1,3), 6.04, 1e-6);
  EXPECT_NEAR(prior.radius, 0.555, 1e-6);
  EXPECT_TRUE(prior.accepts(at(0.86,5.83,-M_PI_2)));
  EXPECT_FALSE(prior.accepts(at(1.13,0.69,-M_PI_2)));
  EXPECT_FALSE(prior.accepts(at(0.9,6.04,0)));
  const auto guesses = prior.seeds(Eigen::Matrix3d::Identity());
  ASSERT_EQ(guesses.size(), 3u);
  for (const auto& guess : guesses) EXPECT_TRUE(prior.accepts(guess));
  EXPECT_FALSE(guesses[1].isApprox(guesses[2]));
}

TEST(Recovery, StationaryDriftNeverFeedsBackIntoPrediction) {
  RelocOptions options;
  RecoveryTrack track;
  track.seed(at(0,6), 0, options);
  for (int i=1; i<=12; ++i) {
    track.propagate(i*0.1, rest, options);
    auto pose = at(0,6+i*0.04);
    EXPECT_EQ(track.check(pose, Vector3d::Zero(), rest, options), Decision::Accept);
    track.observe(pose,true,true,options);
  }
  ASSERT_TRUE(track.prior());
  EXPECT_NEAR(track.prior()->pose(1,3), 6, 1e-8);
  for (int i=1; i<=3; ++i) {
    track.propagate(1.2+i*0.1, rest, options);
    EXPECT_EQ(track.check(at(0,7), Vector3d::Zero(), rest, options),
              i < 3 ? Decision::Suspect : Decision::Lost);
    track.observe(at(0,7),true,true,options);
  }
  EXPECT_FALSE(track.prior()->accepts(at(0,7)));
}

TEST(Recovery, ExpiredStationaryAnchorStillGuardsDrift) {
  RelocOptions options;
  RecoveryTrack track;
  track.seed(at(0, 6), 0, options);
  // Stay parked past max_age while scan matching drifts > 3 cm within radius.
  for (int i = 1; i <= 350; ++i) {
    const double t = i * 0.1;
    track.propagate(t, rest, options);
    const auto drifted = at(0, 6.2);
    EXPECT_EQ(track.check(drifted, Vector3d::Zero(), rest, options), Decision::Accept);
    track.observe(drifted, true, true, options);
  }
  ASSERT_TRUE(track.prior());
  EXPECT_NEAR(track.prior()->pose(1, 3), 6.0, 1e-8);
  EXPECT_FALSE(track.current(35.0, options));

  // Further drift beyond the radius still triggers LOST instead of silently re-anchoring.
  for (int i = 1; i <= options.recovery.conflict_frames; ++i) {
    track.propagate(35.0 + i * 0.1, rest, options);
    EXPECT_EQ(track.check(at(0, 6.6), Vector3d::Zero(), rest, options),
              i < options.recovery.conflict_frames ? Decision::Suspect : Decision::Lost);
    track.observe(at(0, 6.6), true, true, options);
  }
  ASSERT_TRUE(track.prior());
  EXPECT_NEAR(track.prior()->pose(1, 3), 6.0, 1e-8);

  // Independent motion after expiry invalidates the stale stationary anchor.
  const RecoveryMotion forward{Vector3d(0.2, 0, 0), Vector3d::Zero()};
  track.propagate(35.0 + (options.recovery.conflict_frames + 1) * 0.1, forward, options);
  EXPECT_FALSE(track.prior());

  // Moving without base-map refreshes still expires once max_age elapses.
  track.seed(at(0, 0), 0, options);
  for (int i = 1; i <= 301; ++i) track.propagate(i * 0.1, forward, options);
  EXPECT_FALSE(track.prior());
}

TEST(Recovery, SpeedConflictNeedsConsecutiveEvidence) {
  RelocOptions o;
  RecoveryTrack t;
  auto check = [&](double v) { return t.check(at(1,2), Vector3d(v,0,0), rest, o); };
  EXPECT_EQ(check(0.4), Decision::Suspect);
  EXPECT_EQ(check(0.0), Decision::Accept);
  EXPECT_EQ(check(0.4), Decision::Suspect);
  EXPECT_EQ(check(0.8), Decision::Suspect);
  EXPECT_EQ(check(1.2), Decision::Lost);
}

TEST(Recovery, SensorGapOrUntrustedEvidenceInvalidatesPrediction) {
  RelocOptions o;
  RecoveryTrack t;
  for (int i=0;i<10;++i) t.observe(at(0,0), i%2==0, true, o);
  EXPECT_FALSE(t.prior());
  for (int i=0;i<o.recovery.trust_frames;++i) {
    t.propagate(1+i*.1,rest,o);
    t.observe(at(0,0),true,true,o);
  }
  ASSERT_TRUE(t.prior());
  EXPECT_FALSE(t.current(100,o));
  t.propagate(1.5, std::nullopt, o);
  EXPECT_FALSE(t.prior());
  t.seed(at(0,0),2,o);
  t.propagate(2.6,rest,o);
  EXPECT_FALSE(t.prior());
  t.seed(at(0,0),3,o);
  t.propagate(2.9,rest,o);
  EXPECT_FALSE(t.prior());
}

TEST(Recovery, ChassisExtrinsicsAndGyroIncludeLeverArm) {
  RelocOptions o;
  const auto R = Eigen::AngleAxisd(M_PI_2, Vector3d::UnitX()).toRotationMatrix();
  const Vector3d lever(0.2,0,0);
  const Vector3d gyro = R * Vector3d(0,0,0.5);
  auto m = RecoveryMotion::moving(Vector3d::Zero(), 0.5, R, lever, gyro, o.wheel_odom);
  ASSERT_TRUE(m);
  RecoveryTrack track;
  Matrix4d start = Matrix4d::Identity();
  start.topLeftCorner<3,3>() = R.transpose();
  track.seed(start,0,o);
  for (int i=1; i<=20; ++i) track.propagate(0.1*i, m, o);
  ASSERT_TRUE(track.prior());
  const Eigen::Vector4d origin(0.2,0,0,1);
  EXPECT_LT((track.prior()->pose*origin - start*origin).norm(), 1e-4);
  EXPECT_NEAR(track.prior()->rotation(start), 180/M_PI, 1e-5);
  EXPECT_FALSE(RecoveryMotion::moving(Vector3d::Zero(), -0.5, R, lever, gyro, o.wheel_odom));
}
}  // namespace
}  // namespace LI2Sup
