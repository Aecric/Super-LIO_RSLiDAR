#include <gtest/gtest.h>
#include <cmath>
#include "lio/matching_quality.h"

namespace LI2Sup {
using Info = Eigen::Matrix<double, 6, 6>;

TEST(MatchingQuality, LastScanOnly) {
  super_lio::msg::MatchingQuality q;
  q.downsampled_points = 3;
  Info info = Info::Identity();
  info.diagonal() << 50, 100, 150, 8, 10, 12;
  fillMatchingQuality(q, info, {1, 0, 1, 1}, {0.25f, 2.f, -0.5f, 8.f});
  EXPECT_EQ(q.matched_points, 2u);
  EXPECT_DOUBLE_EQ(q.match_ratio, 2. / 3.);
  EXPECT_DOUBLE_EQ(q.residual_mean_abs, 0.375);
  EXPECT_DOUBLE_EQ(q.residual_rmse, std::sqrt(0.15625));
  EXPECT_DOUBLE_EQ(q.residual_std, 0.375);
  EXPECT_NEAR(q.condition_number, 6., 1e-10);
  for (int i = 0; i < 6; ++i) EXPECT_NEAR(q.eigenvalues[i], i + 1., 1e-10);
}

TEST(MatchingQuality, DegenerateAndEmpty) {
  super_lio::msg::MatchingQuality q;
  q.downsampled_points = 1;
  Info plane = Info::Zero();
  plane(5, 5) = 1;
  fillMatchingQuality(q, plane, {1}, {0.f});
  EXPECT_TRUE(std::isinf(q.condition_number));
  EXPECT_DOUBLE_EQ(q.eigenvalues[0], 0.);
  EXPECT_DOUBLE_EQ(q.eigenvalues[5], 1.);
  fillMatchingQuality(q, Info::Zero(), {0}, {0.f});
  EXPECT_EQ(q.matched_points, 0u);
  EXPECT_TRUE(std::isnan(q.residual_rmse));
  EXPECT_TRUE(std::isnan(q.eigenvalues[5]));
  q.downsampled_points = 0;
  fillMatchingQuality(q, Info::Zero(), {}, {});
  EXPECT_DOUBLE_EQ(q.match_ratio, 0.);
}
}  // namespace LI2Sup
