#include "lio/matching_quality.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

namespace LI2Sup {
void fillMatchingQuality(super_lio::msg::MatchingQuality& q,
                         Eigen::Matrix<double, 6, 6> information,
                         const std::vector<uint8_t>& mask,
                         const std::vector<float>& errors) {
  double sum = 0, absolute = 0, squared = 0;
  q.matched_points = 0;
  // Buffers retain their high-water size between scans.
  for (std::size_t i = 0; i < q.downsampled_points; ++i) {
    if (!mask[i]) continue;
    ++q.matched_points;
    const double e = errors[i];
    sum += e;
    absolute += std::abs(e);
    squared += e * e;
  }
  const double n = q.matched_points;
  q.match_ratio = q.downsampled_points ? n / q.downsampled_points : 0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  q.residual_mean_abs = q.residual_rmse = q.residual_std = nan;
  q.eigenvalues.fill(nan);
  q.eigenvectors.fill(nan);
  q.condition_number = nan;
  // Fixed lever arm keeps scores comparable across different scenes.
  q.rotation_scale_m = 5.0;
  if (!n) return;
  q.residual_mean_abs = absolute / n;
  q.residual_rmse = std::sqrt(squared / n);
  q.residual_std = std::sqrt(std::max(0., squared / n - (sum / n) * (sum / n)));

  if (!information.allFinite()) return;
  information /= n;
  information.topRows<3>() /= q.rotation_scale_m;
  information.leftCols<3>() /= q.rotation_scale_m;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
  if (solver.info() != Eigen::Success) return;
  for (int i = 0; i < 6; ++i) {
    q.eigenvalues[i] = std::max(0., solver.eigenvalues()[i]);
    for (int j = 0; j < 6; ++j) q.eigenvectors[6*i+j] = solver.eigenvectors()(i,j);
  }
  const double low = q.eigenvalues.front(), high = q.eigenvalues.back();
  q.condition_number = low > high * 1e-12 ? high / low : std::numeric_limits<double>::infinity();
}
}  // namespace LI2Sup
