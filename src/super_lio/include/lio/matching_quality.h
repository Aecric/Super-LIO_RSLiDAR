#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>
#include "super_lio/msg/matching_quality.hpp"

namespace LI2Sup {
void fillMatchingQuality(super_lio::msg::MatchingQuality& q,
                         Eigen::Matrix<double, 6, 6> information,
                         const std::vector<uint8_t>& mask,
                         const std::vector<float>& errors);
}  // namespace LI2Sup
