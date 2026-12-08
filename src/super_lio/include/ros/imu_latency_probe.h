#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>

namespace LI2Sup {

// The independent subscriber and localization subscriber may run in either order.
class ImuLatencyProbe {
 public:
  using Clock = std::chrono::steady_clock;
  struct Arrival {
    Clock::time_point steady;
    int64_t ros_ns;
  };
  struct Sample {
    int64_t stamp_ns;
    int64_t source_ns;
    Arrival probe;
    Arrival handler;
  };

  std::optional<Sample> observe(bool independent, int64_t stamp_ns, int64_t source_ns,
                                Arrival arrival) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto key = std::make_pair(stamp_ns, source_ns);
    auto& own = independent ? probes_ : handlers_;
    auto& other = independent ? handlers_ : probes_;
    const auto found = other.find(key);
    if (found == other.end()) {
      own[key] = arrival;
      if (own.size() > 2000) own.erase(own.begin());
      return {};
    }
    Sample sample{stamp_ns, source_ns, independent ? arrival : found->second,
                  independent ? found->second : arrival};
    other.erase(found);
    return sample;
  }

 private:
  using Pending = std::map<std::pair<int64_t, int64_t>, Arrival>;
  Pending probes_, handlers_;
  std::mutex mutex_;
};
}  // namespace LI2Sup
