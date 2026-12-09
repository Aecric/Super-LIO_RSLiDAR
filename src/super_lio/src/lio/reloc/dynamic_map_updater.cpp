#include "lio/reloc/dynamic_map_updater.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <glog/logging.h>
#include <Eigen/Eigenvalues>
#include <pcl/common/io.h>
#include <pcl/filters/filter.h>
#include <pcl/io/pcd_io.h>

#include "lio/params.h"

namespace LI2Sup {

namespace fs = std::filesystem;
using BASIC::CloudPtr;
using BASIC::PointCloudType;
using BASIC::PointType;
using BASIC::SE3;
using BASIC::V3;
using BASIC::VV3;
using BASIC::scalar;

namespace {

constexpr std::size_t kMaxFineSamplesPerVoxel = 8;
constexpr float kFineSampleRes = 0.10f;
constexpr float kFineSampleInvRes = 1.0f / kFineSampleRes;

fs::path patchDirPath(const std::string& map_dir) {
  return fs::path(map_dir) / "patch";
}

fs::path originPcdPath(const std::string& map_dir, const std::string& map_name) {
  const fs::path p(map_name);
  const std::string stem = p.stem().string().empty() ? "global" : p.stem().string();
  const std::string ext = p.extension().string().empty() ? ".pcd" : p.extension().string();
  return patchDirPath(map_dir) / (stem + ".origin" + ext);
}

fs::path patchStatePath(const std::string& map_dir, const std::string& map_name) {
  const fs::path p(map_name);
  const std::string stem = p.stem().string().empty() ? "global" : p.stem().string();
  return patchDirPath(map_dir) / (stem + ".patch.bin");
}

// The PCD rename publishes both files. Until then the previous PCD still
// selects its own patch, including on a process restart between renames.
enum class PatchSlot { legacy, a, b };
constexpr char kSlotA[] = "# Super-LIO patch A";
constexpr char kSlotB[] = "# Super-LIO patch B";

bool readPatchSlot(const fs::path& pcd, PatchSlot& slot) {
  std::ifstream input(pcd, std::ios::binary);
  std::string line;
  if (!std::getline(input, line)) return false;
  line.erase(line.find_last_not_of(" \r") + 1);
  if (line == kSlotA) slot = PatchSlot::a;
  else if (line == kSlotB) slot = PatchSlot::b;
  else slot = PatchSlot::legacy;
  return true;
}

fs::path selectedPatchPath(const std::string& dir, const std::string& name, PatchSlot slot) {
  auto path = patchStatePath(dir, name);
  if (slot == PatchSlot::a) path += ".a";
  if (slot == PatchSlot::b) path += ".b";
  return path;
}

Eigen::Vector3i toFineSampleKey(const V3& pt) {
  return (pt * kFineSampleInvRes).array().floor().cast<int>();
}

std::uint64_t fnv1aUpdate(std::uint64_t h, const void* data, std::size_t len) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < len; ++i) {
    h ^= static_cast<std::uint64_t>(bytes[i]);
    h *= 1099511628211ull;
  }
  return h;
}

std::uint64_t computeCloudFingerprint(const PointCloudType& cloud) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  const std::uint64_t count = cloud.points.size();
  h = fnv1aUpdate(h, &count, sizeof(count));
  for (const auto& pt : cloud.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
    h = fnv1aUpdate(h, &pt.x, sizeof(float));
    h = fnv1aUpdate(h, &pt.y, sizeof(float));
    h = fnv1aUpdate(h, &pt.z, sizeof(float));
  }
  return h;
}

struct RayBucketKey {
  int az = 0;
  int el = 0;
  int depth_band = 0;
  bool operator==(const RayBucketKey& o) const noexcept {
    return az == o.az && el == o.el && depth_band == o.depth_band;
  }
};

struct RayBucketHash {
  std::size_t operator()(const RayBucketKey& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(static_cast<uint32_t>(k.az)) * 73856093u;
    h ^= static_cast<std::size_t>(static_cast<uint32_t>(k.el)) * 19349663u;
    h ^= static_cast<std::size_t>(static_cast<uint32_t>(k.depth_band)) * 83492791u;
    return h;
  }
};

class ScopedFd {
public:
  explicit ScopedFd(int fd) : fd_(fd) {}
  ~ScopedFd() { if (fd_ >= 0) ::close(fd_); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  int get() const { return fd_; }

private:
  int fd_;
};

int acquireMapWriterLock(const fs::path& map_dir) {
  const auto lock_path = map_dir / ".super-lio-map.lock";
  const int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0666);
  if (fd < 0) {
    PLOG(WARNING) << " ---> [MapUpdate] cannot open map writer lock " << lock_path;
    return -1;
  }
  if (::flock(fd, LOCK_EX | LOCK_NB) == 0) return fd;
  PLOG(WARNING) << " ---> [MapUpdate] cannot acquire map writer lock " << lock_path;
  ::close(fd);
  return -1;
}

bool syncPath(const fs::path& path, int flags = 0) {
  const ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | flags));
  if (fd.get() >= 0) {
    int result;
    do {
      result = ::fsync(fd.get());
    } while (result < 0 && errno == EINTR);
    if (result == 0) return true;
  }
  PLOG(ERROR) << " ---> [MapUpdate] cannot sync " << path;
  return false;
}

class TemporaryFile {
public:
  explicit TemporaryFile(const fs::path& target) {
    auto name = (target.parent_path() / ("." + target.filename().string() + ".tmp.XXXXXX")).string();
    const ScopedFd fd(::mkstemp(name.data()));
    if (fd.get() >= 0) path = std::move(name);
  }
  ~TemporaryFile() {
    if (path.empty()) return;
    std::error_code ec;
    fs::remove(path, ec);
  }
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;

  fs::path path;
};

bool replaceFileAtomic(const fs::path& tmp, const fs::path& dst, bool* renamed = nullptr) {
  if (!syncPath(tmp)) return false;
  std::error_code ec;
  fs::rename(tmp, dst, ec);
  if (ec) {
    LOG(ERROR) << " ---> [MapUpdate] cannot rename " << tmp << " to " << dst << ": " << ec.message();
    return false;
  }
  if (renamed) *renamed = true;
  const bool destination_synced = syncPath(dst.parent_path(), O_DIRECTORY);
  if (tmp.parent_path() == dst.parent_path()) return destination_synced;
  const bool source_synced = syncPath(tmp.parent_path(), O_DIRECTORY);
  return destination_synced && source_synced;
}

bool copyFileAtomic(const fs::path& src, const fs::path& dst) {
  std::error_code ec;
  const TemporaryFile stage(dst);
  if (stage.path.empty()) return false;
  fs::copy_file(src, stage.path, fs::copy_options::overwrite_existing, ec);
  return !ec && replaceFileAtomic(stage.path, dst);
}

bool writeSentinelFile(const fs::path& path) {
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs.is_open()) return false;
  ofs << "absent\n";
  ofs.close();
  return ofs.good() && syncPath(path);
}

void mergeFineSample(VV3& samples, const V3& pt) {
  const Eigen::Vector3i qk = (pt * kFineSampleInvRes).array().floor().cast<int>();
  for (auto& existing : samples) {
    const Eigen::Vector3i ek = (existing * kFineSampleInvRes).array().floor().cast<int>();
    if (ek == qk) {
      existing = scalar(0.5) * (existing + pt);
      return;
    }
  }
  if (samples.size() < kMaxFineSamplesPerVoxel) {
    samples.push_back(pt);
  }
}

std::string trimString(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return {};
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

enum class FileLoadStatus { kOk, kIoError, kFormatError };

struct MapYamlMeta {
  double resolution = 0.05;
  double origin_x = 0.0;
  double origin_y = 0.0;
  double origin_yaw = 0.0;
  int negate = 0;
  bool valid = false;
};

FileLoadStatus parseMapYaml(const fs::path& yaml_path, MapYamlMeta& meta) {
  std::ifstream ifs(yaml_path);
  if (!ifs.is_open()) return FileLoadStatus::kIoError;

  bool has_res = false;
  bool in_origin_list = false;
  std::vector<double> origin_vals;

  std::string raw_line;
  while (std::getline(ifs, raw_line)) {
    const auto hash_pos = raw_line.find('#');
    const std::string line = trimString(
        hash_pos == std::string::npos ? raw_line : raw_line.substr(0, hash_pos));
    if (line.empty()) continue;

    if (in_origin_list) {
      if (line[0] == '-') {
        const std::string num_str = trimString(line.substr(1));
        try {
          origin_vals.push_back(std::stod(num_str));
        } catch (...) {
          return FileLoadStatus::kFormatError;
        }
        if (origin_vals.size() >= 3) in_origin_list = false;
        continue;
      }
      in_origin_list = false;
    }

    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = trimString(line.substr(0, colon));
    const std::string val = trimString(line.substr(colon + 1));

    if (key == "resolution") {
      try {
        meta.resolution = std::stod(val);
        has_res = meta.resolution > 1e-6;
      } catch (...) {
        return FileLoadStatus::kFormatError;
      }
    } else if (key == "negate") {
      try {
        meta.negate = std::stoi(val);
      } catch (...) {
      }
    } else if (key == "origin") {
      origin_vals.clear();
      if (val.empty()) {
        in_origin_list = true;
      } else if (val.front() == '[') {
        const auto close = val.find(']');
        const std::string inner = val.substr(1, close == std::string::npos ? std::string::npos : close - 1);
        std::stringstream ss(inner);
        std::string item;
        while (std::getline(ss, item, ',')) {
          const std::string t = trimString(item);
          if (!t.empty()) {
            try {
              origin_vals.push_back(std::stod(t));
            } catch (...) {
              return FileLoadStatus::kFormatError;
            }
          }
        }
      }
    }
  }

  if (ifs.bad()) return FileLoadStatus::kIoError;
  if (!has_res || !std::isfinite(meta.resolution) || origin_vals.size() < 2) {
    return FileLoadStatus::kFormatError;
  }
  meta.origin_x = origin_vals[0];
  meta.origin_y = origin_vals[1];
  meta.origin_yaw = origin_vals.size() >= 3 ? origin_vals[2] : 0.0;
  if (!std::isfinite(meta.origin_x) || !std::isfinite(meta.origin_y) || !std::isfinite(meta.origin_yaw)) {
    return FileLoadStatus::kFormatError;
  }
  meta.valid = true;
  return FileLoadStatus::kOk;
}

bool readNextPgmToken(std::istream& is, std::string& token) {
  token.clear();
  char ch = 0;
  while (is.get(ch)) {
    if (ch == '#') {
      std::string dummy;
      std::getline(is, dummy);
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(ch))) {
      token.push_back(ch);
      break;
    }
  }
  if (token.empty()) return false;
  while (is.peek() != EOF) {
    const int next = is.peek();
    if (next == '#' || std::isspace(static_cast<unsigned char>(next))) break;
    token.push_back(static_cast<char>(is.get()));
  }
  return true;
}

struct PgmImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

FileLoadStatus readPgmFile(const fs::path& pgm_path, PgmImage& img) {
  std::ifstream ifs(pgm_path, std::ios::binary);
  if (!ifs.is_open()) return FileLoadStatus::kIoError;

  std::string magic, w_str, h_str, max_str;
  if (!readNextPgmToken(ifs, magic) || !readNextPgmToken(ifs, w_str) ||
      !readNextPgmToken(ifs, h_str) || !readNextPgmToken(ifs, max_str)) {
    return ifs.bad() ? FileLoadStatus::kIoError : FileLoadStatus::kFormatError;
  }
  int w = 0, h = 0, maxval = 0;
  try {
    w = std::stoi(w_str);
    h = std::stoi(h_str);
    maxval = std::stoi(max_str);
  } catch (...) {
    return FileLoadStatus::kFormatError;
  }
  if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) return FileLoadStatus::kFormatError;

  const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  img.width = w;
  img.height = h;
  img.pixels.resize(total);

  if (magic == "P5") {
    // Exactly one whitespace byte separates maxval from raw binary raster.
    char sep = 0;
    if (!ifs.get(sep)) {
      return ifs.bad() ? FileLoadStatus::kIoError : FileLoadStatus::kFormatError;
    }
    ifs.read(reinterpret_cast<char*>(img.pixels.data()), static_cast<std::streamsize>(total));
    if (ifs.bad()) return FileLoadStatus::kIoError;
    return static_cast<std::size_t>(ifs.gcount()) == total ? FileLoadStatus::kOk
                                                           : FileLoadStatus::kFormatError;
  }
  if (magic == "P2") {
    std::string tok;
    for (std::size_t i = 0; i < total; ++i) {
      if (!readNextPgmToken(ifs, tok)) {
        return ifs.bad() ? FileLoadStatus::kIoError : FileLoadStatus::kFormatError;
      }
      try {
        img.pixels[i] = static_cast<uint8_t>(std::clamp(std::stoi(tok), 0, 255));
      } catch (...) {
        return FileLoadStatus::kFormatError;
      }
    }
    return ifs.bad() ? FileLoadStatus::kIoError : FileLoadStatus::kOk;
  }
  return FileLoadStatus::kFormatError;
}

bool writePgmAtomic(const fs::path& tmp_dir, const fs::path& dst_path, const PgmImage& img) {
  std::error_code ec;
  fs::create_directories(tmp_dir, ec);
  if (ec) return false;
  const fs::path tmp = tmp_dir / ".map.pgm.tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << "P5\n" << img.width << " " << img.height << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(img.pixels.data()),
              static_cast<std::streamsize>(img.pixels.size()));
    ofs.close();
    if (!ofs.good()) {
      std::error_code rm_ec;
      fs::remove(tmp, rm_ec);
      return false;
    }
  }
  return replaceFileAtomic(tmp, dst_path);
}

bool writeMapYamlAtomic(const fs::path& tmp_dir, const fs::path& yaml_path,
                        double resolution, double origin_x, double origin_y) {
  std::error_code ec;
  fs::create_directories(tmp_dir, ec);
  if (ec) return false;
  const fs::path tmp = tmp_dir / ".map.yaml.tmp";
  {
    std::ofstream ofs(tmp, std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs << std::fixed << std::setprecision(6);
    ofs << "image: map.pgm\n";
    ofs << "mode: trinary\n";
    ofs << "resolution: " << resolution << "\n";
    ofs << "origin: [" << origin_x << ", " << origin_y << ", 0]\n";
    ofs << "negate: 0\n";
    ofs << "occupied_thresh: 0.65\n";
    ofs << "free_thresh: 0.25\n";
    ofs.close();
    if (!ofs.good()) {
      std::error_code rm_ec;
      fs::remove(tmp, rm_ec);
      return false;
    }
  }
  return replaceFileAtomic(tmp, yaml_path);
}

}  // namespace

float DynamicMapUpdater::GroundGrid::query(float x, float y) const {
  const Eigen::Vector2i key(static_cast<int>(std::floor(x * inv_resolution)),
                            static_cast<int>(std::floor(y * inv_resolution)));
  auto it = cells.find(key);
  if (it != cells.end()) return it->second;

  // Fallback: inverse-distance-weighted lookup in a small local neighborhood.
  float w_sum = 0.0f;
  float z_sum = 0.0f;
  for (int dx = -3; dx <= 3; ++dx) {
    for (int dy = -3; dy <= 3; ++dy) {
      if (dx == 0 && dy == 0) continue;
      auto nit = cells.find(Eigen::Vector2i(key.x() + dx, key.y() + dy));
      if (nit == cells.end()) continue;
      const float d2 = static_cast<float>(dx * dx + dy * dy);
      const float w = 1.0f / d2;
      w_sum += w;
      z_sum += w * nit->second;
    }
  }
  return w_sum > 0.0f ? (z_sum / w_sum) : global_ground_z;
}

DynamicMapUpdater::DynamicMapUpdater(std::string map_dir, std::string map_name,
                                     const RelocOptions& options)
    : map_dir_(std::move(map_dir)), map_name_(std::move(map_name)), options_(options) {
  sub_resolution_ = 0.5f * g_ivox_resolution;
  if (sub_resolution_ <= 1e-4f) sub_resolution_ = 0.25f;
  sub_inv_resolution_ = 1.0f / sub_resolution_;
  if (options_.map_update.enable) writer_lock_fd_ = acquireMapWriterLock(map_dir_);
}

DynamicMapUpdater::~DynamicMapUpdater() {
  joinCommitThread();
  if (writer_lock_fd_ >= 0) ::close(writer_lock_fd_);
}

void DynamicMapUpdater::joinCommitThread() {
  if (commit_thread_.joinable()) {
    commit_thread_.join();
  }
  commit_running_.store(false);
}

void DynamicMapUpdater::setBaseMap(const CloudPtr& base_map) {
  base_map_.reset(new PointCloudType());
  if (base_map) {
    *base_map_ = *base_map;
  }

  l0_centroids_.clear();
  l0_fine_samples_.clear();
  l0_protected_keys_.clear();
  l0_noise_filtered_keys_.clear();
  base_fingerprint_ = 0;
  if (!base_map_ || base_map_->empty()) return;

  base_fingerprint_ = computeCloudFingerprint(*base_map_);

  struct Accum {
    V3 sum = V3::Zero();
    int count = 0;
    std::unordered_map<FineKey, std::pair<V3, int>, FineKeyHash> fine_bins;
  };
  std::unordered_map<FineKey, Accum, FineKeyHash> acc;
  acc.reserve(base_map_->size() / 2 + 16);
  for (const auto& pt : *base_map_) {
    const V3 v(pt.x, pt.y, pt.z);
    if (!v.allFinite()) continue;
    const FineKey fk = (v * sub_inv_resolution_).array().floor().cast<int>();
    auto& a = acc[fk];
    a.sum += v;
    a.count += 1;
    const FineKey sk = toFineSampleKey(v);
    auto& fb = a.fine_bins.try_emplace(sk, V3::Zero(), 0).first->second;
    fb.first += v;
    fb.second += 1;
  }
  l0_centroids_.reserve(acc.size());
  l0_fine_samples_.reserve(acc.size());
  for (const auto& [fk, a] : acc) {
    l0_centroids_.emplace(fk, a.sum / static_cast<scalar>(a.count));
    std::vector<L0FineSample> samples;
    samples.reserve(a.fine_bins.size());
    for (const auto& [sk, sc] : a.fine_bins) {
      samples.push_back(L0FineSample{sk, sc.first / static_cast<scalar>(sc.second), sc.second});
    }
    l0_fine_samples_.emplace(fk, std::move(samples));
  }

  buildGroundGrid(*base_map_);

  // Lock any L0 sub-voxel that holds at least one ground / upper-wall sample. OctVox keeps a
  // single representative per sub-voxel, so a mixed cell (floor + obstacle return within
  // 0.25 m) can expose the obstacle centroid; carving by that representative would otherwise
  // delete the floor samples too when the persistent map drops every base point of the key.
  l0_protected_keys_.clear();
  const float obs_z_min = static_cast<float>(options_.map_update.obs_z_min);
  const float obs_z_max = static_cast<float>(options_.map_update.obs_z_max);
  for (const auto& pt : base_map_->points) {
    const V3 v(pt.x, pt.y, pt.z);
    if (!v.allFinite()) continue;
    const float h = static_cast<float>(v.z()) - estimateGroundZ(static_cast<float>(v.x()),
                                                               static_cast<float>(v.y()));
    if (h < obs_z_min || h > obs_z_max) {
      l0_protected_keys_.insert((v * sub_inv_resolution_).array().floor().cast<int>());
    }
  }

  detectInitialL0FloatingNoise();

  LOG(INFO) << " ---> [MapUpdate] L0 base sub-voxels=" << l0_centroids_.size()
            << ", locked=" << l0_protected_keys_.size()
            << ", l0_floating_pruned=" << l0_noise_filtered_keys_.size()
            << ", adaptive global floor z=" << ground_grid_.global_ground_z
            << " m (cells=" << ground_grid_.cells.size() << ")";
}

void DynamicMapUpdater::detectInitialL0FloatingNoise() {
  l0_noise_filtered_keys_.clear();
  if (!options_.map_update.clean_l0_floating_noise || !base_map_ || base_map_->size() < 50) {
    return;
  }

  const float min_h = std::max(0.35f, static_cast<float>(options_.map_update.obs_z_min) + 0.20f);
  const float max_h = static_cast<float>(options_.map_update.obs_z_max) - 0.15f;
  if (min_h >= max_h) return;

  std::unordered_set<FineKey, FineKeyHash> visited;
  visited.reserve(l0_centroids_.size());
  std::queue<FineKey> q;
  std::vector<FineKey> comp;

  for (const auto& [seed, seed_pt] : l0_centroids_) {
    if (l0_protected_keys_.count(seed) || !visited.insert(seed).second) continue;
    comp.clear();
    bool touches_protected_or_large = false;
    int total_raw_pts = 0;

    q.push(seed);
    while (!q.empty()) {
      const FineKey cur = q.front();
      q.pop();
      comp.push_back(cur);
      if (comp.size() > 2) touches_protected_or_large = true;

      if (auto fit = l0_fine_samples_.find(cur); fit != l0_fine_samples_.end()) {
        for (const auto& s : fit->second) total_raw_pts += s.count;
      }

      const auto cit = l0_centroids_.find(cur);
      if (cit != l0_centroids_.end()) {
        const float h = static_cast<float>(cit->second.z()) -
                        estimateGroundZ(static_cast<float>(cit->second.x()),
                                        static_cast<float>(cit->second.y()));
        if (h < min_h || h > max_h) touches_protected_or_large = true;
      }

      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const FineKey nb(cur.x() + dx, cur.y() + dy, cur.z() + dz);
            if (l0_protected_keys_.count(nb)) {
              touches_protected_or_large = true;
              continue;
            }
            if (l0_centroids_.count(nb) && visited.insert(nb).second) {
              q.push(nb);
            }
          }
        }
      }
    }

    if (!touches_protected_or_large && comp.size() <= 2 && total_raw_pts <= 6) {
      for (const auto& fk : comp) {
        l0_noise_filtered_keys_.insert(fk);
      }
    }
  }
}

bool DynamicMapUpdater::recomputeSurvivingL0Centroid(const FineKey& fk, V3& out_centroid) const {
  if (removed_subvoxels_.count(fk) || l0_noise_filtered_keys_.count(fk)) return false;
  auto it = l0_fine_samples_.find(fk);
  if (it == l0_fine_samples_.end() || it->second.empty()) return false;
  V3 weighted_sum = V3::Zero();
  int total_cnt = 0;
  for (const auto& s : it->second) {
    if (removed_l0_fine_keys_.count({fk, s.sample_key})) continue;
    weighted_sum += s.centroid * static_cast<scalar>(s.count);
    total_cnt += s.count;
  }
  if (total_cnt <= 0) return false;
  out_centroid = weighted_sum / static_cast<scalar>(total_cnt);
  return true;
}

void DynamicMapUpdater::buildGroundGrid(const PointCloudType& cloud) {
  ground_grid_ = GroundGrid{};
  const float res = static_cast<float>(std::max(0.5, options_.map_update.ground_grid_res));
  ground_grid_.resolution = res;
  ground_grid_.inv_resolution = 1.0f / res;

  if (cloud.empty()) return;

  std::unordered_map<Eigen::Vector2i, std::vector<float>, Grid2DHash> cell_zs;
  for (const auto& pt : cloud.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
    const Eigen::Vector2i key(static_cast<int>(std::floor(pt.x * ground_grid_.inv_resolution)),
                              static_cast<int>(std::floor(pt.y * ground_grid_.inv_resolution)));
    cell_zs[key].push_back(pt.z);
  }
  if (cell_zs.empty()) return;

  // Step 1: Extract the lowest supported horizontal surface band in each XY cell,
  // filtering out isolated underground multipath outliers.
  struct CellCandidate {
    float z = 0.0f;
    int support = 0;
  };
  std::unordered_map<Eigen::Vector2i, CellCandidate, Grid2DHash> candidates;
  candidates.reserve(cell_zs.size());

  constexpr float kBandThickness = 0.12f;
  float min_cand_z = std::numeric_limits<float>::max();
  float max_cand_z = std::numeric_limits<float>::lowest();

  for (auto& [key, zs] : cell_zs) {
    if (zs.size() < 3) continue;
    std::sort(zs.begin(), zs.end());
    const int min_support = zs.size() >= 12 ? 4 : 2;
    std::size_t chosen_start = zs.size();
    std::size_t chosen_end = zs.size();
    for (std::size_t i = 0; i < zs.size(); ++i) {
      std::size_t j = i;
      while (j < zs.size() && (zs[j] - zs[i]) <= kBandThickness) ++j;
      if (static_cast<int>(j - i) >= min_support) {
        chosen_start = i;
        chosen_end = j;
        break;
      }
    }
    if (chosen_start == zs.size()) continue;
    const std::size_t mid = chosen_start + (chosen_end - chosen_start) / 2;
    const float z_med = zs[mid];
    candidates[key] = CellCandidate{z_med, static_cast<int>(chosen_end - chosen_start)};
    min_cand_z = std::min(min_cand_z, z_med);
    max_cand_z = std::max(max_cand_z, z_med);
  }

  if (candidates.empty()) {
    std::vector<float> all_z;
    all_z.reserve(cloud.size());
    for (const auto& pt : cloud.points) {
      if (std::isfinite(pt.z)) all_z.push_back(pt.z);
    }
    if (!all_z.empty()) {
      const std::size_t idx = all_z.size() / 10;
      std::nth_element(all_z.begin(), all_z.begin() + idx, all_z.end());
      ground_grid_.global_ground_z = all_z[idx];
    }
    return;
  }

  // Step 2: Weighted 0.15 m histogram over cell low-Z candidates to locate the
  // dominant true floor level (handles negative z such as -0.3 m or -1.8 m).
  constexpr float kHistBin = 0.15f;
  std::unordered_map<int, double> hist;
  for (const auto& [key, cand] : candidates) {
    const int bin = static_cast<int>(std::floor(cand.z / kHistBin));
    const double w = std::min(cand.support, 30);
    hist[bin] += w;
    // Smooth into immediate neighbors so boundary splits don't bias the mode.
    hist[bin - 1] += 0.35 * w;
    hist[bin + 1] += 0.35 * w;
  }
  int best_bin = 0;
  double best_weight = -1.0;
  for (const auto& [bin, w] : hist) {
    // Tie-break slightly toward lower bins when two flat levels have comparable area.
    if (w > best_weight || (std::abs(w - best_weight) < 1e-6 && bin < best_bin)) {
      best_weight = w;
      best_bin = bin;
    }
  }
  const float mode_center = (static_cast<float>(best_bin) + 0.5f) * kHistBin;
  double mode_sum = 0.0;
  double mode_w = 0.0;
  for (const auto& [key, cand] : candidates) {
    if (std::abs(cand.z - mode_center) <= 0.25f) {
      const double w = std::min(cand.support, 30);
      mode_sum += w * cand.z;
      mode_w += w;
    }
  }
  ground_grid_.global_ground_z = mode_w > 0.0 ? static_cast<float>(mode_sum / mode_w) : mode_center;

  // Step 3: Seed confirmed floor cells near the global floor mode, then grow across
  // sloped ramps via bounded-gradient BFS (rejects tabletops / parked vehicle roofs).
  const float max_var = static_cast<float>(std::max(0.3, options_.map_update.max_floor_variation));
  const float max_step = std::max(0.22f, 0.18f * res);  // ~18% max slope per cell

  std::unordered_map<Eigen::Vector2i, float, Grid2DHash> confirmed;
  std::queue<Eigen::Vector2i> bfs;
  for (const auto& [key, cand] : candidates) {
    if (std::abs(cand.z - ground_grid_.global_ground_z) <= 0.30f) {
      confirmed[key] = cand.z;
      bfs.push(key);
    }
  }

  while (!bfs.empty()) {
    const Eigen::Vector2i cur = bfs.front();
    bfs.pop();
    const float cur_z = confirmed[cur];
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        if (dx == 0 && dy == 0) continue;
        const Eigen::Vector2i nb(cur.x() + dx, cur.y() + dy);
        if (confirmed.count(nb)) continue;
        auto cit = candidates.find(nb);
        if (cit == candidates.end()) continue;
        const float step_limit = (dx != 0 && dy != 0) ? (1.414f * max_step) : max_step;
        if (std::abs(cit->second.z - cur_z) <= step_limit &&
            std::abs(cit->second.z - ground_grid_.global_ground_z) <= max_var) {
          confirmed[nb] = cit->second.z;
          bfs.push(nb);
        }
      }
    }
  }

  // Step 4: Populate final ground grid — confirmed cells directly, and occluded cells
  // (e.g., floor hidden beneath an initial parked car/table) + 1-cell halo via IDW.
  ground_grid_.cells = confirmed;
  std::unordered_set<Eigen::Vector2i, Grid2DHash> to_fill;
  for (const auto& [key, zs] : cell_zs) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        const Eigen::Vector2i k(key.x() + dx, key.y() + dy);
        if (!confirmed.count(k)) to_fill.insert(k);
      }
    }
  }

  constexpr int kIdwRadius = 6;
  for (const auto& key : to_fill) {
    float w_sum = 0.0f;
    float z_sum = 0.0f;
    for (int dx = -kIdwRadius; dx <= kIdwRadius; ++dx) {
      for (int dy = -kIdwRadius; dy <= kIdwRadius; ++dy) {
        if (dx == 0 && dy == 0) continue;
        const int d2 = dx * dx + dy * dy;
        if (d2 > kIdwRadius * kIdwRadius) continue;
        auto cit = confirmed.find(Eigen::Vector2i(key.x() + dx, key.y() + dy));
        if (cit == confirmed.end()) continue;
        const float w = 1.0f / static_cast<float>(d2);
        w_sum += w;
        z_sum += w * cit->second;
      }
    }
    ground_grid_.cells[key] = (w_sum > 0.0f) ? (z_sum / w_sum) : ground_grid_.global_ground_z;
  }
}

float DynamicMapUpdater::estimateGroundZ(float x, float y) const {
  return ground_grid_.query(x, y);
}

void DynamicMapUpdater::populateIndex(OctVoxMapType& ivox, const VV3& transient_extra) const {
  if (base_map_ && !base_map_->empty()) {
    VV3 base_pts;
    base_pts.reserve(base_map_->size());
    for (const auto& pt : *base_map_) {
      const V3 v(pt.x, pt.y, pt.z);
      if (!v.allFinite()) continue;
      const FineKey fk = ivox.toFineKey(v);
      if (removed_subvoxels_.count(fk) || l0_noise_filtered_keys_.count(fk)) continue;
      if (!removed_l0_fine_keys_.empty() && removed_l0_fine_keys_.count({fk, toFineSampleKey(v)})) {
        continue;
      }
      base_pts.push_back(v);
    }
    ivox.insertBase(base_pts);
    for (const auto& [fk, rev] : partial_carved_l0_voxels_) {
      if (added_voxels_.count(fk)) continue;
      V3 surv = V3::Zero();
      if (recomputeSurvivingL0Centroid(fk, surv)) {
        ivox.upsertSubVoxel(fk, surv, /*is_base=*/true);
      }
    }
  }

  for (const auto& [fk, vox] : added_voxels_) {
    ivox.upsertSubVoxel(fk, vox.centroid, /*is_base=*/false);
  }

  if (!transient_extra.empty()) {
    ivox.insertNew(transient_extra);
  }
}

void DynamicMapUpdater::purgePendingInZone(const ExcludeFn& in_vehicle_zone) {
  if (!in_vehicle_zone) return;
  for (auto it = pending_add_.begin(); it != pending_add_.end();) {
    if (in_vehicle_zone(it->second.mean_pt)) {
      it = pending_add_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = quarantined_adds_.begin(); it != quarantined_adds_.end();) {
    if (in_vehicle_zone(it->second.centroid)) {
      it = quarantined_adds_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = carve_miss_.begin(); it != carve_miss_.end();) {
    const V3 approx_center = (it->first.cast<scalar>() + V3::Constant(scalar(0.5))) * sub_resolution_;
    if (in_vehicle_zone(approx_center)) {
      it = carve_miss_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = carve_fine_miss_.begin(); it != carve_fine_miss_.end();) {
    const V3 approx_center = (it->first.sample_key.cast<scalar>() + V3::Constant(scalar(0.5))) * kFineSampleRes;
    if (in_vehicle_zone(approx_center)) {
      it = carve_fine_miss_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = quarantined_carves_.begin(); it != quarantined_carves_.end();) {
    const V3 approx_center =
        (it->second.sub_key.cast<scalar>() + V3::Constant(scalar(0.5))) * sub_resolution_;
    if (in_vehicle_zone(approx_center)) {
      it = quarantined_carves_.erase(it);
    } else {
      ++it;
    }
  }
}

void DynamicMapUpdater::onTrackingReset() {
  ++tracking_epoch_;
  pending_add_.clear();
  carve_miss_.clear();
  carve_fine_miss_.clear();
  orphan_fov_miss_.clear();
  quarantined_adds_.clear();
  quarantined_carves_.clear();
  has_last_kf_ = false;
  last_cleanup_stamp_ = -1.0;
}

void DynamicMapUpdater::cleanupStaleCandidates(double now_sec) {
  if (now_sec <= 0.0) return;
  const auto& cfg = options_.map_update;
  const double add_ttl = (cfg.pending_add_ttl_sec > 0.0)
                             ? cfg.pending_add_ttl_sec
                             : std::max(cfg.pending_ttl_sec, cfg.confirm_min_age_sec * 3.0);
  const double carve_ttl = (cfg.carve_miss_ttl_sec > 0.0) ? cfg.carve_miss_ttl_sec : cfg.pending_ttl_sec;
  last_cleanup_stamp_ = now_sec;

  if (add_ttl > 0.0) {
    for (auto it = pending_add_.begin(); it != pending_add_.end();) {
      if (now_sec < it->second.last_stamp || (now_sec - it->second.last_stamp) > add_ttl) {
        it = pending_add_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (carve_ttl > 0.0) {
    for (auto it = carve_miss_.begin(); it != carve_miss_.end();) {
      if (now_sec < it->second.last_stamp || (now_sec - it->second.last_stamp) > carve_ttl) {
        it = carve_miss_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = carve_fine_miss_.begin(); it != carve_fine_miss_.end();) {
      if (now_sec < it->second.last_stamp || (now_sec - it->second.last_stamp) > carve_ttl) {
        it = carve_fine_miss_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = orphan_fov_miss_.begin(); it != orphan_fov_miss_.end();) {
      if (now_sec < it->second.last_stamp || (now_sec - it->second.last_stamp) > carve_ttl) {
        it = orphan_fov_miss_.erase(it);
      } else {
        ++it;
      }
    }
  }
}

bool DynamicMapUpdater::applyConfirmedAddition(const FineKey& fk, const V3& centroid,
                                               VV3 fine_pts, OctVoxMapType& ivox) {
  if (fine_pts.empty()) fine_pts.push_back(centroid);

  if (auto ait = added_voxels_.find(fk); ait != added_voxels_.end()) {
    for (const auto& fp : fine_pts) {
      mergeFineSample(ait->second.fine_points, fp);
    }
    V3 mean = V3::Zero();
    for (const auto& fp : ait->second.fine_points) mean += fp;
    ait->second.centroid = mean / static_cast<scalar>(ait->second.fine_points.size());
    ait->second.revision = ++next_voxel_revision_;
    ivox.upsertSubVoxel(fk, ait->second.centroid, /*is_base=*/false);
    return true;
  }

  if (!ivox.upsertSubVoxel(fk, centroid, /*is_base=*/false)) {
    return false;
  }
  AddedVoxel av;
  av.revision = ++next_voxel_revision_;
  av.centroid = centroid;
  av.fine_points = std::move(fine_pts);
  added_voxels_[fk] = std::move(av);
  return true;
}

bool DynamicMapUpdater::applyConfirmedCarve(const QuarantinedCarve& qc, OctVoxMapType& ivox,
                                            std::vector<FineKey>& carved_subvoxels) {
  const FineKey& fk = qc.sub_key;
  if (qc.whole_subvoxel) {
    bool changed = false;
    ivox.eraseSubVoxel(fk);
    if (added_voxels_.erase(fk) > 0) {
      changed = true;
    }
    if (qc.is_base || l0_centroids_.count(fk)) {
      if (!l0_protected_keys_.count(fk)) {
        if (removed_subvoxels_.insert(fk).second) changed = true;
        partial_carved_l0_voxels_.erase(fk);
      }
    }
    if (changed) carved_subvoxels.push_back(fk);
    return changed;
  }

  // Fine 0.10 m intra-voxel sample carve (resolves old slanted board sharing a 0.25 m voxel with
  // a new flat board or wall).
  bool changed = false;
  if (auto ait = added_voxels_.find(fk); ait != added_voxels_.end()) {
    auto& fps = ait->second.fine_points;
    const std::size_t before = fps.size();
    fps.erase(std::remove_if(fps.begin(), fps.end(),
                             [&](const V3& p) { return toFineSampleKey(p) == qc.fine_sample_key; }),
              fps.end());
    if (fps.size() != before) {
      changed = true;
      if (fps.empty()) {
        added_voxels_.erase(ait);
        V3 surv_l0 = V3::Zero();
        if (recomputeSurvivingL0Centroid(fk, surv_l0)) {
          ivox.upsertSubVoxel(fk, surv_l0, /*is_base=*/true);
        } else {
          ivox.eraseSubVoxel(fk);
        }
        carved_subvoxels.push_back(fk);
      } else {
        V3 mean = V3::Zero();
        for (const auto& p : fps) mean += p;
        ait->second.centroid = mean / static_cast<scalar>(fps.size());
        ait->second.revision = ++next_voxel_revision_;
        ivox.upsertSubVoxel(fk, ait->second.centroid, /*is_base=*/false);
      }
    }
    return changed;
  }

  if (l0_centroids_.count(fk) && !l0_protected_keys_.count(fk) && !removed_subvoxels_.count(fk)) {
    if (removed_l0_fine_keys_.insert({fk, qc.fine_sample_key}).second) {
      changed = true;
      V3 surv = V3::Zero();
      if (recomputeSurvivingL0Centroid(fk, surv)) {
        partial_carved_l0_voxels_[fk] = ++next_voxel_revision_;
        ivox.upsertSubVoxel(fk, surv, /*is_base=*/true);
      } else {
        partial_carved_l0_voxels_.erase(fk);
        removed_subvoxels_.insert(fk);
        ivox.eraseSubVoxel(fk);
        carved_subvoxels.push_back(fk);
      }
    }
  }
  return changed;
}

bool DynamicMapUpdater::prunePostCarveOrphans(
    const std::vector<FineKey>& seed_subvoxels,
    const std::unordered_set<FineKey, FineKeyHash>& direct_hit_keys,
    OctVoxMapType& ivox) {
  if (seed_subvoxels.empty()) return false;

  const float min_orphan_h = std::max(0.35f, static_cast<float>(options_.map_update.obs_z_min) + 0.20f);
  const float max_orphan_h = static_cast<float>(options_.map_update.obs_z_max) - 0.10f;
  if (min_orphan_h >= max_orphan_h) return false;

  std::unordered_set<FineKey, FineKeyHash> candidates;
  for (const auto& cfk : seed_subvoxels) {
    for (int dx = -2; dx <= 2; ++dx) {
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dz = -2; dz <= 2; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          const FineKey nb(cfk.x() + dx, cfk.y() + dy, cfk.z() + dz);
          if (added_voxels_.count(nb) && !direct_hit_keys.count(nb)) {
            candidates.insert(nb);
          }
        }
      }
    }
  }
  if (candidates.empty()) return false;

  std::unordered_set<FineKey, FineKeyHash> visited;
  std::vector<FineKey> to_prune;
  std::queue<FineKey> q;
  std::vector<FineKey> comp;

  for (const auto& seed : candidates) {
    if (!visited.insert(seed).second) continue;
    comp.clear();
    bool anchored = false;
    q.push(seed);

    while (!q.empty()) {
      const FineKey cur = q.front();
      q.pop();
      comp.push_back(cur);
      if (comp.size() > 2) {
        anchored = true;
        break;
      }

      auto ait = added_voxels_.find(cur);
      if (ait == added_voxels_.end() || direct_hit_keys.count(cur)) {
        anchored = true;
        break;
      }
      const float h = static_cast<float>(ait->second.centroid.z()) -
                      estimateGroundZ(static_cast<float>(ait->second.centroid.x()),
                                      static_cast<float>(ait->second.centroid.y()));
      if (h < min_orphan_h || h > max_orphan_h) {
        anchored = true;
        break;
      }

      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const FineKey nb(cur.x() + dx, cur.y() + dy, cur.z() + dz);
            V3 nb_pt;
            bool nb_base = false;
            if (!ivox.getSubVoxel(nb, nb_pt, &nb_base)) continue;
            if (nb_base || !candidates.count(nb) || direct_hit_keys.count(nb)) {
              anchored = true;
              break;
            }
            if (visited.insert(nb).second) {
              q.push(nb);
            }
          }
          if (anchored) break;
        }
        if (anchored) break;
      }
    }
    while (!q.empty()) q.pop();

    if (!anchored && comp.size() <= 2) {
      to_prune.insert(to_prune.end(), comp.begin(), comp.end());
    }
  }

  bool changed = false;
  for (const auto& fk : to_prune) {
    ivox.eraseSubVoxel(fk);
    if (added_voxels_.erase(fk) > 0) changed = true;
    carve_miss_.erase(fk);
  }
  return changed;
}

bool DynamicMapUpdater::processScan(const ScanUpdateInput& input, OctVoxMapType& ivox) {
  const auto& cfg = options_.map_update;
  if (!cfg.enable || !canPersistMap() || !base_map_ || base_map_->empty()) return false;

  // Standstill or driverseat collection: do not accumulate keyframe evidence,
  // though maybeScheduleCommit() will still check if a background commit is due.
  if (input.frame_still) return false;
  if (cfg.pause_during_driverseat && input.driverseat_collecting) return false;
  if (!input.scan_undistort_imu || input.scan_undistort_imu->empty()) return false;

  // High-confidence tracking & L0 anchor gate.
  if (input.ds_size == 0 || static_cast<int>(input.matched) < cfg.min_matched_points) return false;
  const double match_ratio = static_cast<double>(input.matched) / static_cast<double>(input.ds_size);
  if (match_ratio < cfg.min_match_ratio) return false;

  if (static_cast<int>(input.base_matched) < cfg.min_base_matched) return false;
  const double base_ratio = static_cast<double>(input.base_matched) / static_cast<double>(input.matched);
  if (base_ratio < cfg.min_base_ratio) return false;

  // Corridor degeneracy & L0 point-to-plane residual gate (populated from Observe()).
  if (input.observability_checked) {
    if (!std::isfinite(input.match_rmse) || input.match_rmse > cfg.max_match_rmse) return false;
    if (input.base_wall_matched < cfg.min_base_wall_matched) return false;
    if (!std::isfinite(input.wall_min_eigenvalue) || input.wall_min_eigenvalue < cfg.min_wall_eig) {
      return false;
    }
    if (!std::isfinite(input.wall_anisotropy) || input.wall_anisotropy < cfg.min_wall_anisotropy) {
      return false;
    }
  }

  if (!input.velocity.allFinite() || input.velocity.norm() > cfg.max_speed) return false;
  if (!std::isfinite(input.angular_speed) || input.angular_speed > cfg.max_angular_vel) return false;

  // Keyframe displacement gate: ensures multi-view baseline and bounded compute.
  if (has_last_kf_) {
    const double d_trans = (input.pose.t_ - last_kf_pose_.t_).norm();
    const Eigen::Matrix3d dR = (last_kf_pose_.R_.transpose() * input.pose.R_).cast<double>();
    const double cos_ang = std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double d_rot_deg = std::acos(cos_ang) * (180.0 / M_PI);
    if (d_trans < cfg.kf_trans_thresh && d_rot_deg < cfg.kf_rot_thresh_deg) {
      return false;
    }
  }
  last_kf_pose_ = input.pose;
  has_last_kf_ = true;

  const double add_ttl = (cfg.pending_add_ttl_sec > 0.0)
                             ? cfg.pending_add_ttl_sec
                             : std::max(cfg.pending_ttl_sec, cfg.confirm_min_age_sec * 3.0);
  const double carve_ttl = (cfg.carve_miss_ttl_sec > 0.0) ? cfg.carve_miss_ttl_sec : cfg.pending_ttl_sec;
  const double min_ttl = (add_ttl > 0.0 && carve_ttl > 0.0) ? std::min(add_ttl, carve_ttl)
                                                            : std::max(add_ttl, carve_ttl);
  const bool time_due_cleanup =
      min_ttl > 0.0 && input.stamp > 0.0 &&
      (last_cleanup_stamp_ < 0.0 || input.stamp < last_cleanup_stamp_ ||
       (input.stamp - last_cleanup_stamp_) >= std::min(5.0, min_ttl));
  if (++kf_counter_ % 20 == 0 || time_due_cleanup) {
    cleanupStaleCandidates(input.stamp);
  }

  const V3 fallback_origin = input.pose.R_ * input.lidar_lever_arm + input.pose.t_;
  const float min_r = static_cast<float>(cfg.min_range);
  const float max_add_r = static_cast<float>(cfg.max_add_range);
  const float max_carve_r = static_cast<float>(cfg.max_carve_range);
  const float carve_margin = static_cast<float>(cfg.carve_margin);
  const float carve_min_margin = static_cast<float>(std::min(cfg.carve_min_margin, cfg.carve_margin));
  const float min_r2 = min_r * min_r;
  const float max_add_r2 = max_add_r * max_add_r;
  const float max_protect_r2 = (max_carve_r + 1.5f) * (max_carve_r + 1.5f);
  const float min_carve_hit_r = min_r + carve_min_margin + 0.15f;
  const float min_carve_hit_r2 = min_carve_hit_r * min_carve_hit_r;
  const float close_dens_r2 = static_cast<float>(cfg.close_density_range * cfg.close_density_range);

  struct HitBucket {
    V3 sum = V3::Zero();
    V3 origin_sum = V3::Zero();
    int count = 0;
    float min_r2_seen = std::numeric_limits<float>::max();
    VV3 fine_samples;
  };
  struct FineDirectBin {
    V3 sum = V3::Zero();
    int count = 0;
  };
  struct NormalAccum {
    int count = 0;
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    Eigen::Matrix3f sum_outer = Eigen::Matrix3f::Zero();
  };
  struct CarveRay {
    V3 origin = V3::Zero();
    V3 endpoint = V3::Zero();
    float dist = 0.0f;
  };

  const auto& pts = input.scan_undistort_imu->points;
  const bool has_per_pt_origin =
      input.scan_ray_origins_imu && input.scan_ray_origins_imu->size() == pts.size();
  const bool has_per_pt_valid =
      input.scan_undistort_valid && input.scan_undistort_valid->size() == pts.size();

  std::unordered_map<FineKey, HitBucket, FineKeyHash> add_hits;
  std::unordered_set<FineKey, FineKeyHash> direct_hit_keys;
  std::unordered_map<FineKey, FineDirectBin, FineKeyHash> direct_fine_bins;
  std::unordered_map<CarveKey, int, CarveKeyHash> direct_sample_counts;
  std::unordered_map<FineKey, NormalAccum, FineKeyHash> normal_cells;
  std::unordered_map<RayBucketKey, CarveRay, RayBucketHash> carve_rays;
  std::unordered_map<Eigen::Vector2i, float, Grid2DHash> sector_min_range;

  add_hits.reserve(pts.size() / 4 + 16);
  direct_hit_keys.reserve(pts.size() / 4 + 16);
  direct_fine_bins.reserve(pts.size() / 2 + 16);
  normal_cells.reserve(pts.size() / 4 + 16);
  carve_rays.reserve(pts.size() / 2 + 16);

  constexpr float kAngularBucketScale = 140.0f;  // ~0.41 deg per ray bin
  constexpr float kSectorAngleScale = 19.1f;     // ~3.0 deg per FOV occlusion sector
  float scan_min_el = std::numeric_limits<float>::max();
  float scan_max_el = std::numeric_limits<float>::lowest();
  std::size_t valid_scan_pts = 0;

  for (std::size_t idx = 0; idx < pts.size(); ++idx) {
    if (has_per_pt_valid && (*input.scan_undistort_valid)[idx] == 0) continue;
    const auto& sp = pts[idx];
    const V3 p_imu(sp.x, sp.y, sp.z);
    if (!p_imu.allFinite()) continue;

    const V3 o_world = has_per_pt_origin
                           ? (input.pose.R_ * (*input.scan_ray_origins_imu)[idx] + input.pose.t_)
                           : fallback_origin;
    if (!o_world.allFinite()) continue;

    const V3 p_world = input.pose.R_ * p_imu + input.pose.t_;
    const V3 ray_vec = p_world - o_world;
    const float r2 = static_cast<float>(ray_vec.squaredNorm());
    if (r2 < 0.09f) continue;
    ++valid_scan_pts;

    const float r = std::sqrt(r2);
    const Eigen::Vector3f dir_f = (ray_vec / static_cast<scalar>(r)).cast<float>();
    const float el = std::asin(std::clamp(dir_f.z(), -1.0f, 1.0f));
    const float az = std::atan2(dir_f.y(), dir_f.x());
    scan_min_el = std::min(scan_min_el, el);
    scan_max_el = std::max(scan_max_el, el);

    const Eigen::Vector2i sec_key(static_cast<int>(std::floor(az * kSectorAngleScale)),
                                  static_cast<int>(std::floor(el * kSectorAngleScale)));
    auto [sit, s_ins] = sector_min_range.try_emplace(sec_key, r);
    if (!s_ins && r < sit->second) sit->second = r;

    if (r2 <= max_protect_r2) {
      const FineKey fk = ivox.toFineKey(p_world);
      direct_hit_keys.insert(fk);

      const FineKey sk = toFineSampleKey(p_world);
      ++direct_sample_counts[{fk, sk}];
      auto& fbin = direct_fine_bins[sk];
      fbin.sum += p_world;
      fbin.count += 1;

      const Eigen::Vector3f pf = p_world.cast<float>();
      auto& nacc = normal_cells[fk];
      nacc.count += 1;
      nacc.sum += pf;
      nacc.sum_outer.noalias() += pf * pf.transpose();
    }

    if (r2 >= min_r2 && r2 <= max_add_r2) {
      if (!input.in_vehicle_zone || !input.in_vehicle_zone(p_world)) {
        const FineKey fk = ivox.toFineKey(p_world);
        auto& bucket = add_hits[fk];
        bucket.sum += p_world;
        bucket.origin_sum += o_world;
        bucket.count += 1;
        bucket.min_r2_seen = std::min(bucket.min_r2_seen, r2);
        mergeFineSample(bucket.fine_samples, p_world);
      }
    }

    if (r2 >= min_carve_hit_r2) {
      const RayBucketKey rk{
          static_cast<int>(std::floor(az * kAngularBucketScale)),
          static_cast<int>(std::floor(el * kAngularBucketScale)),
          static_cast<int>(std::floor(r * 4.0f))};
      carve_rays.try_emplace(rk, CarveRay{o_world, p_world, r});
    }
  }

  bool patch_changed = false;
  std::vector<FineKey> carved_subvoxels_this_scan;
  const float obs_z_min = static_cast<float>(cfg.obs_z_min);
  const float obs_z_max = static_cast<float>(cfg.obs_z_max);
  const double eff_quarantine =
      (cfg.quarantine_sec > 0.0) ? std::min(cfg.quarantine_sec, cfg.max_commit_defer_sec) : 0.0;

  const auto is_add_stale = [&](double last_stamp) {
    return add_ttl > 0.0 && input.stamp > 0.0 &&
           (input.stamp < last_stamp || (input.stamp - last_stamp) > add_ttl);
  };
  const auto is_carve_stale = [&](double last_stamp) {
    return carve_ttl > 0.0 && input.stamp > 0.0 &&
           (input.stamp < last_stamp || (input.stamp - last_stamp) > carve_ttl);
  };

  // Point-level direct-hit shield: protects only stored samples within 9 cm of an actual return
  // (requiring min_points_per_voxel locally on dense scans so a single Livox veil outlier cannot
  // shield an entire 0.25 m voxel or neighbor voxel).
  constexpr float kDirectShieldRadius = 0.09f;
  constexpr float kDirectShieldRadius2 = kDirectShieldRadius * kDirectShieldRadius;
  const int shield_min_pts = (valid_scan_pts >= 64) ? std::max(1, cfg.min_points_per_voxel) : 1;

  const auto is_point_shielded = [&](const V3& q) -> bool {
    const FineKey qsk = toFineSampleKey(q);
    int near_pts = 0;
    bool close_hit = false;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          auto bit = direct_fine_bins.find(FineKey(qsk.x() + dx, qsk.y() + dy, qsk.z() + dz));
          if (bit == direct_fine_bins.end()) continue;
          near_pts += bit->second.count;
          const V3 mean = bit->second.sum / static_cast<scalar>(bit->second.count);
          if ((q - mean).squaredNorm() <= kDirectShieldRadius2) {
            close_hit = true;
          }
        }
      }
    }
    return close_hit && near_pts >= shield_min_pts;
  };

  // Grazing-aware adaptive margin before background hit `p_hit`. Returns < 0 when a ray grazes a
  // planar wall (< 11.5 deg) so shallow corridor rays never self-carve real walls, and shrinks
  // down to `carve_min_margin` (~0.10 m) on normal-incidence planar surfaces (e.g. flat whiteboard).
  const auto compute_effective_margin = [&](const V3& p_hit, const V3& dir) -> float {
    if (carve_min_margin >= carve_margin) return carve_margin;
    const FineKey hfk = ivox.toFineKey(p_hit);
    int n_cnt = 0;
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    Eigen::Matrix3f outer = Eigen::Matrix3f::Zero();
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          auto nit = normal_cells.find(FineKey(hfk.x() + dx, hfk.y() + dy, hfk.z() + dz));
          if (nit == normal_cells.end()) continue;
          n_cnt += nit->second.count;
          sum += nit->second.sum;
          outer += nit->second.sum_outer;
        }
      }
    }
    if (n_cnt < 5) return carve_margin;
    const Eigen::Vector3f mean = sum / static_cast<float>(n_cnt);
    const Eigen::Matrix3f cov =
        (outer - static_cast<float>(n_cnt) * mean * mean.transpose()) / static_cast<float>(n_cnt);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(cov);
    if (eig.info() != Eigen::Success) return carve_margin;
    const Eigen::Vector3f ev = eig.eigenvalues();
    // Reject non-planar / two-surface corner neighborhoods where PCA normal compromises both planes.
    if (ev[1] <= 1e-4f || ev[0] > 0.08f * ev[1]) return carve_margin;
    const Eigen::Vector3f normal = eig.eigenvectors().col(0);
    const float cos_inc = std::abs(normal.dot(dir.cast<float>()));
    if (cos_inc < 0.20f) return -1.0f;  // Grazing ray: veto carving along this ray.
    const float adaptive = carve_min_margin + 0.02f * (1.0f / cos_inc - 1.0f);
    return std::clamp(adaptive, carve_min_margin, carve_margin);
  };

  // Decay pending carve evidence and cancel quarantined carves ONLY when the actual stored sample
  // receives a point-level direct hit (so a flat board at one side of a 0.25 m voxel does not
  // rescue an old slanted board on the other side of that voxel).
  if (!carve_miss_.empty() || !carve_fine_miss_.empty() || !quarantined_carves_.empty()) {
    for (const auto& fk : direct_hit_keys) {
      V3 vox_pt;
      bool is_base = false;
      if (ivox.getSubVoxel(fk, vox_pt, &is_base) && is_point_shielded(vox_pt)) {
        if (auto cit = carve_miss_.find(fk); cit != carve_miss_.end()) {
          if (is_carve_stale(cit->second.last_stamp)) {
            carve_miss_.erase(cit);
          } else {
            cit->second.count = std::max(0, cit->second.count - 2);
            if (cit->second.count == 0) carve_miss_.erase(cit);
          }
        }
        if (auto qit = quarantined_carves_.find({fk, FineKey::Zero(), true});
            qit != quarantined_carves_.end()) {
          quarantined_carves_.erase(qit);
        }
        orphan_fov_miss_.erase(fk);
      }
    }
    for (const auto& [key, count] : direct_sample_counts) {
      if (count < shield_min_pts) continue;
      if (auto fit = carve_fine_miss_.find(key); fit != carve_fine_miss_.end()) {
        if (is_carve_stale(fit->second.last_stamp)) {
          carve_fine_miss_.erase(fit);
        } else {
          fit->second.count = std::max(0, fit->second.count - 2);
          if (fit->second.count == 0) carve_fine_miss_.erase(fit);
        }
      }
    }
  }

  // Promote matured quarantine items that survived healthy tracking without LOST/reset.
  if (!quarantined_adds_.empty()) {
    for (auto it = quarantined_adds_.begin(); it != quarantined_adds_.end();) {
      if (it->second.epoch != tracking_epoch_) {
        it = quarantined_adds_.erase(it);
        continue;
      }
      it->second.post_kf_count += 1;
      if ((input.stamp - it->second.confirmed_stamp) >= eff_quarantine &&
          it->second.post_kf_count >= 1) {
        if (applyConfirmedAddition(it->first, it->second.centroid,
                                   std::move(it->second.fine_points), ivox)) {
          patch_changed = true;
        }
        it = quarantined_adds_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (!quarantined_carves_.empty()) {
    for (auto it = quarantined_carves_.begin(); it != quarantined_carves_.end();) {
      if (it->second.epoch != tracking_epoch_) {
        it = quarantined_carves_.erase(it);
        continue;
      }
      it->second.post_kf_count += 1;
      if ((input.stamp - it->second.confirmed_stamp) >= eff_quarantine &&
          it->second.post_kf_count >= 1) {
        if (applyConfirmedCarve(it->second, ivox, carved_subvoxels_this_scan)) {
          patch_changed = true;
        }
        it = quarantined_carves_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Step A: Direct obstacle hits within addition range -> accumulate static additions.
  const auto has_midair_neighbor_support = [&](const FineKey& fk) -> bool {
    for (int dx = -2; dx <= 2; ++dx) {
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dz = -2; dz <= 2; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          const FineKey nb(fk.x() + dx, fk.y() + dy, fk.z() + dz);
          V3 tmp;
          if (ivox.getSubVoxel(nb, tmp, nullptr)) return true;
          if (add_hits.count(nb) || quarantined_adds_.count(nb)) return true;
          if (auto pit = pending_add_.find(nb); pit != pending_add_.end() && pit->second.hits >= 2) {
            return true;
          }
        }
      }
    }
    return false;
  };

  for (const auto& [fk, bucket] : add_hits) {
    if (valid_scan_pts >= 64 && bucket.min_r2_seen <= close_dens_r2 &&
        bucket.count < cfg.min_points_per_voxel) {
      continue;
    }

    const V3 pt = bucket.sum / static_cast<scalar>(bucket.count);
    const V3 o_mean = bucket.origin_sum / static_cast<scalar>(bucket.count);
    if (input.in_vehicle_zone && input.in_vehicle_zone(pt)) continue;

    const float h = static_cast<float>(pt.z()) - estimateGroundZ(static_cast<float>(pt.x()),
                                                                 static_cast<float>(pt.y()));
    if (h < obs_z_min || h > obs_z_max) continue;

    V3 existing_pt;
    bool existing_base = false;
    if (ivox.getSubVoxel(fk, existing_pt, &existing_base)) {
      // Never blindly stuff 1-frame hits into AddedVoxel::fine_points. Only accumulate a candidate
      // if a distinct new surface (> 10 cm from the stored centroid) appears inside this sub-voxel.
      if ((pt - existing_pt).squaredNorm() <= scalar(0.10 * 0.10)) {
        continue;
      }
      if (existing_base && l0_protected_keys_.count(fk)) {
        continue;
      }
    }

    auto [pit, inserted] = pending_add_.try_emplace(fk);
    PendingAdd& cand = pit->second;
    if (!inserted && is_add_stale(cand.last_stamp)) {
      cand = PendingAdd{};
      inserted = true;
    }
    if (inserted) {
      cand.mean_pt = pt;
      cand.m2_pt = V3::Zero();
      cand.first_origin = o_mean;
      cand.max_baseline = 0.0f;
      cand.fine_points = bucket.fine_samples;
      cand.hits = 1;
      cand.early_hits = 1;
      cand.recent_hits = 0;
      cand.misses = 0;
      cand.consecutive_misses = 0;
      cand.first_stamp = input.stamp;
      cand.last_stamp = input.stamp;
    } else {
      const V3 delta_before = pt - cand.mean_pt;
      cand.hits += 1;
      cand.mean_pt += delta_before / static_cast<scalar>(cand.hits);
      const V3 delta_after = pt - cand.mean_pt;
      cand.m2_pt += delta_before.cwiseProduct(delta_after);
      cand.max_baseline =
          std::max(cand.max_baseline, static_cast<float>((o_mean - cand.first_origin).norm()));
      for (const auto& fs_pt : bucket.fine_samples) {
        mergeFineSample(cand.fine_points, fs_pt);
      }
      cand.consecutive_misses = 0;
      cand.last_stamp = input.stamp;

      const double span = input.stamp - cand.first_stamp;
      if (cfg.confirm_min_age_sec >= 20.0) {
        if (span <= 0.35 * cfg.confirm_min_age_sec) {
          cand.early_hits += 1;
        } else if (span >= 0.65 * cfg.confirm_min_age_sec) {
          cand.recent_hits += 1;
        }
      }
    }

    const double age = input.stamp - cand.first_stamp;
    const float rms_scatter =
        (cand.hits >= 3) ? std::sqrt(static_cast<float>(cand.m2_pt.sum()) / cand.hits) : 0.0f;
    const int need_ep_hits = std::min(2, std::max(1, cfg.confirm_hits / 2));
    const bool episodes_ok =
        (cfg.confirm_min_age_sec < 20.0) ||
        (cand.early_hits >= need_ep_hits && cand.recent_hits >= need_ep_hits);

    if (cand.hits >= cfg.confirm_hits && age >= cfg.confirm_min_age_sec &&
        cand.consecutive_misses == 0 && cand.misses * 2 <= cand.hits &&
        rms_scatter <= 0.16f && episodes_ok) {
      if (input.in_vehicle_zone && input.in_vehicle_zone(cand.mean_pt)) {
        pending_add_.erase(pit);
        continue;
      }
      if (cfg.require_neighbor_support && h >= 0.35f && !has_midair_neighbor_support(fk)) {
        continue;
      }
      // If an L0 sub-voxel still occupies `fk`, wait until its front surface is carved unless L1
      // already owns `fk`.
      V3 cur_pt;
      bool cur_base = false;
      if (ivox.getSubVoxel(fk, cur_pt, &cur_base) && cur_base) {
        continue;
      }

      if (eff_quarantine > 0.0) {
        quarantined_adds_[fk] = QuarantinedAdd{
            tracking_epoch_, input.stamp, cand.mean_pt, std::move(cand.fine_points), 0};
      } else if (applyConfirmedAddition(fk, cand.mean_pt, std::move(cand.fine_points), ivox)) {
        patch_changed = true;
      }
      pending_add_.erase(pit);
    }
  }

  // Bound pending_add_ memory across long 15-min revisit windows.
  constexpr std::size_t kMaxPendingAddVoxels = 50000;
  if (pending_add_.size() > kMaxPendingAddVoxels) {
    for (auto it = pending_add_.begin();
         it != pending_add_.end() && pending_add_.size() > kMaxPendingAddVoxels;) {
      if (it->second.hits <= 1) {
        it = pending_add_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Step B: Exact 3D Amanatides-Woo DDA ray traversal + boundary-proximity neighbor check ->
  // free-space carving of removed static objects & intra-voxel slanted surfaces.
  const float ray_radius = static_cast<float>(cfg.carve_ray_radius);
  const float ray_radius2 = ray_radius * ray_radius;
  const float min_baseline = static_cast<float>(cfg.carve_min_baseline);

  std::unordered_set<FineKey, FineKeyHash> pending_coarse_keys;
  pending_coarse_keys.reserve(pending_add_.size() + quarantined_adds_.size() + 8);
  for (const auto& [fk, cand] : pending_add_) {
    pending_coarse_keys.emplace(fk.x() >> 1, fk.y() >> 1, fk.z() >> 1);
  }
  for (const auto& [fk, qa] : quarantined_adds_) {
    pending_coarse_keys.emplace(fk.x() >> 1, fk.y() >> 1, fk.z() >> 1);
  }

  std::unordered_set<FineKey, FineKeyHash> penalized_pending_kf;
  std::unordered_set<FineKey, FineKeyHash> penalized_quarantine_kf;
  std::unordered_set<FineKey, FineKeyHash> carved_vox_kf;
  std::unordered_set<CarveKey, CarveKeyHash> carved_fine_kf;
  penalized_pending_kf.reserve(256);
  carved_vox_kf.reserve(512);
  carved_fine_kf.reserve(256);

  std::vector<FineKey> ray_visited;
  ray_visited.reserve(64);

  auto update_carve_miss = [&](auto& table, const auto& key, const V3& ray_origin) -> CarveMiss& {
    auto [mit, inserted] = table.try_emplace(key);
    CarveMiss& cm = mit->second;
    if (!inserted && is_carve_stale(cm.last_stamp)) {
      cm = CarveMiss{};
      inserted = true;
    }
    if (inserted) {
      cm.first_origin = ray_origin;
      cm.max_baseline = 0.0f;
      cm.count = 1;
      cm.last_stamp = input.stamp;
    } else {
      const float baseline = static_cast<float>((ray_origin - cm.first_origin).norm());
      cm.max_baseline = std::max(cm.max_baseline, baseline);
      cm.count += 1;
      cm.last_stamp = input.stamp;
    }
    return cm;
  };

  auto test_candidate_voxel = [&](const FineKey& fk, const V3& ray_origin, const V3& dir,
                                  float max_proj) {
    // 1. Penalize unconfirmed PendingAdd candidates pierced closely by a behind-hit ray.
    //    Recency invalidation: >= 2 multi-view consecutive misses (or >= 3 misses) immediately
    //    terminates the candidate regardless of prior hits accumulated before departure.
    if (!penalized_pending_kf.count(fk)) {
      if (auto pit = pending_add_.find(fk); pit != pending_add_.end()) {
        if (is_add_stale(pit->second.last_stamp)) {
          pending_add_.erase(pit);
        } else if (!is_point_shielded(pit->second.mean_pt)) {
          const V3 rel_p = pit->second.mean_pt - ray_origin;
          const float proj_p = static_cast<float>(rel_p.dot(dir));
          if (proj_p > min_r && proj_p < max_proj) {
            const float perp2_p =
                static_cast<float>((rel_p - dir * static_cast<scalar>(proj_p)).squaredNorm());
            if (perp2_p <= ray_radius2) {
              penalized_pending_kf.insert(fk);
              pit->second.misses += 1;
              if (pit->second.consecutive_misses == 0) {
                pit->second.miss_first_origin = ray_origin;
                pit->second.miss_max_baseline = 0.0f;
              } else {
                pit->second.miss_max_baseline = std::max(
                    pit->second.miss_max_baseline,
                    static_cast<float>((ray_origin - pit->second.miss_first_origin).norm()));
              }
              pit->second.consecutive_misses += 1;
              const float req_miss_base = std::min(0.15f, min_baseline);
              if ((pit->second.consecutive_misses >= 2 &&
                   pit->second.miss_max_baseline >= req_miss_base) ||
                  pit->second.consecutive_misses >= 3) {
                pending_add_.erase(pit);
              }
            }
          }
        }
      }
    }

    // 2. Cancel quarantined additions if pierced during quarantine.
    if (!penalized_quarantine_kf.count(fk)) {
      if (auto qait = quarantined_adds_.find(fk); qait != quarantined_adds_.end()) {
        if (!is_point_shielded(qait->second.centroid)) {
          const V3 rel_q = qait->second.centroid - ray_origin;
          const float proj_q = static_cast<float>(rel_q.dot(dir));
          if (proj_q > min_r && proj_q < max_proj) {
            const float perp2_q =
                static_cast<float>((rel_q - dir * static_cast<scalar>(proj_q)).squaredNorm());
            if (perp2_q <= ray_radius2) {
              penalized_quarantine_kf.insert(fk);
              quarantined_adds_.erase(qait);
            }
          }
        }
      }
    }

    // 3. Test occupied L0 / L1 map sub-voxel (supporting both whole-voxel and 0.10 m fine-sample
    //    intra-voxel carving when two surfaces share a 0.25 m sub-voxel).
    V3 vox_pt;
    bool is_base = false;
    if (!ivox.getSubVoxel(fk, vox_pt, &is_base)) return;
    if (input.in_vehicle_zone && input.in_vehicle_zone(vox_pt)) return;

    if (is_base && (l0_protected_keys_.count(fk) || l0_noise_filtered_keys_.count(fk))) return;
    const float h_vox = static_cast<float>(vox_pt.z()) -
                        estimateGroundZ(static_cast<float>(vox_pt.x()), static_cast<float>(vox_pt.y()));
    if (is_base && (h_vox < obs_z_min || h_vox > obs_z_max)) return;

    const int need_misses = is_base ? cfg.carve_confirm_misses : cfg.carve_added_misses;

    // Collect active 0.10 m samples inside `fk` to detect multi-surface sharing.
    const VV3* l1_samples = nullptr;
    if (!is_base) {
      if (auto ait = added_voxels_.find(fk); ait != added_voxels_.end() && ait->second.fine_points.size() > 1) {
        l1_samples = &ait->second.fine_points;
      }
    }
    const std::vector<L0FineSample>* l0_samples = nullptr;
    int active_l0_samples = 0;
    if (is_base) {
      if (auto lit = l0_fine_samples_.find(fk); lit != l0_fine_samples_.end() && lit->second.size() > 1) {
        for (const auto& s : lit->second) {
          if (!removed_l0_fine_keys_.count({fk, s.sample_key})) ++active_l0_samples;
        }
        if (active_l0_samples > 1) l0_samples = &lit->second;
      }
    }

    if (l1_samples || l0_samples) {
      auto check_fine_sample = [&](const V3& s_pt, const FineKey& sk) {
        const CarveKey key{fk, sk};
        if (carved_fine_kf.count(key) || quarantined_carves_.count(key)) return;
        if (input.in_vehicle_zone && input.in_vehicle_zone(s_pt)) return;
        if (is_point_shielded(s_pt)) return;
        const V3 rel = s_pt - ray_origin;
        const float proj = static_cast<float>(rel.dot(dir));
        if (proj <= min_r || proj >= max_proj) return;
        const float perp2 = static_cast<float>((rel - dir * static_cast<scalar>(proj)).squaredNorm());
        if (perp2 > ray_radius2) return;

        carved_fine_kf.insert(key);
        CarveMiss& cm = update_carve_miss(carve_fine_miss_, key, ray_origin);
        if (cm.count >= need_misses && cm.max_baseline >= min_baseline) {
          QuarantinedCarve qc{tracking_epoch_, input.stamp, fk, sk, /*whole=*/false, is_base, 0};
          carve_fine_miss_.erase(key);
          if (eff_quarantine > 0.0) {
            quarantined_carves_.try_emplace(key, qc);
          } else if (applyConfirmedCarve(qc, ivox, carved_subvoxels_this_scan)) {
            patch_changed = true;
          }
        }
      };

      if (l1_samples) {
        const VV3 copy_samples = *l1_samples;
        for (const auto& sp : copy_samples) {
          check_fine_sample(sp, toFineSampleKey(sp));
        }
      } else if (l0_samples) {
        for (const auto& ls : *l0_samples) {
          if (removed_l0_fine_keys_.count({fk, ls.sample_key})) continue;
          check_fine_sample(ls.centroid, ls.sample_key);
        }
      }
      return;
    }

    // Single-sample sub-voxel fast path.
    if (carved_vox_kf.count(fk)) return;
    if (is_point_shielded(vox_pt)) return;

    const V3 rel = vox_pt - ray_origin;
    const float proj = static_cast<float>(rel.dot(dir));
    if (proj <= min_r || proj >= max_proj) return;
    const float perp2 = static_cast<float>((rel - dir * static_cast<scalar>(proj)).squaredNorm());
    if (perp2 > ray_radius2) return;

    // Deduplicate only after projection and perpendicular-distance validation succeed.
    carved_vox_kf.insert(fk);
    CarveMiss& cm = update_carve_miss(carve_miss_, fk, ray_origin);
    if (cm.count >= need_misses && cm.max_baseline >= min_baseline) {
      QuarantinedCarve qc{tracking_epoch_, input.stamp, fk, FineKey::Zero(), /*whole=*/true, is_base, 0};
      carve_miss_.erase(fk);
      if (eff_quarantine > 0.0) {
        quarantined_carves_.try_emplace(CarveKey{fk, FineKey::Zero(), true}, qc);
      } else if (applyConfirmedCarve(qc, ivox, carved_subvoxels_this_scan)) {
        patch_changed = true;
      }
    }
  };

  const float prox_band = std::min(sub_resolution_ * 0.49f, ray_radius + 0.015f);

  for (const auto& [rk, ray] : carve_rays) {
    if (ray.dist < min_carve_hit_r) continue;
    const V3 dir = (ray.endpoint - ray.origin) / static_cast<scalar>(ray.dist);
    const float m_eff = compute_effective_margin(ray.endpoint, dir);
    if (m_eff < 0.0f) continue;

    const float max_proj = std::min(ray.dist - m_eff, max_carve_r);
    if (max_proj <= min_r) continue;

    // 3D Amanatides-Woo DDA initialization at t_cur = min_r.
    float t_cur = min_r;
    const V3 p_start = ray.origin + dir * static_cast<scalar>(t_cur);
    FineKey cur_v = ivox.toFineKey(p_start);

    int step_dir[3] = {0, 0, 0};
    float t_max[3] = {std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity()};
    float t_delta[3] = {std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity()};

    for (int a = 0; a < 3; ++a) {
      const float da = static_cast<float>(dir[a]);
      if (std::abs(da) < 1e-6f) continue;
      if (da > 0.0f) {
        step_dir[a] = 1;
        const float next_bound = static_cast<float>(cur_v[a] + 1) * sub_resolution_;
        t_max[a] = t_cur + (next_bound - static_cast<float>(p_start[a])) / da;
        t_delta[a] = sub_resolution_ / da;
      } else {
        step_dir[a] = -1;
        const float next_bound = static_cast<float>(cur_v[a]) * sub_resolution_;
        t_max[a] = t_cur + (next_bound - static_cast<float>(p_start[a])) / da;
        t_delta[a] = -sub_resolution_ / da;
      }
    }

    ray_visited.clear();
    for (int iter = 0; iter < 256 && t_cur <= max_proj; ++iter) {
      const float t_next = std::min({t_max[0], t_max[1], t_max[2], max_proj});
      const float t_mid = 0.5f * (t_cur + t_next);
      const V3 p_mid = ray.origin + dir * static_cast<scalar>(t_mid);

      int alt[3] = {0, 0, 0};
      for (int a = 0; a < 3; ++a) {
        const float local = static_cast<float>(p_mid[a]) - static_cast<float>(cur_v[a]) * sub_resolution_;
        if (local < prox_band) alt[a] = -1;
        else if ((sub_resolution_ - local) < prox_band) alt[a] = 1;
      }

      for (int ix = 0; ix <= (alt[0] != 0 ? 1 : 0); ++ix) {
        for (int iy = 0; iy <= (alt[1] != 0 ? 1 : 0); ++iy) {
          for (int iz = 0; iz <= (alt[2] != 0 ? 1 : 0); ++iz) {
            const FineKey cand_fk(cur_v[0] + (ix ? alt[0] : 0),
                                  cur_v[1] + (iy ? alt[1] : 0),
                                  cur_v[2] + (iz ? alt[2] : 0));
            const FineKey ck(cand_fk[0] >> 1, cand_fk[1] >> 1, cand_fk[2] >> 1);
            if (!ivox.hasCoarseVoxel(ck) && !pending_coarse_keys.count(ck)) continue;
            if (std::find(ray_visited.begin(), ray_visited.end(), cand_fk) != ray_visited.end()) {
              continue;
            }
            ray_visited.push_back(cand_fk);
            test_candidate_voxel(cand_fk, ray.origin, dir, max_proj);
          }
        }
      }

      if (t_next >= max_proj) break;
      const float advance_eps = 1e-6f;
      for (int a = 0; a < 3; ++a) {
        if (step_dir[a] != 0 && t_max[a] <= t_next + advance_eps) {
          cur_v[a] += step_dir[a];
          t_max[a] += t_delta[a];
        }
      }
      t_cur = t_next;
    }
  }

  // Step C: Prune 1-2 voxel mid-air L1 fragments severed when their supporting body was carved
  // (solves head/shoulder dots lingering when upward rays hit no ceiling behind them).
  if (!carved_subvoxels_this_scan.empty()) {
    if (prunePostCarveOrphans(carved_subvoxels_this_scan, direct_hit_keys, ivox)) {
      patch_changed = true;
    }
  }

  // Step D: FOV-verified cleanup of newly-severed mid-air 1-2 voxel L0/L1 islands when no ceiling
  // return exists behind them, provided the sensor has clear unoccluded sightlines across views.
  if (cfg.clean_l0_floating_noise && scan_min_el + 0.06f < scan_max_el && valid_scan_pts >= 64) {
    const float min_fov_r = min_r + 0.30f;
    const float max_fov_r = std::max(min_fov_r + 0.5f, max_add_r - 0.5f);
    const float min_orphan_h = std::max(0.35f, obs_z_min + 0.20f);
    const float max_orphan_h = obs_z_max - 0.15f;

    auto check_isolated_midair = [&](const FineKey& fk, const V3& pt, bool is_base) -> bool {
      if (direct_hit_keys.count(fk)) return false;
      if (is_base && (l0_protected_keys_.count(fk) || l0_noise_filtered_keys_.count(fk))) return false;
      const float h = static_cast<float>(pt.z()) -
                      estimateGroundZ(static_cast<float>(pt.x()), static_cast<float>(pt.y()));
      if (h < min_orphan_h || h > max_orphan_h) return false;

      int neighbors = 0;
      FineKey single_nb = fk;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const FineKey nb(fk.x() + dx, fk.y() + dy, fk.z() + dz);
            V3 nb_pt;
            if (ivox.getSubVoxel(nb, nb_pt, nullptr)) {
              if (direct_hit_keys.count(nb) || l0_protected_keys_.count(nb)) return false;
              ++neighbors;
              single_nb = nb;
              if (neighbors > 1) return false;
            }
          }
        }
      }
      if (neighbors == 1) {
        for (int dx = -1; dx <= 1; ++dx) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
              if (dx == 0 && dy == 0 && dz == 0) continue;
              const FineKey nb2(single_nb.x() + dx, single_nb.y() + dy, single_nb.z() + dz);
              if (nb2 == fk) continue;
              V3 tmp;
              if (ivox.getSubVoxel(nb2, tmp, nullptr)) return false;
            }
          }
        }
      }
      return true;
    };

    std::vector<std::pair<FineKey, bool>> to_erase_fov;
    auto inspect_key = [&](const FineKey& fk) {
      V3 vox_pt;
      bool is_base = false;
      if (!ivox.getSubVoxel(fk, vox_pt, &is_base)) return;
      if (input.in_vehicle_zone && input.in_vehicle_zone(vox_pt)) return;

      const V3 rel = vox_pt - fallback_origin;
      const float dist = static_cast<float>(rel.norm());
      if (dist < min_fov_r || dist > max_fov_r) return;
      if (!check_isolated_midair(fk, vox_pt, is_base)) return;
      const Eigen::Vector3f dir_f = (rel / static_cast<scalar>(dist)).cast<float>();
      const float el = std::asin(std::clamp(dir_f.z(), -1.0f, 1.0f));
      if (el <= scan_min_el + 0.04f || el >= scan_max_el - 0.04f) return;
      const float az = std::atan2(dir_f.y(), dir_f.x());
      const Eigen::Vector2i sec_key(static_cast<int>(std::floor(az * kSectorAngleScale)),
                                    static_cast<int>(std::floor(el * kSectorAngleScale)));
      // Require a background return near the candidate direction and reject foreground occlusion.
      bool covered = false;
      for (int da = -1; da <= 1; ++da) {
        for (int de = -1; de <= 1; ++de) {
          auto sit = sector_min_range.find(Eigen::Vector2i(sec_key.x() + da, sec_key.y() + de));
          if (sit == sector_min_range.end()) continue;
          if (sit->second < dist + 0.25f) return;
          covered = true;
        }
      }

      if (!covered) return;

      CarveMiss& om = update_carve_miss(orphan_fov_miss_, fk, fallback_origin);
      const int req = std::max(4, is_base ? cfg.carve_confirm_misses : cfg.carve_added_misses);
      if (om.count >= req && om.max_baseline >= min_baseline) {
        to_erase_fov.emplace_back(fk, is_base);
      }
    };

    for (const auto& [fk, vox] : added_voxels_) inspect_key(fk);
    for (const auto& [fk, pt] : l0_centroids_) {
      if (!removed_subvoxels_.count(fk) && !l0_protected_keys_.count(fk) &&
          !l0_noise_filtered_keys_.count(fk)) {
        inspect_key(fk);
      }
    }
    for (const auto& [fk, is_base] : to_erase_fov) {
      orphan_fov_miss_.erase(fk);
      QuarantinedCarve qc{tracking_epoch_, input.stamp, fk, FineKey::Zero(), true, is_base, 0};
      if (eff_quarantine > 0.0) {
        quarantined_carves_.try_emplace(CarveKey{fk, FineKey::Zero(), true}, qc);
      } else if (applyConfirmedCarve(qc, ivox, carved_subvoxels_this_scan)) {
        patch_changed = true;
      }
    }
  }

  if (patch_changed && dirty_since_time_ < 0.0) {
    dirty_since_time_ = input.stamp;
  }
  return patch_changed;
}

void DynamicMapUpdater::computeDirtySets(
    std::unordered_set<FineKey, FineKeyHash>& newly_occupied,
    std::unordered_set<FineKey, FineKeyHash>& newly_cleared) const {
  newly_occupied.clear();
  newly_cleared.clear();

  for (const auto& [fk, vox] : added_voxels_) {
    auto cit = committed_added_voxels_.find(fk);
    if (cit == committed_added_voxels_.end()) {
      newly_occupied.insert(fk);
    } else if (cit->second.revision != vox.revision) {
      // Carved after an earlier commit and re-populated with new obstacle samples.
      newly_cleared.insert(fk);
      newly_occupied.insert(fk);
    }
  }
  for (const auto& fk : removed_subvoxels_) {
    if (!committed_removed_keys_.count(fk)) {
      newly_cleared.insert(fk);
    }
  }
  for (const auto& [fk, rev] : partial_carved_l0_voxels_) {
    auto cit = committed_partial_l0_voxels_.find(fk);
    if (cit == committed_partial_l0_voxels_.end() || cit->second != rev) {
      newly_cleared.insert(fk);
      newly_occupied.insert(fk);
    }
  }
  for (const auto& [fk, vox] : committed_added_voxels_) {
    if (!added_voxels_.count(fk)) {
      newly_cleared.insert(fk);
    }
  }
}

std::size_t DynamicMapUpdater::computeMaxClusterSize(
    const std::unordered_set<FineKey, FineKeyHash>& a,
    const std::unordered_set<FineKey, FineKeyHash>& b) const {
  std::unordered_set<FineKey, FineKeyHash> all = a;
  all.insert(b.begin(), b.end());
  if (all.empty()) return 0;

  std::unordered_set<FineKey, FineKeyHash> visited;
  visited.reserve(all.size());
  std::size_t max_cluster = 0;

  std::queue<FineKey> q;
  for (const auto& seed : all) {
    if (!visited.insert(seed).second) continue;
    std::size_t cluster = 0;
    q.push(seed);
    while (!q.empty()) {
      const FineKey cur = q.front();
      q.pop();
      ++cluster;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const FineKey nb(cur.x() + dx, cur.y() + dy, cur.z() + dz);
            if (all.count(nb) && visited.insert(nb).second) {
              q.push(nb);
            }
          }
        }
      }
    }
    max_cluster = std::max(max_cluster, cluster);
  }
  return max_cluster;
}

void DynamicMapUpdater::maybeScheduleCommit(double now_sec, bool frame_still) {
  const auto& cfg = options_.map_update;
  if (!cfg.enable || !canPersistMap() || !base_map_ || base_map_->empty()) return;
  if (commit_running_.load()) return;
  {
    std::lock_guard<std::mutex> lock(result_mutex_);
    if (pending_result_) return;
  }

  std::unordered_set<FineKey, FineKeyHash> pcd_occupied;
  std::unordered_set<FineKey, FineKeyHash> pcd_cleared;
  computeDirtySets(pcd_occupied, pcd_cleared);
  std::size_t total_pcd_dirty = pcd_occupied.size();
  for (const auto& key : pcd_cleared) total_pcd_dirty += !pcd_occupied.count(key);
  const bool has_pgm_retry = !pgm_retry_occupied_.empty() || !pgm_retry_cleared_.empty();
  if (total_pcd_dirty == 0 && !has_pgm_retry) {
    dirty_since_time_ = -1.0;
    return;
  }
  if (dirty_since_time_ < 0.0 || now_sec < dirty_since_time_) dirty_since_time_ = now_sec;
  if (now_sec < last_commit_time_) {
    last_commit_time_ = now_sec - cfg.commit_cooldown_sec;
  }

  if (now_sec - last_commit_time_ < cfg.commit_cooldown_sec) return;
  if (!frame_still && (now_sec - dirty_since_time_) < cfg.max_commit_defer_sec) return;

  const bool meets_total = static_cast<int>(total_pcd_dirty) >= cfg.min_changed_voxels;
  const bool meets_cluster =
      meets_total ||
      (total_pcd_dirty > 0 &&
       static_cast<int>(computeMaxClusterSize(pcd_occupied, pcd_cleared)) >= cfg.min_cluster_voxels);
  const bool meets_aged_small =
      cfg.max_uncommitted_age_sec > 0.0 && total_pcd_dirty > 0 && frame_still &&
      (now_sec - dirty_since_time_) >= cfg.max_uncommitted_age_sec;
  const bool sync_pcd_now = meets_total || meets_cluster || meets_aged_small;
  if (!sync_pcd_now && !has_pgm_retry) return;

  joinCommitThread();

  std::unordered_set<FineKey, FineKeyHash> newly_occupied = pgm_retry_occupied_;
  std::unordered_set<FineKey, FineKeyHash> newly_cleared = pgm_retry_cleared_;
  if (sync_pcd_now) {
    for (const auto& fk : pcd_cleared) {
      if (!pcd_occupied.count(fk)) {
        newly_occupied.erase(fk);
      }
      newly_cleared.insert(fk);
    }
    for (const auto& fk : pcd_occupied) {
      newly_occupied.insert(fk);
    }
  }

  CommitJob job;
  job.generation = ++generation_;
  job.map_dir = map_dir_;
  job.map_name = map_name_;
  job.options = options_;
  job.base_map = base_map_;
  job.base_fingerprint = base_fingerprint_;
  job.ground_grid = ground_grid_;
  job.sub_resolution = sub_resolution_;
  job.sub_inv_resolution = sub_inv_resolution_;
  job.l0_noise_filtered_keys = l0_noise_filtered_keys_;
  job.added_voxels = sync_pcd_now ? added_voxels_ : committed_added_voxels_;
  job.removed_subvoxels = sync_pcd_now ? removed_subvoxels_ : committed_removed_keys_;
  job.removed_l0_fine_keys = sync_pcd_now ? removed_l0_fine_keys_ : committed_removed_fine_keys_;
  job.newly_occupied = newly_occupied;
  job.newly_cleared = newly_cleared;
  job.sync_pcd = sync_pcd_now;
  job.rebuild_reloc_targets = sync_pcd_now;

  if (sync_pcd_now) {
    inflight_added_snapshot_ = added_voxels_;
    inflight_removed_snapshot_ = removed_subvoxels_;
    inflight_removed_fine_snapshot_ = removed_l0_fine_keys_;
    inflight_partial_l0_snapshot_ = partial_carved_l0_voxels_;
  }
  inflight_pgm_occupied_ = std::move(newly_occupied);
  inflight_pgm_cleared_ = std::move(newly_cleared);
  last_commit_time_ = now_sec;
  commit_running_.store(true);

  LOG(INFO) << " ---> [MapUpdate] launching background commit (gen=" << job.generation
            << ", sync_pcd=" << (job.sync_pcd ? "true" : "false")
            << ", dirty_add=" << job.newly_occupied.size()
            << ", dirty_carve=" << job.newly_cleared.size()
            << ", total_added=" << job.added_voxels.size()
            << ", total_carved=" << job.removed_subvoxels.size() << ")";

  commit_thread_ = std::thread([this, job = std::move(job)]() {
    CommitResult res;
    res.generation = job.generation;
    try {
      res = executeCommitJob(job);
    } catch (const std::exception& e) {
      LOG(ERROR) << " ---> [MapUpdate] background commit exception: " << e.what();
      res.success = false;
    } catch (...) {
      LOG(ERROR) << " ---> [MapUpdate] background commit unknown exception";
      res.success = false;
    }
    {
      std::lock_guard<std::mutex> lock(result_mutex_);
      pending_result_ = std::make_unique<CommitResult>(std::move(res));
    }
    commit_running_.store(false);
  });
}

bool DynamicMapUpdater::pollCommitResult(CommitResult& out) {
  std::unique_ptr<CommitResult> ready;
  {
    std::lock_guard<std::mutex> lock(result_mutex_);
    if (!pending_result_) return false;
    ready = std::move(pending_result_);
  }
  joinCommitThread();

  if (ready->generation != generation_) {
    // Stale commit superseded by resetToOrigin; ignore.
    return false;
  }
  if (!ready->success) {
    LOG(WARNING) << " ---> [MapUpdate] background commit failed (gen=" << ready->generation << ")";
    return false;
  }

  // Record the persisted PCD snapshot whenever global.pcd was synced, independently of PGM status.
  if (ready->pcd_synced) {
    committed_added_voxels_ = std::move(inflight_added_snapshot_);
    committed_removed_keys_ = std::move(inflight_removed_snapshot_);
    committed_removed_fine_keys_ = std::move(inflight_removed_fine_snapshot_);
    committed_partial_l0_voxels_ = std::move(inflight_partial_l0_snapshot_);
  }
  inflight_added_snapshot_.clear();
  inflight_removed_snapshot_.clear();
  inflight_removed_fine_snapshot_.clear();
  inflight_partial_l0_snapshot_.clear();

  if (ready->pgm_sync_pending) {
    for (const auto& fk : inflight_pgm_cleared_) {
      if (!inflight_pgm_occupied_.count(fk)) {
        pgm_retry_occupied_.erase(fk);
      }
      pgm_retry_cleared_.insert(fk);
    }
    for (const auto& fk : inflight_pgm_occupied_) {
      pgm_retry_occupied_.insert(fk);
    }
    LOG(WARNING) << " ---> [MapUpdate] commit gen=" << ready->generation
                 << " could not sync occupancy map; retaining "
                 << (pgm_retry_occupied_.size() + pgm_retry_cleared_.size())
                 << " cells for PGM retry";
  } else {
    pgm_retry_occupied_.clear();
    pgm_retry_cleared_.clear();
  }
  inflight_pgm_occupied_.clear();
  inflight_pgm_cleared_.clear();

  std::unordered_set<FineKey, FineKeyHash> rem_occ, rem_clr;
  computeDirtySets(rem_occ, rem_clr);
  if (rem_occ.empty() && rem_clr.empty() &&
      pgm_retry_occupied_.empty() && pgm_retry_cleared_.empty()) {
    dirty_since_time_ = -1.0;
  }

  out = std::move(*ready);
  return true;
}

bool DynamicMapUpdater::flushSyncIfNeeded(bool rebuild_reloc_targets, CommitResult* out_result,
                                          bool force_all_dirty) {
  const auto& cfg = options_.map_update;
  if (!cfg.enable || !canPersistMap() || !base_map_ || base_map_->empty()) return false;

  // Finish any running background commit and consume its result rather than discarding it.
  joinCommitThread();
  CommitResult completed_bg;
  const bool had_bg = pollCommitResult(completed_bg);

  std::unordered_set<FineKey, FineKeyHash> pcd_occupied;
  std::unordered_set<FineKey, FineKeyHash> pcd_cleared;
  computeDirtySets(pcd_occupied, pcd_cleared);
  std::unordered_set<FineKey, FineKeyHash> pcd_dirty_union = pcd_occupied;
  pcd_dirty_union.insert(pcd_cleared.begin(), pcd_cleared.end());
  const std::size_t total_pcd_dirty = pcd_dirty_union.size();
  const bool has_pgm_retry = !pgm_retry_occupied_.empty() || !pgm_retry_cleared_.empty();
  const bool meets_total = static_cast<int>(total_pcd_dirty) >= cfg.min_changed_voxels;
  const bool meets_cluster =
      total_pcd_dirty > 0 &&
      (meets_total ||
       static_cast<int>(computeMaxClusterSize(pcd_occupied, pcd_cleared)) >= cfg.min_cluster_voxels);
  const bool sync_pcd_now = meets_total || meets_cluster || (force_all_dirty && total_pcd_dirty > 0);
  if (!sync_pcd_now && !has_pgm_retry) {
    if (had_bg && out_result) {
      *out_result = std::move(completed_bg);
    }
    return had_bg;
  }

  std::unordered_set<FineKey, FineKeyHash> newly_occupied = pgm_retry_occupied_;
  std::unordered_set<FineKey, FineKeyHash> newly_cleared = pgm_retry_cleared_;
  if (sync_pcd_now) {
    for (const auto& fk : pcd_cleared) {
      if (!pcd_occupied.count(fk)) {
        newly_occupied.erase(fk);
      }
      newly_cleared.insert(fk);
    }
    for (const auto& fk : pcd_occupied) {
      newly_occupied.insert(fk);
    }
  }

  CommitJob job;
  job.generation = ++generation_;
  job.map_dir = map_dir_;
  job.map_name = map_name_;
  job.options = options_;
  job.base_map = base_map_;
  job.base_fingerprint = base_fingerprint_;
  job.ground_grid = ground_grid_;
  job.sub_resolution = sub_resolution_;
  job.sub_inv_resolution = sub_inv_resolution_;
  job.l0_noise_filtered_keys = l0_noise_filtered_keys_;
  job.added_voxels = sync_pcd_now ? added_voxels_ : committed_added_voxels_;
  job.removed_subvoxels = sync_pcd_now ? removed_subvoxels_ : committed_removed_keys_;
  job.removed_l0_fine_keys = sync_pcd_now ? removed_l0_fine_keys_ : committed_removed_fine_keys_;
  job.newly_occupied = std::move(newly_occupied);
  job.newly_cleared = std::move(newly_cleared);
  job.sync_pcd = sync_pcd_now;
  job.rebuild_reloc_targets = sync_pcd_now && rebuild_reloc_targets && (out_result != nullptr);

  LOG(INFO) << " ---> [MapUpdate] synchronous flush (pcd_dirty=" << total_pcd_dirty
            << ", sync_pcd=" << (job.sync_pcd ? "true" : "false")
            << ", pgm_retry=" << (has_pgm_retry ? "true" : "false")
            << ", rebuild_targets=" << (job.rebuild_reloc_targets ? "true" : "false") << ")";
  CommitResult res = executeCommitJob(job);
  if (!res.success) {
    if (had_bg && out_result) {
      *out_result = std::move(completed_bg);
    }
    return had_bg;
  }

  if (job.sync_pcd) {
    committed_added_voxels_ = added_voxels_;
    committed_removed_keys_ = removed_subvoxels_;
    committed_removed_fine_keys_ = removed_l0_fine_keys_;
    committed_partial_l0_voxels_ = partial_carved_l0_voxels_;
  } else if (had_bg) {
    // Preserve PCD and targets rebuilt by the completed background commit on a pure PGM-retry flush.
    if (completed_bg.pcd_synced) {
      res.pcd_synced = true;
      res.updated_map = completed_bg.updated_map;
      res.added_voxels = completed_bg.added_voxels;
      res.removed_voxels = completed_bg.removed_voxels;
    }
    if (!res.ndt && completed_bg.ndt) res.ndt = completed_bg.ndt;
    if (!res.genz && completed_bg.genz) res.genz = std::move(completed_bg.genz);
    if (!res.fc && completed_bg.fc) res.fc = std::move(completed_bg.fc);
    if (!res.kiss && completed_bg.kiss) res.kiss = std::move(completed_bg.kiss);
    if (completed_bg.reloc_targets_rebuilt) res.reloc_targets_rebuilt = true;
  }

  if (!res.pgm_updated && had_bg && completed_bg.pgm_updated) {
    res.pgm_updated = true;
    res.map_yaml_path = completed_bg.map_yaml_path;
  }

  if (res.pgm_sync_pending) {
    pgm_retry_occupied_ = job.newly_occupied;
    pgm_retry_cleared_ = job.newly_cleared;
    LOG(WARNING) << " ---> [MapUpdate] synchronous flush could not sync occupancy map;"
                 << " retaining " << (pgm_retry_occupied_.size() + pgm_retry_cleared_.size())
                 << " cells for PGM retry";
  } else {
    pgm_retry_occupied_.clear();
    pgm_retry_cleared_.clear();
    std::unordered_set<FineKey, FineKeyHash> rem_occ, rem_clr;
    computeDirtySets(rem_occ, rem_clr);
    if (rem_occ.empty() && rem_clr.empty()) {
      dirty_since_time_ = -1.0;
    }
  }
  if (out_result) {
    *out_result = std::move(res);
  }
  return true;
}

CloudPtr DynamicMapUpdater::synthesizePersistentMap(const CommitJob& job) {
  CloudPtr out(new PointCloudType());
  if (!job.base_map) return out;

  std::size_t extra_pts = 0;
  for (const auto& [fk, vox] : job.added_voxels) {
    extra_pts += std::max<std::size_t>(1, vox.fine_points.size());
  }
  out->points.reserve(job.base_map->size() + extra_pts);

  for (const auto& pt : job.base_map->points) {
    const V3 v(pt.x, pt.y, pt.z);
    if (!v.allFinite()) continue;
    const FineKey fk = (v * job.sub_inv_resolution).array().floor().cast<int>();
    if (job.removed_subvoxels.count(fk) || job.l0_noise_filtered_keys.count(fk)) continue;
    if (!job.removed_l0_fine_keys.empty() && job.removed_l0_fine_keys.count({fk, toFineSampleKey(v)})) {
      continue;
    }
    out->points.push_back(pt);
  }

  for (const auto& [fk, vox] : job.added_voxels) {
    if (!vox.fine_points.empty()) {
      for (const auto& fp : vox.fine_points) {
        PointType p;
        p.x = static_cast<float>(fp.x());
        p.y = static_cast<float>(fp.y());
        p.z = static_cast<float>(fp.z());
        p.intensity = 100.0f;
        out->points.push_back(p);
      }
    } else {
      PointType p;
      p.x = static_cast<float>(vox.centroid.x());
      p.y = static_cast<float>(vox.centroid.y());
      p.z = static_cast<float>(vox.centroid.z());
      p.intensity = 100.0f;
      out->points.push_back(p);
    }
  }

  out->width = static_cast<uint32_t>(out->points.size());
  out->height = 1;
  out->is_dense = true;
  return out;
}

bool DynamicMapUpdater::ensureOriginBackup(const std::string& map_dir,
                                           const std::string& map_name) {
  const fs::path patch_dir = patchDirPath(map_dir);
  std::error_code ec;
  fs::create_directories(patch_dir, ec);
  if (ec) {
    LOG(ERROR) << " ---> [MapUpdate] failed to create backup dir: " << patch_dir.string();
    return false;
  }

  const fs::path cur_pcd = fs::path(map_dir) / map_name;
  const fs::path orig_pcd = originPcdPath(map_dir, map_name);
  const bool has_orig_pcd = fs::exists(orig_pcd, ec);
  if (ec) return false;
  if (has_orig_pcd) {
    // Factory snapshot was already captured before the first commit; never overwrite
    // occupancy origin backups with files generated on later commits.
    return true;
  }

  const fs::path cur_pgm = fs::path(map_dir) / "map.pgm";
  const fs::path orig_pgm = patch_dir / "map.origin.pgm";
  const fs::path absent_pgm = patch_dir / "map.origin.pgm.absent";
  const bool has_cur_pgm = fs::exists(cur_pgm, ec);
  if (ec) return false;
  if (has_cur_pgm) {
    if (!copyFileAtomic(cur_pgm, orig_pgm)) {
      LOG(ERROR) << " ---> [MapUpdate] failed to back up map.origin.pgm";
      return false;
    }
    std::error_code rm_ec;
    fs::remove(absent_pgm, rm_ec);
  } else {
    std::error_code rm_ec;
    fs::remove(orig_pgm, rm_ec);
    if (!writeSentinelFile(absent_pgm)) {
      LOG(ERROR) << " ---> [MapUpdate] failed to record map.origin.pgm.absent";
      return false;
    }
  }

  const fs::path cur_yaml = fs::path(map_dir) / "map.yaml";
  const fs::path orig_yaml = patch_dir / "map.origin.yaml";
  const fs::path absent_yaml = patch_dir / "map.origin.yaml.absent";
  const bool has_cur_yaml = fs::exists(cur_yaml, ec);
  if (ec) return false;
  if (has_cur_yaml) {
    if (!copyFileAtomic(cur_yaml, orig_yaml)) {
      LOG(ERROR) << " ---> [MapUpdate] failed to back up map.origin.yaml";
      return false;
    }
    std::error_code rm_ec;
    fs::remove(absent_yaml, rm_ec);
  } else {
    std::error_code rm_ec;
    fs::remove(orig_yaml, rm_ec);
    if (!writeSentinelFile(absent_yaml)) {
      LOG(ERROR) << " ---> [MapUpdate] failed to record map.origin.yaml.absent";
      return false;
    }
  }

  if (!copyFileAtomic(cur_pcd, orig_pcd)) {
    LOG(ERROR) << " ---> [MapUpdate] failed to back up origin PCD to " << orig_pcd.string();
    return false;
  }
  LOG(INFO) << " ---> [MapUpdate] backed up factory origin map to " << orig_pcd.string();
  return true;
}

bool DynamicMapUpdater::writePcdAtomic(const std::string& target_path,
                                       const PointCloudType& cloud, const char* marker) {
  const TemporaryFile stage(target_path);
  if (stage.path.empty() || pcl::io::savePCDFileBinary(stage.path.string(), cloud) != 0) return false;
  // PCL writes a descriptive comment on line one. Preserve its byte length
  // so the binary DATA payload retains its offset.
  std::fstream file(stage.path, std::ios::in | std::ios::out | std::ios::binary);
  std::string first_line;
  if (!std::getline(file, first_line) || first_line.empty() || first_line[0] != '#' ||
      first_line.size() < std::strlen(marker)) return false;
  std::string comment(marker);
  comment.resize(first_line.size(), ' ');
  file.seekp(0);
  file.write(comment.data(), comment.size());
  file.close();
  if (!file) return false;
  PointCloudType written;
  if (pcl::io::loadPCDFile<PointType>(stage.path.string(), written) != 0 ||
      written.size() != cloud.size()) return false;
  bool has_geometry = false;
  for (std::size_t i = 0; i < written.size(); ++i) {
    const auto& point = written[i];
    const auto& expected = cloud[i];
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
        point.x != expected.x || point.y != expected.y || point.z != expected.z ||
        std::memcmp(&point.intensity, &expected.intensity, sizeof(float)) != 0) return false;
    has_geometry |= point.x != 0 || point.y != 0 || point.z != 0;
  }
  std::error_code ec;
  const auto permissions = fs::status(target_path, ec).permissions();
  if (ec) return false;
  fs::permissions(stage.path, permissions & fs::perms::all, ec);
  return has_geometry && !ec && replaceFileAtomic(stage.path, target_path);
}

bool DynamicMapUpdater::writePatchStateAtomic(const CommitJob& job, const std::string& path) {
  const fs::path patch_dir = patchDirPath(job.map_dir);
  std::error_code ec;
  fs::create_directories(patch_dir, ec);
  if (ec) return false;

  const fs::path dst(path);
  const TemporaryFile stage(dst);
  if (stage.path.empty()) return false;

  std::vector<std::uint8_t> buf;
  buf.reserve(64 + job.removed_subvoxels.size() * 12 + job.removed_l0_fine_keys.size() * 24 +
              job.added_voxels.size() * 64);

  auto append_bytes = [&](const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    buf.insert(buf.end(), p, p + n);
  };
  auto append_u32 = [&](std::uint32_t v) { append_bytes(&v, sizeof(v)); };
  auto append_u64 = [&](std::uint64_t v) { append_bytes(&v, sizeof(v)); };
  auto append_i32 = [&](std::int32_t v) { append_bytes(&v, sizeof(v)); };
  auto append_f32 = [&](float v) { append_bytes(&v, sizeof(v)); };
  auto append_v3 = [&](const V3& v) {
    append_f32(static_cast<float>(v.x()));
    append_f32(static_cast<float>(v.y()));
    append_f32(static_cast<float>(v.z()));
  };

  constexpr char kMagic[8] = {'S', 'L', 'I', 'O', 'P', 'A', 'T', '1'};
  append_bytes(kMagic, 8);
  append_u32(2u);
  append_u64(job.base_fingerprint);
  append_u64(job.base_map ? static_cast<std::uint64_t>(job.base_map->size()) : 0ull);
  append_f32(job.sub_resolution);

  append_u64(static_cast<std::uint64_t>(job.removed_subvoxels.size()));
  for (const auto& fk : job.removed_subvoxels) {
    append_i32(fk.x());
    append_i32(fk.y());
    append_i32(fk.z());
  }

  append_u64(static_cast<std::uint64_t>(job.removed_l0_fine_keys.size()));
  for (const auto& key : job.removed_l0_fine_keys) {
    for (const auto* coords : {&key.sub_key, &key.sample_key}) {
      append_i32(coords->x());
      append_i32(coords->y());
      append_i32(coords->z());
    }
  }

  append_u64(static_cast<std::uint64_t>(job.added_voxels.size()));
  for (const auto& [fk, vox] : job.added_voxels) {
    append_i32(fk.x());
    append_i32(fk.y());
    append_i32(fk.z());
    append_u64(vox.revision);
    append_v3(vox.centroid);
    append_u32(static_cast<std::uint32_t>(vox.fine_points.size()));
    for (const auto& fp : vox.fine_points) {
      append_v3(fp);
    }
  }

  const std::uint64_t crc = fnv1aUpdate(14695981039346656037ull, buf.data(), buf.size());
  append_u64(crc);

  {
    std::ofstream ofs(stage.path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.close();
    if (!ofs.good()) return false;
  }
  const auto permissions = fs::status(fs::path(job.map_dir) / job.map_name, ec).permissions();
  if (ec) return false;
  fs::permissions(stage.path, permissions & fs::perms::all, ec);
  if (ec) return false;
  return replaceFileAtomic(stage.path, dst);
}

bool DynamicMapUpdater::loadPatchStateFile(const std::string& src, std::uint64_t expected_fp, std::size_t expected_pts) {
  std::error_code ec;
  if (!fs::exists(src, ec) || ec) return false;

  std::ifstream ifs(src, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamsize total_sz = ifs.tellg();
  if (total_sz < 40 || total_sz > 256 * 1024 * 1024) return false;
  ifs.seekg(0, std::ios::beg);

  std::vector<std::uint8_t> buf(static_cast<std::size_t>(total_sz));
  ifs.read(reinterpret_cast<char*>(buf.data()), total_sz);
  if (!ifs.good() && !ifs.eof()) return false;
  if (static_cast<std::size_t>(ifs.gcount()) != buf.size()) return false;

  const std::size_t payload_len = buf.size() - sizeof(std::uint64_t);
  std::uint64_t stored_crc = 0;
  std::memcpy(&stored_crc, buf.data() + payload_len, sizeof(stored_crc));
  const std::uint64_t calc_crc = fnv1aUpdate(14695981039346656037ull, buf.data(), payload_len);
  if (stored_crc != calc_crc) {
    LOG(WARNING) << " ---> [MapUpdate] patch state checksum mismatch: " << src;
    return false;
  }

  std::size_t pos = 0;
  auto read_bytes = [&](void* out, std::size_t n) -> bool {
    if (pos + n > payload_len) return false;
    std::memcpy(out, buf.data() + pos, n);
    pos += n;
    return true;
  };
  auto read_u32 = [&](std::uint32_t& v) { return read_bytes(&v, sizeof(v)); };
  auto read_u64 = [&](std::uint64_t& v) { return read_bytes(&v, sizeof(v)); };
  auto read_i32 = [&](std::int32_t& v) { return read_bytes(&v, sizeof(v)); };
  auto read_f32 = [&](float& v) { return read_bytes(&v, sizeof(v)); };
  auto read_v3 = [&](V3& v) {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (!read_f32(x) || !read_f32(y) || !read_f32(z)) return false;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    v = V3(x, y, z);
    return true;
  };

  char magic[8] = {};
  std::uint32_t ver = 0;
  std::uint64_t fp = 0, n_pts = 0;
  float stored_sub_res = 0.0f;
  if (!read_bytes(magic, 8) || std::memcmp(magic, "SLIOPAT1", 8) != 0) return false;
  if (!read_u32(ver) || (ver != 1u && ver != 2u)) return false;
  if (!read_u64(fp) || !read_u64(n_pts) || !read_f32(stored_sub_res)) return false;
  if (fp != expected_fp || n_pts != static_cast<std::uint64_t>(expected_pts)) {
    LOG(WARNING) << " ---> [MapUpdate] patch state origin fingerprint mismatch; ignoring stale patch";
    return false;
  }
  if (std::abs(stored_sub_res - sub_resolution_) > 1e-3f) {
    LOG(WARNING) << " ---> [MapUpdate] patch state resolution mismatch (" << stored_sub_res
                 << " vs " << sub_resolution_ << "); ignoring";
    return false;
  }

  std::uint64_t n_rem_sub = 0;
  if (!read_u64(n_rem_sub) || n_rem_sub > 10000000ull) return false;
  std::unordered_set<FineKey, FineKeyHash> rem_sub;
  rem_sub.reserve(static_cast<std::size_t>(n_rem_sub) + 8);
  for (std::uint64_t i = 0; i < n_rem_sub; ++i) {
    std::int32_t x = 0, y = 0, z = 0;
    if (!read_i32(x) || !read_i32(y) || !read_i32(z)) return false;
    const FineKey fk(x, y, z);
    if (!l0_protected_keys_.count(fk)) rem_sub.insert(fk);
  }

  std::uint64_t n_rem_fine = 0;
  if (!read_u64(n_rem_fine) || n_rem_fine > 20000000ull) return false;
  RemovedSamples rem_fine;
  std::unordered_set<FineKey, FineKeyHash> legacy_samples;
  for (std::uint64_t i = 0; i < n_rem_fine; ++i) {
    std::int32_t x = 0, y = 0, z = 0;
    if (!read_i32(x) || !read_i32(y) || !read_i32(z)) return false;
    const FineKey key(x, y, z);
    if (ver == 1u) {
      legacy_samples.insert(key);
      continue;
    }
    if (!read_i32(x) || !read_i32(y) || !read_i32(z)) return false;
    if (!l0_protected_keys_.count(key)) rem_fine.insert({key, FineKey(x, y, z)});
  }
  if (!legacy_samples.empty()) {
    // Version 1 did not preserve ownership. Restore ambiguous geometry from L0.
    std::unordered_map<FineKey, FineKey, FineKeyHash> owners;
    std::unordered_set<FineKey, FineKeyHash> ambiguous;
    for (const auto& [fk, samples] : l0_fine_samples_) {
      for (const auto& sample : samples) {
        if (!legacy_samples.count(sample.sample_key)) continue;
        if (!owners.try_emplace(sample.sample_key, fk).second) ambiguous.insert(sample.sample_key);
      }
    }
    for (const auto& [sk, fk] : owners) {
      if (!ambiguous.count(sk) && !l0_protected_keys_.count(fk)) rem_fine.insert({fk, sk});
    }
  }

  std::uint64_t n_added = 0;
  if (!read_u64(n_added) || n_added > 10000000ull) return false;
  std::unordered_map<FineKey, AddedVoxel, FineKeyHash> added;
  added.reserve(static_cast<std::size_t>(n_added) + 8);
  std::uint64_t max_rev = 0;
  for (std::uint64_t i = 0; i < n_added; ++i) {
    std::int32_t x = 0, y = 0, z = 0;
    std::uint64_t rev = 0;
    V3 cent = V3::Zero();
    std::uint32_t n_fp = 0;
    if (!read_i32(x) || !read_i32(y) || !read_i32(z)) return false;
    if (!read_u64(rev) || !read_v3(cent) || !read_u32(n_fp) || n_fp > 32u) return false;
    AddedVoxel vox;
    vox.revision = rev;
    vox.centroid = cent;
    vox.fine_points.reserve(n_fp);
    for (std::uint32_t j = 0; j < n_fp; ++j) {
      V3 fp_pt = V3::Zero();
      if (!read_v3(fp_pt)) return false;
      vox.fine_points.push_back(fp_pt);
    }
    max_rev = std::max(max_rev, rev);
    added.emplace(FineKey(x, y, z), std::move(vox));
  }
  if (pos != payload_len) return false;

  removed_subvoxels_ = std::move(rem_sub);
  removed_l0_fine_keys_ = std::move(rem_fine);
  added_voxels_ = std::move(added);
  partial_carved_l0_voxels_.clear();
  for (const auto& [fk, samples] : l0_fine_samples_) {
    if (removed_subvoxels_.count(fk) || l0_protected_keys_.count(fk)) continue;
    bool any_removed = false;
    bool any_alive = false;
    for (const auto& s : samples) {
      if (removed_l0_fine_keys_.count({fk, s.sample_key})) any_removed = true;
      else any_alive = true;
    }
    if (any_removed && any_alive) {
      partial_carved_l0_voxels_[fk] = ++max_rev;
    }
  }
  next_voxel_revision_ = max_rev;
  committed_added_voxels_ = added_voxels_;
  committed_removed_keys_ = removed_subvoxels_;
  committed_removed_fine_keys_ = removed_l0_fine_keys_;
  committed_partial_l0_voxels_ = partial_carved_l0_voxels_;
  return true;
}

bool DynamicMapUpdater::restorePersistedSession(CloudPtr& effective_map) {
  PatchSlot slot;
  if (!readPatchSlot(fs::path(map_dir_) / map_name_, slot)) {
    effective_map.reset();
    return false;
  }
  auto missing_origin = [&]() {
    if (slot != PatchSlot::legacy) effective_map.reset();
    return false;
  };
  const fs::path orig_pcd = originPcdPath(map_dir_, map_name_);
  std::error_code ec;
  if (!fs::exists(orig_pcd, ec) || ec) {
    return missing_origin();
  }

  CloudPtr origin_cloud(new PointCloudType());
  if (pcl::io::loadPCDFile<PointType>(orig_pcd.string(), *origin_cloud) == -1) {
    LOG(WARNING) << " ---> [MapUpdate] failed to read factory origin backup " << orig_pcd.string()
                 << "; keeping live global.pcd as base";
    return missing_origin();
  }
  std::vector<int> nan_idx;
  origin_cloud->is_dense = false;
  pcl::removeNaNFromPointCloud(*origin_cloud, *origin_cloud, nan_idx);
  if (origin_cloud->empty()) return missing_origin();

  // Always anchor L0 on the immutable factory origin map rather than a mutated global.pcd.
  setBaseMap(origin_cloud);

  if (loadPatchStateFile(selectedPatchPath(map_dir_, map_name_, slot).string(), base_fingerprint_, base_map_->size())) {
    CommitJob synth;
    synth.base_map = base_map_;
    synth.sub_inv_resolution = sub_inv_resolution_;
    synth.l0_noise_filtered_keys = l0_noise_filtered_keys_;
    synth.added_voxels = added_voxels_;
    synth.removed_subvoxels = removed_subvoxels_;
    synth.removed_l0_fine_keys = removed_l0_fine_keys_;
    effective_map = synthesizePersistentMap(synth);
    LOG(INFO) << " ---> [MapUpdate] restored factory L0 (" << base_map_->size()
              << " pts) + persisted L1 patch (+L1=" << added_voxels_.size()
              << ", -L0=" << removed_subvoxels_.size() << ")";
    return true;
  }

  if (slot != PatchSlot::legacy) {
    LOG(ERROR) << " ---> [MapUpdate] committed patch is missing or invalid";
    effective_map.reset();
    return false;
  }

  // Legacy migration fallback: `origin.pcd` exists from a prior version without `.patch.bin`.
  // Recover L1 additions and L0 deletions conservatively relative to `origin_cloud` so L1 points
  // in `effective_map` do not masquerade as L0 anchors.
  if (effective_map && !effective_map->empty()) {
    std::unordered_set<FineKey, FineKeyHash> live_keys;
    live_keys.reserve(effective_map->size() / 2 + 16);
    std::unordered_map<FineKey, VV3, FineKeyHash> extra_samples;

    for (const auto& pt : effective_map->points) {
      const V3 v(pt.x, pt.y, pt.z);
      if (!v.allFinite()) continue;
      const FineKey fk = (v * sub_inv_resolution_).array().floor().cast<int>();
      live_keys.insert(fk);
      if (!l0_centroids_.count(fk)) {
        mergeFineSample(extra_samples[fk], v);
      }
    }

    added_voxels_.clear();
    removed_subvoxels_.clear();
    for (auto& [fk, fps] : extra_samples) {
      if (fps.empty()) continue;
      AddedVoxel av;
      av.revision = ++next_voxel_revision_;
      V3 sum = V3::Zero();
      for (const auto& p : fps) sum += p;
      av.centroid = sum / static_cast<scalar>(fps.size());
      av.fine_points = std::move(fps);
      added_voxels_.emplace(fk, std::move(av));
    }
    for (const auto& [fk, cent] : l0_centroids_) {
      if (!l0_protected_keys_.count(fk) && !live_keys.count(fk)) {
        removed_subvoxels_.insert(fk);
      }
    }
    committed_added_voxels_ = added_voxels_;
    committed_removed_keys_ = removed_subvoxels_;
    LOG(INFO) << " ---> [MapUpdate] migrated legacy patched map against factory L0 (+L1="
              << added_voxels_.size() << ", -L0=" << removed_subvoxels_.size() << ")";
  }
  return true;
}

DynamicMapUpdater::PgmSyncStatus DynamicMapUpdater::syncPgmMap(const CommitJob& job,
                                                              const PointCloudType& updated_map,
                                                              std::string& out_yaml_path) {
  const auto& pgm_cfg = job.options.map_update.pgm;
  if (!pgm_cfg.enable) return PgmSyncStatus::kDisabled;

  const fs::path dir(job.map_dir);
  const fs::path patch_dir = patchDirPath(job.map_dir);
  const fs::path pgm_path = dir / "map.pgm";
  const fs::path yaml_path = dir / "map.yaml";

  const float z_min = static_cast<float>(pgm_cfg.z_min);
  const float z_max = static_cast<float>(pgm_cfg.z_max);
  const float sub_res = 1.0f / job.sub_inv_resolution;

  std::error_code ec;
  const bool has_pgm = fs::exists(pgm_path, ec);
  if (ec) return PgmSyncStatus::kFailed;
  const bool has_yaml = fs::exists(yaml_path, ec);
  if (ec) return PgmSyncStatus::kFailed;
  const bool pgm_was_absent = fs::exists(patch_dir / "map.origin.pgm.absent", ec);
  if (ec) return PgmSyncStatus::kFailed;
  const bool yaml_was_absent = fs::exists(patch_dir / "map.origin.yaml.absent", ec);
  if (ec) return PgmSyncStatus::kFailed;
  const bool generated_from_absent =
      pgm_cfg.create_if_missing && pgm_was_absent && yaml_was_absent;

  if (has_pgm != has_yaml) {
    if (!generated_from_absent) {
      LOG(WARNING) << " ---> [MapUpdate] incomplete existing occupancy map (pgm=" << has_pgm
                   << ", yaml=" << has_yaml << "); skipping PGM sync";
      return PgmSyncStatus::kSkipped;
    }
    LOG(WARNING) << " ---> [MapUpdate] incomplete generated occupancy map (pgm=" << has_pgm
                 << ", yaml=" << has_yaml << "); regenerating missing pair";
  }

  if (has_pgm && has_yaml) {
    MapYamlMeta meta;
    PgmImage img;
    const FileLoadStatus yaml_st = parseMapYaml(yaml_path, meta);
    const FileLoadStatus pgm_st =
        (yaml_st == FileLoadStatus::kOk) ? readPgmFile(pgm_path, img) : FileLoadStatus::kOk;
    if (yaml_st == FileLoadStatus::kIoError || pgm_st == FileLoadStatus::kIoError) {
      LOG(WARNING) << " ---> [MapUpdate] I/O error reading map.pgm/map.yaml; deferring PGM sync";
      return PgmSyncStatus::kFailed;
    }
    if (yaml_st != FileLoadStatus::kOk || pgm_st != FileLoadStatus::kOk) {
      if (!generated_from_absent) {
        LOG(WARNING) << " ---> [MapUpdate] failed to parse existing map.pgm/map.yaml; skipping PGM sync";
        return PgmSyncStatus::kSkipped;
      }
      LOG(WARNING) << " ---> [MapUpdate] corrupted generated map.pgm/map.yaml; regenerating from scratch";
    } else {
      const uint8_t occ_val = (meta.negate == 1) ? 254 : 0;
      const uint8_t free_val = (meta.negate == 1) ? 0 : 254;
      const double inv_res = 1.0 / meta.resolution;
      const double cos_yaw = std::cos(meta.origin_yaw);
      const double sin_yaw = std::sin(meta.origin_yaw);
      const bool rotated = std::abs(meta.origin_yaw) > 1e-6;
      const auto world_to_uv = [&](double wx, double wy) -> std::pair<double, double> {
        const double dx = wx - meta.origin_x;
        const double dy = wy - meta.origin_y;
        return {cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy};
      };

      // 1. Clear pixels intersecting newly carved 3D obstacle footprints (preserving GIMP virtual
      //    walls elsewhere) and record every cleared pixel index so all surviving obstacles
      //    sharing those pixels are re-projected regardless of occupancy resolution or rotation.
      std::unordered_set<std::size_t> dirty_pixels;
      dirty_pixels.reserve(job.newly_cleared.size() * 4 + 16);

      constexpr double kEdgeInset = 1e-5;
      for (const auto& fk : job.newly_cleared) {
        const double x0 = fk.x() * sub_res + kEdgeInset;
        const double x1 = (fk.x() + 1) * sub_res - kEdgeInset;
        const double y0 = fk.y() * sub_res + kEdgeInset;
        const double y1 = (fk.y() + 1) * sub_res - kEdgeInset;
        if (x0 >= x1 || y0 >= y1) continue;

        const auto [u00, v00] = world_to_uv(x0, y0);
        const auto [u10, v10] = world_to_uv(x1, y0);
        const auto [u01, v01] = world_to_uv(x0, y1);
        const auto [u11, v11] = world_to_uv(x1, y1);
        const double min_u = std::min({u00, u10, u01, u11});
        const double max_u = std::max({u00, u10, u01, u11});
        const double min_v = std::min({v00, v10, v01, v11});
        const double max_v = std::max({v00, v10, v01, v11});

        const int ix0 = std::max(0, static_cast<int>(std::floor(min_u * inv_res)));
        const int ix1 = std::min(img.width - 1, static_cast<int>(std::floor(max_u * inv_res)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(min_v * inv_res)));
        const int iy1 = std::min(img.height - 1, static_cast<int>(std::floor(max_v * inv_res)));

        for (int iy = iy0; iy <= iy1; ++iy) {
          const int row = img.height - 1 - iy;
          const double va = static_cast<double>(iy) * meta.resolution;
          const double vb = static_cast<double>(iy + 1) * meta.resolution;
          for (int ix = ix0; ix <= ix1; ++ix) {
            if (rotated) {
              // Exact 2D Separating Axis Theorem overlap test between pixel [ua, ub] x [va, vb]
              // in grid space and inset sub-voxel [x0, x1] x [y0, y1] in world space.
              const double ua = static_cast<double>(ix) * meta.resolution;
              const double ub = static_cast<double>(ix + 1) * meta.resolution;
              const double px_min_x = meta.origin_x + std::min(cos_yaw * ua, cos_yaw * ub) +
                                      std::min(-sin_yaw * va, -sin_yaw * vb);
              const double px_max_x = meta.origin_x + std::max(cos_yaw * ua, cos_yaw * ub) +
                                      std::max(-sin_yaw * va, -sin_yaw * vb);
              if (px_max_x < x0 || px_min_x > x1) continue;
              const double px_min_y = meta.origin_y + std::min(sin_yaw * ua, sin_yaw * ub) +
                                      std::min(cos_yaw * va, cos_yaw * vb);
              const double px_max_y = meta.origin_y + std::max(sin_yaw * ua, sin_yaw * ub) +
                                      std::max(cos_yaw * va, cos_yaw * vb);
              if (px_max_y < y0 || px_min_y > y1) continue;
            }
            const std::size_t px_idx = static_cast<std::size_t>(row) * img.width + ix;
            img.pixels[px_idx] = free_val;
            dirty_pixels.insert(px_idx);
          }
        }
      }

      // 2. Build 2D dirty XY neighborhood around newly cleared & newly occupied sub-voxels,
      //    then re-project all persistent obstacle points (z_min <= z - z_ground <= z_max) falling
      //    either in that neighborhood OR inside any cleared pixel.
      std::unordered_set<Eigen::Vector2i, Grid2DHash> dirty_xy;
      for (const auto& fk : job.newly_cleared) {
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            dirty_xy.emplace(fk.x() + dx, fk.y() + dy);
      }
      for (const auto& fk : job.newly_occupied) {
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            dirty_xy.emplace(fk.x() + dx, fk.y() + dy);
      }

      for (const auto& pt : updated_map.points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        const auto [u, v] = world_to_uv(pt.x, pt.y);
        const int ix = static_cast<int>(std::floor(u * inv_res));
        const int iy = static_cast<int>(std::floor(v * inv_res));
        if (ix < 0 || ix >= img.width || iy < 0 || iy >= img.height) continue;
        const std::size_t px_idx = static_cast<std::size_t>(img.height - 1 - iy) * img.width + ix;
        const Eigen::Vector2i k2(static_cast<int>(std::floor(pt.x * job.sub_inv_resolution)),
                                 static_cast<int>(std::floor(pt.y * job.sub_inv_resolution)));
        if (!dirty_pixels.count(px_idx) && !dirty_xy.count(k2)) continue;
        const float h = pt.z - job.ground_grid.query(pt.x, pt.y);
        if (h < z_min || h > z_max) continue;

        img.pixels[px_idx] = occ_val;
      }

      if (!writePgmAtomic(patch_dir, pgm_path, img)) return PgmSyncStatus::kFailed;
      out_yaml_path = yaml_path.string();
      return PgmSyncStatus::kUpdated;
    }
  }

  if (!pgm_cfg.create_if_missing || updated_map.empty()) return PgmSyncStatus::kSkipped;

  // Generate fresh map.pgm + map.yaml when absent.
  const double res = std::max(0.01, pgm_cfg.resolution);
  const double inv_res = 1.0 / res;
  double min_x = std::numeric_limits<double>::max();
  double max_x = std::numeric_limits<double>::lowest();
  double min_y = std::numeric_limits<double>::max();
  double max_y = std::numeric_limits<double>::lowest();
  for (const auto& pt : updated_map.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) continue;
    min_x = std::min<double>(min_x, pt.x);
    max_x = std::max<double>(max_x, pt.x);
    min_y = std::min<double>(min_y, pt.y);
    max_y = std::max<double>(max_y, pt.y);
  }
  if (min_x > max_x || min_y > max_y) return PgmSyncStatus::kSkipped;

  constexpr double kPad = 1.0;
  const double origin_x = min_x - kPad;
  const double origin_y = min_y - kPad;
  const int width = static_cast<int>(std::ceil((max_x + kPad - origin_x) * inv_res));
  const int height = static_cast<int>(std::ceil((max_y + kPad - origin_y) * inv_res));
  if (width <= 0 || height <= 0 || width > 20000 || height > 20000) {
    return PgmSyncStatus::kSkipped;
  }

  PgmImage img;
  img.width = width;
  img.height = height;
  img.pixels.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 205);

  // Mark observed floor neighborhood as free (254), then obstacle band as occupied (0).
  for (const auto& pt : updated_map.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
    const float h = pt.z - job.ground_grid.query(pt.x, pt.y);
    const int ix = static_cast<int>(std::floor((pt.x - origin_x) * inv_res));
    const int iy = static_cast<int>(std::floor((pt.y - origin_y) * inv_res));
    if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;
    if (std::abs(h) <= 0.20f) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = ix + dx;
          const int ny = iy + dy;
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          auto& px = img.pixels[static_cast<std::size_t>(height - 1 - ny) * width + nx];
          if (px == 205) px = 254;
        }
      }
    }
  }
  for (const auto& pt : updated_map.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
    const float h = pt.z - job.ground_grid.query(pt.x, pt.y);
    if (h < z_min || h > z_max) continue;
    const int ix = static_cast<int>(std::floor((pt.x - origin_x) * inv_res));
    const int iy = static_cast<int>(std::floor((pt.y - origin_y) * inv_res));
    if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;
    img.pixels[static_cast<std::size_t>(height - 1 - iy) * width + ix] = 0;
  }

  if (!writePgmAtomic(patch_dir, pgm_path, img)) return PgmSyncStatus::kFailed;
  if (!writeMapYamlAtomic(patch_dir, yaml_path, res, origin_x, origin_y)) {
    std::error_code rm_ec;
    fs::remove(pgm_path, rm_ec);
    return PgmSyncStatus::kFailed;
  }
  out_yaml_path = yaml_path.string();
  return PgmSyncStatus::kUpdated;
}

DynamicMapUpdater::CommitResult DynamicMapUpdater::executeCommitJob(const CommitJob& job) {
  const auto t0 = std::chrono::steady_clock::now();
  CommitResult res;
  res.generation = job.generation;
  res.added_voxels = job.added_voxels.size();
  res.removed_voxels = job.removed_subvoxels.size();

  res.updated_map = synthesizePersistentMap(job);
  if (!res.updated_map || res.updated_map->empty()) {
    return res;
  }

  if (job.sync_pcd) {
    if (job.rebuild_reloc_targets) {
      res.ndt.reset(new pcl::NormalDistributionsTransform<PointType, PointType>());
      res.ndt->setTransformationEpsilon(1e-4);
      res.ndt->setMaximumIterations(25);
      res.ndt->setResolution(1.0);
      res.ndt->setInputTarget(res.updated_map);

      res.genz = std::make_unique<GenzRefiner>(job.options.genz);
      res.fc = std::make_unique<FcGate>(job.options.fc);
      if (!res.genz->SetTarget(res.updated_map) || !res.fc->SetTarget(res.updated_map)) {
        LOG(ERROR) << " ---> [MapUpdate] failed to rebuild GenZ/FC targets";
        return res;
      }

      if (job.options.cold_start.enable) {
        res.kiss = std::make_unique<KissGlobalMatcher>(job.options.kiss);
        if (!res.kiss->SetTarget(res.updated_map)) {
          res.kiss.reset();
        }
      }
      res.reloc_targets_rebuilt = true;
    }

    if (!ensureOriginBackup(job.map_dir, job.map_name)) {
      return res;
    }

    // Persist the live slot and patch directory before reusing the other slot.
    if (!syncPath(job.map_dir, O_DIRECTORY)) return res;
    const std::string target_pcd = (fs::path(job.map_dir) / job.map_name).string();
    PatchSlot current;
    if (!readPatchSlot(target_pcd, current)) return res;
    const auto next = current == PatchSlot::a ? PatchSlot::b : PatchSlot::a;
    const auto patch = selectedPatchPath(job.map_dir, job.map_name, next);
    if (!writePatchStateAtomic(job, patch.string())) {
      LOG(ERROR) << " ---> [MapUpdate] failed to stage patch: " << patch;
      return res;
    }
    if (!writePcdAtomic(target_pcd, *res.updated_map,
                        next == PatchSlot::a ? kSlotA : kSlotB)) {
      LOG(ERROR) << " ---> [MapUpdate] failed to atomically write updated PCD: " << target_pcd;
      return res;
    }
    res.pcd_synced = true;
  }

  const PgmSyncStatus pgm_status = syncPgmMap(job, *res.updated_map, res.map_yaml_path);
  res.pgm_updated = (pgm_status == PgmSyncStatus::kUpdated);
  res.pgm_sync_pending = (pgm_status == PgmSyncStatus::kFailed);
  res.success = true;

  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  LOG(INFO) << " ---> [MapUpdate] commit gen=" << job.generation << " finished in " << ms
            << " ms (points=" << res.updated_map->size()
            << ", pcd_synced=" << (res.pcd_synced ? "true" : "false")
            << ", pgm_updated=" << (res.pgm_updated ? "true" : "false")
            << ", pgm_retry=" << (res.pgm_sync_pending ? "true" : "false") << ")";
  return res;
}

bool DynamicMapUpdater::resetToOrigin(CloudPtr& restored_map, std::string& out_yaml_path,
                                      bool& pgm_restored, std::string& message) {
  pgm_restored = false;
  out_yaml_path.clear();
  const ScopedFd reset_lock(options_.map_update.enable ? -1 : acquireMapWriterLock(map_dir_));
  if (!canPersistMap() && reset_lock.get() < 0) {
    message = "Map directory is not available for writing";
    return false;
  }

  // Wait for any in-flight background commit to finish touching disk, but do NOT discard
  // `pending_result_` or advance `generation_` until disk restoration succeeds.
  joinCommitThread();

  const fs::path patch_dir = patchDirPath(map_dir_);
  const fs::path orig_pcd = originPcdPath(map_dir_, map_name_);
  const fs::path target_pcd = fs::path(map_dir_) / map_name_;
  std::error_code ec;
  const bool has_orig_pcd = fs::exists(orig_pcd, ec);
  if (ec) {
    message = "Failed to inspect origin backup " + orig_pcd.string() + ": " + ec.message();
    return false;
  }

  if (has_orig_pcd) {
    const fs::path orig_pgm = patch_dir / "map.origin.pgm";
    const fs::path orig_yaml = patch_dir / "map.origin.yaml";
    const fs::path absent_pgm = patch_dir / "map.origin.pgm.absent";
    const fs::path absent_yaml = patch_dir / "map.origin.yaml.absent";
    const fs::path target_pgm = fs::path(map_dir_) / "map.pgm";
    const fs::path target_yaml = fs::path(map_dir_) / "map.yaml";

    // Phase 1: Inspect and validate all backup/target paths and stage temporary copies BEFORE
    // modifying any live file on disk.
    const bool has_orig_pgm = fs::exists(orig_pgm, ec);
    if (ec) {
      message = "Failed to inspect " + orig_pgm.string() + ": " + ec.message();
      return false;
    }
    const bool has_absent_pgm = fs::exists(absent_pgm, ec);
    if (ec) {
      message = "Failed to inspect " + absent_pgm.string() + ": " + ec.message();
      return false;
    }
    const bool has_target_pgm = fs::exists(target_pgm, ec);
    if (ec) {
      message = "Failed to inspect " + target_pgm.string() + ": " + ec.message();
      return false;
    }
    const bool has_orig_yaml = fs::exists(orig_yaml, ec);
    if (ec) {
      message = "Failed to inspect " + orig_yaml.string() + ": " + ec.message();
      return false;
    }
    const bool has_absent_yaml = fs::exists(absent_yaml, ec);
    if (ec) {
      message = "Failed to inspect " + absent_yaml.string() + ": " + ec.message();
      return false;
    }
    const bool has_target_yaml = fs::exists(target_yaml, ec);
    if (ec) {
      message = "Failed to inspect " + target_yaml.string() + ": " + ec.message();
      return false;
    }
    const bool has_target_pcd = fs::exists(target_pcd, ec);
    if (ec) {
      message = "Failed to inspect " + target_pcd.string() + ": " + ec.message();
      return false;
    }

    const fs::path target_patch = patchStatePath(map_dir_, map_name_);
    const bool has_target_patch = fs::exists(target_patch, ec);
    if (ec) {
      message = "Failed to inspect " + target_patch.string() + ": " + ec.message();
      return false;
    }

    CloudPtr loaded(new PointCloudType());
    if (pcl::io::loadPCDFile<PointType>(orig_pcd.string(), *loaded) == -1) {
      message = "Failed to load origin PCD backup " + orig_pcd.string();
      return false;
    }
    std::vector<int> nan_idx;
    loaded->is_dense = false;
    pcl::removeNaNFromPointCloud(*loaded, *loaded, nan_idx);
    if (loaded->empty()) {
      message = "Origin PCD backup is empty";
      return false;
    }

    const TemporaryFile stage_pcd(target_pcd);
    const TemporaryFile rb_pcd(target_pcd);
    if (stage_pcd.path.empty() || rb_pcd.path.empty()) {
      message = "Failed to create temporary PCD files in " + target_pcd.parent_path().string();
      return false;
    }
    const fs::path stage_pgm = patch_dir / ".restore.pgm.tmp";
    const fs::path stage_yaml = patch_dir / ".restore.yaml.tmp";
    const fs::path rb_pgm = patch_dir / ".rollback.pgm.tmp";
    const fs::path rb_yaml = patch_dir / ".rollback.yaml.tmp";
    const fs::path rb_patch = patch_dir / ".rollback.patch.tmp";

    auto cleanup_temps = [&]() {
      std::error_code rm_ec;
      for (const auto& p : {stage_pgm, stage_yaml, rb_pgm, rb_yaml, rb_patch}) {
        fs::remove(p, rm_ec);
      }
    };

    auto stage_copy = [&](const fs::path& src, const fs::path& dst, const char* label) -> bool {
      std::error_code cp_ec;
      fs::copy_file(src, dst, fs::copy_options::overwrite_existing, cp_ec);
      if (cp_ec) {
        message = std::string("Failed to stage ") + label + " (" + src.string() + "): " + cp_ec.message();
        cleanup_temps();
        return false;
      }
      return true;
    };

    if (!stage_copy(orig_pcd, stage_pcd.path, "origin PCD")) return false;
    if (has_orig_pgm && !stage_copy(orig_pgm, stage_pgm, "origin PGM")) return false;
    if (has_orig_yaml && !stage_copy(orig_yaml, stage_yaml, "origin YAML")) return false;

    if (has_target_pcd && !stage_copy(target_pcd, rb_pcd.path, "rollback PCD")) return false;
    if ((has_orig_pgm || has_absent_pgm) && has_target_pgm &&
        !stage_copy(target_pgm, rb_pgm, "rollback PGM")) {
      return false;
    }
    if ((has_orig_yaml || has_absent_yaml) && has_target_yaml &&
        !stage_copy(target_yaml, rb_yaml, "rollback YAML")) {
      return false;
    }
    if (has_target_patch && !stage_copy(target_patch, rb_patch, "rollback patch state")) {
      return false;
    }

    // Phase 2: Apply staged replacements/removals with rollback if any step fails.
    bool pcd_modified = false;
    bool pgm_modified = false;
    bool pgm_removed = false;
    bool yaml_modified = false;
    bool patch_removed = false;

    auto rollback_live = [&]() {
      std::error_code rb_ec;
      if (patch_removed && has_target_patch) {
        replaceFileAtomic(rb_patch, target_patch);
      }
      if (yaml_modified) {
        if (has_target_yaml) {
          replaceFileAtomic(rb_yaml, target_yaml);
        } else {
          fs::remove(target_yaml, rb_ec);
        }
      }
      if (pgm_modified) {
        if (has_target_pgm) {
          replaceFileAtomic(rb_pgm, target_pgm);
        } else {
          fs::remove(target_pgm, rb_ec);
        }
      }
      if (pcd_modified) {
        if (has_target_pcd) {
          if (!replaceFileAtomic(rb_pcd.path, target_pcd)) {
            // Live PCD could not be rolled back; mark L1 state uncommitted so next flush repairs it.
            committed_added_voxels_.clear();
            committed_removed_keys_.clear();
            committed_removed_fine_keys_.clear();
            committed_partial_l0_voxels_.clear();
          }
        } else {
          fs::remove(target_pcd, rb_ec);
        }
      }
      cleanup_temps();
    };

    if (!replaceFileAtomic(stage_pcd.path, target_pcd, &pcd_modified)) {
      message = "Failed to copy origin PCD backup back to " + target_pcd.string();
      rollback_live();
      return false;
    }

    if (has_orig_pgm) {
      if (!replaceFileAtomic(stage_pgm, target_pgm, &pgm_modified)) {
        message = "Failed to copy origin PGM backup back to " + target_pgm.string();
        rollback_live();
        return false;
      }
      pgm_restored = true;
    } else if (has_absent_pgm && has_target_pgm) {
      std::error_code rm_ec;
      fs::remove(target_pgm, rm_ec);
      if (rm_ec && fs::exists(target_pgm, ec)) {
        message = "Failed to remove generated " + target_pgm.string();
        rollback_live();
        return false;
      }
      pgm_modified = true;
      pgm_removed = true;
    }

    if (has_orig_yaml) {
      if (!replaceFileAtomic(stage_yaml, target_yaml, &yaml_modified)) {
        message = "Failed to copy origin YAML backup back to " + target_yaml.string();
        pgm_restored = false;
        rollback_live();
        return false;
      }
      out_yaml_path = target_yaml.string();
    } else if (has_absent_yaml && has_target_yaml) {
      std::error_code rm_ec;
      fs::remove(target_yaml, rm_ec);
      if (rm_ec && fs::exists(target_yaml, ec)) {
        message = "Failed to remove generated " + target_yaml.string();
        pgm_restored = false;
        rollback_live();
        return false;
      }
      yaml_modified = true;
    }

    if (has_target_patch) {
      std::error_code rm_ec;
      fs::remove(target_patch, rm_ec);
      if (rm_ec && fs::exists(target_patch, ec)) {
        message = "Failed to remove persisted patch state " + target_patch.string();
        pgm_restored = false;
        out_yaml_path.clear();
        rollback_live();
        return false;
      }
      patch_removed = true;
    }

    cleanup_temps();
    // The restored origin no longer references either slot.
    for (auto slot : {PatchSlot::a, PatchSlot::b}) {
      const auto obsolete = selectedPatchPath(map_dir_, map_name_, slot);
      fs::remove(obsolete, ec);
      if (ec) LOG(WARNING) << "Failed to remove inactive patch " << obsolete << ": " << ec.message();
    }
    setBaseMap(loaded);
    restored_map = loaded;
    message = "Restored global.pcd" +
              std::string(pgm_restored ? " and map.pgm"
                                       : (pgm_removed ? " (removed generated map.pgm)" : "")) +
              " from patch/*.origin.*";
  } else {
    if (!base_map_ || base_map_->empty()) {
      message = "Base map is not loaded";
      return false;
    }
    restored_map.reset(new PointCloudType(*base_map_));
    message = "No disk commit yet; cleared in-memory L1 patches to factory base map";
  }

  ++generation_;
  ++tracking_epoch_;
  {
    std::lock_guard<std::mutex> lock(result_mutex_);
    pending_result_.reset();
  }
  added_voxels_.clear();
  removed_subvoxels_.clear();
  removed_l0_fine_keys_.clear();
  partial_carved_l0_voxels_.clear();
  pending_add_.clear();
  carve_miss_.clear();
  carve_fine_miss_.clear();
  orphan_fov_miss_.clear();
  quarantined_adds_.clear();
  quarantined_carves_.clear();
  committed_added_voxels_.clear();
  committed_removed_keys_.clear();
  committed_removed_fine_keys_.clear();
  committed_partial_l0_voxels_.clear();
  inflight_added_snapshot_.clear();
  inflight_removed_snapshot_.clear();
  inflight_removed_fine_snapshot_.clear();
  inflight_partial_l0_snapshot_.clear();
  pgm_retry_occupied_.clear();
  pgm_retry_cleared_.clear();
  inflight_pgm_occupied_.clear();
  inflight_pgm_cleared_.clear();
  has_last_kf_ = false;
  last_cleanup_stamp_ = -1.0;
  last_commit_time_ = -1e9;
  dirty_since_time_ = -1.0;

  return true;
}

CloudPtr DynamicMapUpdater::buildPatchDebugCloud() const {
  CloudPtr cloud(new PointCloudType());
  cloud->points.reserve(added_voxels_.size() + removed_subvoxels_.size() +
                        partial_carved_l0_voxels_.size());

  for (const auto& [fk, vox] : added_voxels_) {
    PointType p;
    p.x = static_cast<float>(vox.centroid.x());
    p.y = static_cast<float>(vox.centroid.y());
    p.z = static_cast<float>(vox.centroid.z());
    p.intensity = 1.0f;
    cloud->points.push_back(p);
  }
  for (const auto& fk : removed_subvoxels_) {
    if (added_voxels_.count(fk)) continue;
    V3 pos = (fk.cast<scalar>() + V3::Constant(scalar(0.5))) * sub_resolution_;
    if (auto it = l0_centroids_.find(fk); it != l0_centroids_.end()) {
      pos = it->second;
    }
    PointType p;
    p.x = static_cast<float>(pos.x());
    p.y = static_cast<float>(pos.y());
    p.z = static_cast<float>(pos.z());
    p.intensity = -1.0f;
    cloud->points.push_back(p);
  }
  for (const auto& [fk, rev] : partial_carved_l0_voxels_) {
    if (added_voxels_.count(fk) || removed_subvoxels_.count(fk)) continue;
    V3 pos = (fk.cast<scalar>() + V3::Constant(scalar(0.5))) * sub_resolution_;
    if (auto it = l0_centroids_.find(fk); it != l0_centroids_.end()) {
      pos = it->second;
    }
    PointType p;
    p.x = static_cast<float>(pos.x());
    p.y = static_cast<float>(pos.y());
    p.z = static_cast<float>(pos.z());
    p.intensity = -0.5f;
    cloud->points.push_back(p);
  }

  cloud->width = static_cast<uint32_t>(cloud->points.size());
  cloud->height = 1;
  cloud->is_dense = true;
  return cloud;
}

}  // namespace LI2Sup
