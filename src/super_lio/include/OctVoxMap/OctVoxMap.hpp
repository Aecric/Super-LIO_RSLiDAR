
#ifndef OctVoxMap_HPP_
#define OctVoxMap_HPP_

#include <set>
#include <list>
#include <queue>
#include <vector>
#include <memory>
#include <cstring>
#include <iostream>
#include <execution>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

#include <Eigen/Core>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "tsl/robin_map.h"
#include "HKNN_list60_gem.h"


namespace LI2Sup{

template<int K, typename Point>
class KNNHeap {
public:
  KNNHeap() : count(0), worst_(0), base_mask_(0), max_dist2_(0.0f) {
    memset(dist2_, 0, sizeof(dist2_));
  }

  void reset() {
    count = 0;
    worst_ = 0;
    base_mask_ = 0;
    max_dist2_ = 0.0f;
    memset(dist2_, 0, sizeof(dist2_));
  }

  uint8_t count;
  uint8_t worst_;
  uint8_t base_mask_;
  float max_dist2_;
  float dist2_[K];
  std::array<Point, K> points_;

  inline void try_insert(float dist2, const Point& pt, bool is_base = false) {
    const bool not_full = (count < K);
    const bool should_insert = not_full || (dist2 < max_dist2_);
    
    if (should_insert) {
      const uint8_t insert_idx = not_full ? count : worst_;
      
      dist2_[insert_idx] = dist2;
      points_[insert_idx] = pt;
      if (is_base) {
        base_mask_ |= static_cast<uint8_t>(1u << insert_idx);
      } else {
        base_mask_ &= static_cast<uint8_t>(~(1u << insert_idx));
      }
      
      if (not_full) {
        count++;
        if (dist2 > max_dist2_) {
          max_dist2_ = dist2;
          worst_ = insert_idx;
        }
      } else {
        update_worst_unrolled();
      }
    }
  }

  inline int baseCount() const {
    int n = 0;
    for (uint8_t i = 0; i < count; ++i) {
      if ((base_mask_ & static_cast<uint8_t>(1u << i)) != 0) ++n;
    }
    return n;
  }

private:
  inline void update_worst_unrolled() {
    float d0 = dist2_[0], d1 = dist2_[1], d2 = dist2_[2], d3 = dist2_[3], d4 = dist2_[4];
    
    uint8_t idx01 = d0 > d1 ? 0 : 1;
    float max01 = d0 > d1 ? d0 : d1;
    
    uint8_t idx23 = d2 > d3 ? 2 : 3;
    float max23 = d2 > d3 ? d2 : d3;
    
    uint8_t idx0123 = max01 > max23 ? idx01 : idx23;
    float max0123 = max01 > max23 ? max01 : max23;
    
    worst_ = max0123 > d4 ? idx0123 : 4;
    max_dist2_ = max0123 > d4 ? max0123 : d4;
  }

public:
  inline float max_dist2() const { return max_dist2_; }
};


template<typename Point>
class OctVox{
public:
  OctVox(const Point& pt, uint8_t local_idx, bool is_base = false)
    : base_mask_(is_base ? static_cast<uint8_t>(1u << local_idx) : uint8_t{0})
  {
    counts_.fill(UNINIT_MASK);
    points_[local_idx] = pt;
    counts_[local_idx] = 1;
  }

  OctVox(const OctVox& other) : base_mask_(other.base_mask_), counts_(other.counts_) {
    for (std::size_t i = 0; i < counts_.size(); ++i) {
      if (counts_[i] != UNINIT_MASK) points_[i] = other.points_[i];
    }
  }

  ~OctVox() {}

  void AddPoint(const Point& pt, uint8_t local_idx, bool is_base = false) {
    uint8_t& count = counts_[local_idx];
    Point& stored_point = points_[local_idx];
    if (is_base) {
      base_mask_ |= static_cast<uint8_t>(1u << local_idx);
    } else if (count == UNINIT_MASK) {
      base_mask_ &= static_cast<uint8_t>(~(1u << local_idx));
    }
    if(count == UNINIT_MASK) {
      stored_point = pt;
      count = 1;
      return;
    }

    if(count >= MAX_POINTS_PER_SUBVOXEL) return;
    if ((pt - stored_point).squaredNorm() > DISTANCE_THRESHOLD_SQ) return;

    stored_point = (stored_point * count + pt) / (count + 1);
    ++count;
  }

  /// Sets the sub-voxel only while it is empty: an existing point is never moved.
  bool AddIfEmpty(const Point& pt, uint8_t local_idx) {
    if (counts_[local_idx] != UNINIT_MASK) return false;
    points_[local_idx] = pt;
    counts_[local_idx] = 1;
    base_mask_ &= static_cast<uint8_t>(~(1u << local_idx));
    return true;
  }

  void SetSubVoxel(const Point& pt, uint8_t local_idx, bool is_base) {
    points_[local_idx] = pt;
    counts_[local_idx] = 1;
    if (is_base) {
      base_mask_ |= static_cast<uint8_t>(1u << local_idx);
    } else {
      base_mask_ &= static_cast<uint8_t>(~(1u << local_idx));
    }
  }

  bool ClearSubVoxel(uint8_t local_idx) {
    if (counts_[local_idx] == UNINIT_MASK) return false;
    counts_[local_idx] = UNINIT_MASK;
    base_mask_ &= static_cast<uint8_t>(~(1u << local_idx));
    return true;
  }

  bool IsEmpty() const {
    for (uint8_t c : counts_) {
      if (c != UNINIT_MASK) return false;
    }
    return true;
  }

  bool isBase(uint8_t local_idx) const {
    return (base_mask_ & static_cast<uint8_t>(1u << local_idx)) != 0;
  }

  bool getPoint(const uint8_t local_idx, Point& pt) const {
    if (counts_[local_idx] == UNINIT_MASK) return false;
    pt = points_[local_idx];
    return true;
  }

  static constexpr uint8_t UNINIT_MASK = 0x00;
  static constexpr uint8_t MAX_POINTS_PER_SUBVOXEL = 20;
  static constexpr double DISTANCE_THRESHOLD_SQ = 0.1 * 0.1;

  uint8_t base_mask_ = 0;
  std::array<uint8_t, 8> counts_;
  std::array<Point, 8> points_;
};



template<typename Point, typename Scalar>
class OctVoxMap {
public:
  using Ptr = std::shared_ptr<OctVoxMap>;
  using KEY = Eigen::Vector3i;
  using Points = std::vector<Point, Eigen::aligned_allocator<Point>>;
  using KNNHeapType = KNNHeap<5, Point>;
  using OctVoxType = OctVox<Point>;

  struct Options {
    float resolution      = 0.5;   
    std::size_t capacity  = 1000000;

    Options(float __resolution, std::size_t __capacity) {
      resolution = __resolution;
      capacity = __capacity;
    }
  };

  

  OctVoxMap() {
    flat_search_ptrs_.reserve(flat_search_order_offsets.size());
    for(std::size_t i = 0; i < flat_search_order_offsets.size(); i++){
      uint16_t start = flat_search_order_offsets[i];
      flat_search_ptrs_.push_back(const_cast<uint8_t*>(flat_search_order.data() + start));
    }
    group_idx_max_ = flat_search_order_offsets.size() - 1;
  }
  
  ~OctVoxMap() {
    grids_.clear();
    data_.clear();
  }
  
  OctVoxMap(Options options){
    SetOptions(options);
    std::cout << " ---> OctVoxMap init. Resolution: " << resolution_ 
              << " Capacity: " << capacity_ << std::endl;
    flat_search_ptrs_.reserve(flat_search_order_offsets.size());
    for(std::size_t i = 0; i < flat_search_order_offsets.size(); i++){
      uint16_t start = flat_search_order_offsets[i];
      flat_search_ptrs_.push_back(const_cast<uint8_t*>(flat_search_order.data() + start));
    }
    group_idx_max_ = flat_search_order_offsets.size() - 1;
  }

  void SetOptions(const Options& options)
  {
    resolution_ = options.resolution;
    capacity_ = options.capacity;
    inv_resolution_ = 1.0 / resolution_;
    sub_resolution_ = resolution_ / 2.0;
    sub_inv_resolution_ = 1.0 / sub_resolution_;
  }

  /// Copy voxel contents and rebuild the index's list iterators.
  Ptr cloneVoxels() const {
    auto copy = std::make_shared<OctVoxMap>();
    copy->SetOptions(Options{resolution_, capacity_});
    for (const auto& voxel : data_) copy->data_.push_back(voxel);
    copy->grids_.reserve(grids_.size());
    for (auto it = copy->data_.begin(); it != copy->data_.end(); ++it) {
      copy->grids_.emplace(it->first, it);
    }
    return copy;
  }

  void insert(const Points& cloud_world);
  /// Inserts immutable base-map (L0) points and marks their sub-voxels in base_mask_.
  void insertBase(const Points& cloud_world);
  /// Adds points to empty sub-voxels only, never evicting: the existing map stays
  /// exactly as it is. Appends the points stored to *added when given; returns
  /// the number of sub-voxels filled.
  std::size_t insertNew(const Points& cloud_world, Points* added = nullptr);
  /// O(1) sub-voxel mutation and query helpers for dynamic map updates.
  KEY toFineKey(const Point& pt) const {
    return (pt * sub_inv_resolution_).array().floor().template cast<int>();
  }
  float subResolution() const { return sub_resolution_; }
  bool upsertSubVoxel(const KEY& fine_key, const Point& pt, bool is_base = false);
  bool eraseSubVoxel(const KEY& fine_key);
  bool getSubVoxel(const KEY& fine_key, Point& pt, bool* is_base = nullptr) const;
  bool hasCoarseVoxel(const KEY& coarse_key) const {
    return grids_.find(coarse_key) != grids_.end();
  }
  /// True when the immediate 2x2x2 OctVox neighborhood around `point` is
  /// predominantly supported by L0 base-map sub-voxels.
  bool hasBaseSupport(const Point& point) const;
  void printInfo() const;
  void getMap(std::vector<float>&) const;
  void saveMap() const;    // TODO:
  void resetMap(const std::vector<float>&);
  void clear();

  void getTopK(const Point& point, KNNHeapType& top_K) const;

  void getTopK_VN(const Point& point, KNNHeapType& top_K) const;

  void reset_max_group(){
    group_idx_max_ = flat_search_order_offsets.size() - 1;
  }

  void decrease_max_group(){
    if(group_idx_max_ > 4) group_idx_max_--;
  }

  // size_t getMemoryUsageBytes() const {
  //   size_t bytes = 0;
  //   bytes += sizeof(*this);
  //   bytes += data_.size() * (sizeof(KEY) + sizeof(OctVoxType)
  //                           + sizeof(void*) * 2); // list node pointers
  //   bytes += grids_.size() * (sizeof(KEY) + sizeof(DATA_ITER)
  //                             + sizeof(size_t)); // hash & pair overhead
  //   bytes += grids_.bucket_count() * sizeof(void*); // bucket array
  //   bytes += flat_search_ptrs_.capacity() * sizeof(uint8_t*);
  //   return bytes;
  // }


private:
  float resolution_ = 0.5;
  float inv_resolution_ = 1.0;
  float sub_resolution_ = 0.25;
  float sub_inv_resolution_ = 4.0;
  std::size_t capacity_ = 1000000;

  bool reset_map_ = false;
  int reset_map_count_ = 0;

  const KEY nearby_grids_[19] = {
    KEY(0, 0, 0),
    KEY(-1, -1, 0), KEY(-1, 0, 0), KEY(-1, 1, 0), 
    KEY(0, -1, 0), KEY(0, 1, 0), 
    KEY(1, -1, 0), KEY(1, 0, 0), KEY(1, 1, 0), 
    KEY(0, 0, -1), KEY(1, 0, -1), KEY(-1, 0, -1), 
    KEY(0, 1, -1), KEY(0, -1, -1), 
    KEY(0, 0, 1), KEY(1, 0, 1), KEY(-1, 0, 1), 
    KEY(0, 1, 1), KEY(0, -1, 1)
  };

  /// HashShiftMix
  struct HASH_VEC {
    std::size_t operator()(const KEY &v) const {
      size_t h = static_cast<size_t>(v[0]);
      h ^= v[1] * 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= v[2] * 0x85ebca6b + (h << 6) + (h >> 2);
      return h;
    }
  };

  using DATA_LIST = std::list<std::pair<KEY, OctVoxType>>;
  using DATA_ITER = typename DATA_LIST::iterator;

  DATA_LIST data_;
  tsl::robin_map<KEY, DATA_ITER, HASH_VEC> grids_;

  std::vector<uint8_t*> flat_search_ptrs_;
  int group_idx_max_;

};


template<typename Point, typename Scalar>
std::size_t OctVoxMap<Point, Scalar>::insertNew(const Points& cloud_world, Points* added_points){
  std::size_t added = 0;
  for(const auto& pt : cloud_world){
    KEY fine_key = (pt * sub_inv_resolution_).array().floor().template cast<int>();
    KEY key;
    key[0] = fine_key[0] >> 1;
    key[1] = fine_key[1] >> 1;
    key[2] = fine_key[2] >> 1;
    uint8_t local_idx = ((fine_key[2] & 1) << 2) | ((fine_key[1] & 1) << 1) | (fine_key[0] & 1);

    auto iter = grids_.find(key);
    if (iter != grids_.end()) {
      if (!iter->second->second.AddIfEmpty(pt, local_idx)) continue;
    } else if (data_.size() + 1 < capacity_) {
      data_.emplace_front(std::piecewise_construct,
        std::forward_as_tuple(key),
        std::forward_as_tuple(pt, local_idx));
      grids_.insert(std::make_pair(key, data_.begin()));
    } else {
      continue;
    }
    ++added;
    if (added_points) added_points->push_back(pt);
  }
  return added;
}

template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::insert(const Points& cloud_world){
  if(reset_map_){
    reset_map_count_--;
    if(reset_map_count_ > 0){
      std::cout << "OctVoxMap::insert skip: reset_map_count_ = " << reset_map_count_ << std::endl;
      return;
    } 
    reset_map_ = false;
  }

  for(auto& pt : cloud_world){
    KEY fine_key = (pt * sub_inv_resolution_).array().floor().template cast<int>();
    KEY key;
    key[0] = fine_key[0] >> 1;
    key[1] = fine_key[1] >> 1;
    key[2] = fine_key[2] >> 1;

    uint8_t dx = fine_key[0] & 1;
    uint8_t dy = fine_key[1] & 1;
    uint8_t dz = fine_key[2] & 1;
    uint8_t local_idx = (dz << 2) | (dy << 1) | dx;

    auto iter = grids_.find(key);
    if (iter == grids_.end()) {
      data_.emplace_front(std::piecewise_construct,
        std::forward_as_tuple(key),
        std::forward_as_tuple(pt, local_idx));
      grids_.insert(std::make_pair(key, data_.begin()));
      
      if (data_.size() >= capacity_) {
        grids_.erase(data_.back().first);
        data_.pop_back();
      }
    } else {
      iter->second->second.AddPoint(pt, local_idx);
      data_.splice(data_.begin(), data_, iter->second);
    }
  }
}

template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::insertBase(const Points& cloud_world) {
  for (const auto& pt : cloud_world) {
    KEY fine_key = (pt * sub_inv_resolution_).array().floor().template cast<int>();
    KEY key(fine_key[0] >> 1, fine_key[1] >> 1, fine_key[2] >> 1);
    uint8_t local_idx = static_cast<uint8_t>(((fine_key[2] & 1) << 2) | ((fine_key[1] & 1) << 1) | (fine_key[0] & 1));

    auto iter = grids_.find(key);
    if (iter == grids_.end()) {
      data_.emplace_front(std::piecewise_construct,
        std::forward_as_tuple(key),
        std::forward_as_tuple(pt, local_idx, true));
      grids_.insert(std::make_pair(key, data_.begin()));
      if (data_.size() >= capacity_) {
        grids_.erase(data_.back().first);
        data_.pop_back();
      }
    } else {
      iter->second->second.AddPoint(pt, local_idx, true);
      data_.splice(data_.begin(), data_, iter->second);
    }
  }
}

template<typename Point, typename Scalar>
bool OctVoxMap<Point, Scalar>::upsertSubVoxel(const KEY& fine_key, const Point& pt, bool is_base) {
  KEY key(fine_key[0] >> 1, fine_key[1] >> 1, fine_key[2] >> 1);
  uint8_t local_idx = static_cast<uint8_t>(((fine_key[2] & 1) << 2) | ((fine_key[1] & 1) << 1) | (fine_key[0] & 1));
  auto iter = grids_.find(key);
  if (iter != grids_.end()) {
    iter->second->second.SetSubVoxel(pt, local_idx, is_base);
    return true;
  }
  if (data_.size() + 1 >= capacity_) return false;
  data_.emplace_front(std::piecewise_construct,
    std::forward_as_tuple(key),
    std::forward_as_tuple(pt, local_idx, is_base));
  grids_.insert(std::make_pair(key, data_.begin()));
  return true;
}

template<typename Point, typename Scalar>
bool OctVoxMap<Point, Scalar>::eraseSubVoxel(const KEY& fine_key) {
  KEY key(fine_key[0] >> 1, fine_key[1] >> 1, fine_key[2] >> 1);
  uint8_t local_idx = static_cast<uint8_t>(((fine_key[2] & 1) << 2) | ((fine_key[1] & 1) << 1) | (fine_key[0] & 1));
  auto iter = grids_.find(key);
  if (iter == grids_.end()) return false;
  DATA_ITER list_it = iter->second;
  if (!list_it->second.ClearSubVoxel(local_idx)) return false;
  if (list_it->second.IsEmpty()) {
    grids_.erase(iter);
    data_.erase(list_it);
  }
  return true;
}

template<typename Point, typename Scalar>
bool OctVoxMap<Point, Scalar>::getSubVoxel(const KEY& fine_key, Point& pt, bool* is_base) const {
  KEY key(fine_key[0] >> 1, fine_key[1] >> 1, fine_key[2] >> 1);
  uint8_t local_idx = static_cast<uint8_t>(((fine_key[2] & 1) << 2) | ((fine_key[1] & 1) << 1) | (fine_key[0] & 1));
  auto iter = grids_.find(key);
  if (iter == grids_.end()) return false;
  if (!iter->second->second.getPoint(local_idx, pt)) return false;
  if (is_base) *is_base = iter->second->second.isBase(local_idx);
  return true;
}

template<typename Point, typename Scalar>
bool OctVoxMap<Point, Scalar>::hasBaseSupport(const Point& point) const {
  const KEY fine_key = (point * sub_inv_resolution_).array().floor().template cast<int>();
  const KEY key(fine_key[0] >> 1, fine_key[1] >> 1, fine_key[2] >> 1);
  const int dx = fine_key[0] & 1;
  const int dy = fine_key[1] & 1;
  const int dz = fine_key[2] & 1;
  const KEY mirror_axis(1 - (dx << 1), 1 - (dy << 1), 1 - (dz << 1));
  const float max_d2 = (resolution_ * 1.15f) * (resolution_ * 1.15f);

  int base_cnt = 0;
  int other_cnt = 0;
  Point sub_pt;
  for (uint8_t i = 0; i < 8; ++i) {
    const KEY n_key = key + mirror_axis.cwiseProduct(HKNN_neighbor_voxel[i]);
    auto iter = grids_.find(n_key);
    if (iter == grids_.end()) continue;
    const OctVoxType& vox = iter->second->second;
    for (uint8_t j = 0; j < 8; ++j) {
      if (!vox.getPoint(j, sub_pt)) continue;
      if ((sub_pt - point).squaredNorm() > max_d2) continue;
      if (vox.isBase(j)) ++base_cnt;
      else ++other_cnt;
    }
  }
  return base_cnt >= 2 && base_cnt >= other_cnt;
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::getTopK(const Point& point, KNNHeapType& top_K) const {
  const KEY fine_key = (point * sub_inv_resolution_).array().floor().template cast<int>();
  KEY key;
  key[0] = fine_key[0] >> 1;
  key[1] = fine_key[1] >> 1;
  key[2] = fine_key[2] >> 1;

  const int dx = fine_key[0] & 1;
  const int dy = fine_key[1] & 1;
  const int dz = fine_key[2] & 1;
  const int local_idx = (dz << 2) | (dy << 1) | dx;
  const KEY mirror_axis = KEY(1 - (dx << 1), 1 - (dy << 1), 1 - (dz << 1));
  
  const int pre_voxel_ptr_size = 8;
  OctVoxType* top_voxels_2_search[pre_voxel_ptr_size];
  std::fill_n(top_voxels_2_search, pre_voxel_ptr_size, nullptr);
  
  for(uint8_t i = 0; i < pre_voxel_ptr_size; ++i)
  {
    KEY delta_key = mirror_axis.cwiseProduct(HKNN_neighbor_voxel[i]);
    KEY n_key = key + delta_key;
    if (auto iter = grids_.find(n_key); iter != grids_.end()) {
      top_voxels_2_search[i] = &iter->second->second;
    }
  }

  Point __sub_point;

  for (int group_idx = 0; group_idx < group_idx_max_; ++group_idx) {
    const uint8_t* group_it = flat_search_ptrs_[group_idx];
    const uint8_t* group_end = flat_search_ptrs_[group_idx + 1];

    while(group_it < group_end){
      const uint8_t neighbor_idx = *group_it++;
      uint8_t data_size = *group_it++;
      
      if(neighbor_idx < pre_voxel_ptr_size)
      {
        OctVoxType* voxel_ptr = top_voxels_2_search[neighbor_idx];
        if (voxel_ptr) {
          while (data_size--) {
            uint8_t _local_idx = (*group_it++)^local_idx;
            if (voxel_ptr->getPoint(_local_idx, __sub_point)) {
              const float dist2 = (__sub_point - point).squaredNorm();
              top_K.try_insert(dist2, __sub_point, voxel_ptr->isBase(_local_idx));
            }
          }
        }
        else group_it+=data_size;
        continue;
      }

      KEY delta_key = mirror_axis.cwiseProduct(HKNN_neighbor_voxel[neighbor_idx]);
      const KEY n_key = key + delta_key;

      if (auto iter = grids_.find(n_key); iter != grids_.end()){
        OctVoxType* voxel_ptr = &iter->second->second;
        while (data_size--){
          const uint8_t _local_idx = (*group_it++)^local_idx;
          if (voxel_ptr->getPoint(_local_idx, __sub_point)) {
            float dist2 = (__sub_point - point).squaredNorm();
            top_K.try_insert(dist2, __sub_point, voxel_ptr->isBase(_local_idx));
          }
        }
      }
      else group_it+=data_size;
    }

    if (top_K.count == 5)
      if (top_K.max_dist2_ < orders_min_dis2[group_idx]){
        break;
      }

  }
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::getTopK_VN(const Point& point, KNNHeapType& top_K) const{
  KEY key = (point * inv_resolution_).array().floor().template cast<int>();

  std::vector<OctVoxType*> voxels_2_search;
  voxels_2_search.reserve(19);
  for(std::size_t i = 0; i < 19; ++i) {
    KEY n_key = key + nearby_grids_[i];
    if (auto iter = grids_.find(n_key); iter != grids_.end()) {
      voxels_2_search.emplace_back(&iter->second->second);
    }
  }

  Point pt;
  for(auto& voxel : voxels_2_search) {
    for(uint8_t _i = 0; _i < 8; ++_i) {
      if(!voxel->getPoint(_i, pt)) continue;
      float dist2 = (pt - point).squaredNorm();
      top_K.try_insert(dist2, pt, voxel->isBase(_i));
    }
  }
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::getMap(std::vector<float>& output) const{
  size_t total_points = 0;

  output.clear();
  output.reserve(total_points * 3);

  Point point;
  float pcl_point[3];
  for (const auto& voxel_pair : data_) {
    const OctVoxType& voxel = voxel_pair.second;
    for(uint8_t i = 0; i < 8; ++i) {
      if (!voxel.getPoint(i, point)) continue;
      pcl_point[0] = static_cast<float>(point.x());
      pcl_point[1] = static_cast<float>(point.y());
      pcl_point[2] = static_cast<float>(point.z());
      output.push_back(pcl_point[0]);
      output.push_back(pcl_point[1]);
      output.push_back(pcl_point[2]);
    }
  }
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::resetMap(const std::vector<float>& input){
  if (input.empty()) return;
  
  clear();
  size_t num_points = input.size() / 3;

  Points cloud_world;
  cloud_world.reserve(num_points);

  for (size_t i = 0; i < num_points; ++i) {
    Point point(input[i * 3], input[i * 3 + 1], input[i * 3 + 2]);
    cloud_world.push_back(point);
  }

  insert(cloud_world);

  reset_map_ = true;
  reset_map_count_ = 10;
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::saveMap() const {

  const std::string g_root_dir = std::string(ROOT);
  std::string filename = g_root_dir + "map/OctVoxMap.pcd";

  if (std::filesystem::exists(filename)) {
    std::filesystem::remove(filename);
    std::cout << "Removed existing file: " << filename << std::endl;
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  size_t total_points = data_.size() * 8;
  
  cloud->points.reserve(total_points);
  
  for (const auto& voxel_pair : data_) {
    const OctVoxType& voxel = voxel_pair.second;
    for(uint8_t i = 0; i < 8; ++i) {
      pcl::PointXYZ pcl_point;
      Point point;
      if (!voxel.getPoint(i, point)) continue;
      pcl_point.x = static_cast<float>(point.x());
      pcl_point.y = static_cast<float>(point.y());
      pcl_point.z = static_cast<float>(point.z());
      cloud->points.push_back(pcl_point);
    }
  }
  
  cloud->width = cloud->points.size();
  cloud->height = 1;
  cloud->is_dense = true;
  
  int result = pcl::io::savePCDFileBinary(filename, *cloud);
  
  if (result == 0) {
    std::cout << "Successfully saved " << cloud->points.size() 
              << " points to " << filename << " (binary format)" << std::endl;
  } else {
    std::cerr << "Error saving point cloud to " << filename << std::endl;
    throw std::runtime_error("Failed to save PCD file: " + filename);
  }
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::clear() {
  grids_.clear();
  data_.clear();
}


template<typename Point, typename Scalar>
void OctVoxMap<Point, Scalar>::printInfo() const {
    std::cout << " ---> OctVoxMap info. Size: " << data_.size() 
              << " Capacity: " << capacity_ << std::endl;
}

}

#endif