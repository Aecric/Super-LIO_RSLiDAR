

#ifndef SUPER_LIO_H_
#define SUPER_LIO_H_

#include <queue>
#include <vector>
#include <iostream>
#include <cassert>
#include <filesystem>

#include <pcl/io/pcd_io.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>

#include "basic/alias.h"
#include "common/ds.h"
#include "common/timer.h"
#include "params.h"
#include "ESKF.h"
#include "lio/keyframe_manager.h"
#include "OctVoxMap/OctVoxMap.hpp"
#include "OctVoxMap/VoxelGridFilter.h"
#include "ros/ROSWrapper.h"

namespace LI2Sup{

class SuperLIO{
public:
  SuperLIO(){};
  virtual ~SuperLIO(){};

  void setROSWrapper(const ROSWrapper::Ptr& wrapper){
    data_wrapper_ = wrapper;
  }
  virtual void init();
  virtual void process();
  void saveMap();
  void printTimeRecord();

  /// Return to the pre-init state: empty map, fresh filter, cleared buffers.
  /// Used when the node is re-activated so a new session estimates gravity and
  /// bias from scratch instead of inheriting the previous session's.
  virtual void Reset();

protected:
  void stateWaitKFInit();
  void stateWaitMapInit();
  void stateProcess();
  virtual bool kf_init();
  virtual bool map_init();
  /// Called after IMU propagation, before the scan observation.
  virtual void onMeasure() {}
  void Propagation_Undistort();
  void DownSample();
  void Observe();
  std::optional<ROSWrapper::MatchingQuality> quality_;
  virtual void UpdateMap();
  virtual void Output();
  void caceData();
  void ProcessCaceMap();
  void processLoopKeyframe();
  bool saveCorrectedKeyframeMap();

  using StateFn = void (SuperLIO::*)();
  using OctVoxMapType = OctVoxMap<BASIC::V3, BASIC::scalar>;
  using KNNHeapType = KNNHeap<5, BASIC::V3>;
  StateFn state_fn_;
  ESKF::Ptr kf_;
  OctVoxMapType::Ptr ivox_;
  VoxelGridClosest<BASIC::PointType> voxel_grid_fliter_;
  ROSWrapper::Ptr data_wrapper_;
  MeasureGroup measures_;
  
  bool flg_init_ = false;
  bool flg_first_scan_ = true;
  /// Tracks the activation edge so process() can reset once on start.
  bool was_active_ = false;
  /// kf_init accumulators. Members, not function-local statics: they must reset
  /// with the rest of the state when a new session starts.
  int init_imu_count_ = 0;
  BASIC::V3 init_mean_gyro_ = BASIC::V3::Zero();
  BASIC::V3 init_mean_acce_ = BASIC::V3::Zero();
  std::vector<DynamicState> propagate_states_;
  std::vector<BASIC::Quat> propagation_rotations_;
  BASIC::CloudPtr scan_undistort_full_;
  BASIC::VV3 scan_ray_origins_imu_;
  std::vector<uint8_t> scan_undistort_valid_;
  BASIC::CloudPtr ds_undistort_;
  BASIC::CloudPtr point_map_, world_pc_, ds_world_;
  int frame_num_ = 0;
  BASIC::SE3 sys_init_pose_;
  BASIC::SE3 last_pose_;

  std::size_t effect_knn_num_ = 0;
  BASIC::VV3 points_world_v3_, points_body_v3_;
  std::vector<uint8_t> effect_mask_;
  std::vector<uint8_t> effect_knn_mask_;
  std::vector<uint8_t> effect_base_mask_;
  std::vector<float> effect_errors_;
  std::vector<int> effect_knn_idxs_;
  std::vector<std::pair<BASIC::M6, BASIC::V6>> H_R_;
  std::vector<std::array<double, 4>> abcd_vec_;
  int pcd_index_ = -1;
  std::unique_ptr<KeyframeManager> keyframe_manager_;

  Timer time_record_;
};

} // namespace END.

#endif

