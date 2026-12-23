# 固定地图纯定位模式

该模式使用 Super-LIO 的 ESKF / OctVoxMap 跟踪已有 PCD 地图，入口、核心输出 topic 和 TF 坐标含义参照 [hikari_loclite](https://github.com/Aecric/hikari_loclite)。建图仍使用原有 `super_lio_node`。纯定位入口强制关闭建图模式的无约束点云累加、退出全量存图、关键帧发布和回环后端；场景局部变化通过受门控的 `map_update.*` 三层机制增量维护（L0 底图地面/高墙锚点锁定、L1 静态增删补丁与大变更异步落盘、L2 瞬态车辆作业层永不落盘）。

## 构建与运行

在 Super-LIO 仓库根目录执行：

```bash
source /opt/ros/<ros_distro>/setup.bash
colcon build --base-paths src --packages-up-to super_lio --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

ros2 run super_lio run_loclite_online \
  --config "$(ros2 pkg prefix --share super_lio)/config/loclite_livox.yaml" \
  --map_path /path/to/map_dir
```

冷启动依赖的 KISS-Matcher 与 GenZ-ICP 已 vendored 在 `src/super_lio/thirdparty/`；首次 CMake 配置会从 GitHub 下载 KISS-Matcher 的依赖 ROBIN（含 PMC / xenium），需要联网。

与 hikari_loclite 的在线命令相比，仅包名改成 `super_lio`；`--config <yaml>`、`--config=<yaml>`、`--map_path <dir>` 和 `--map_path=<dir>` 均支持。配置参数请放在 `--ros-args` 之前。地图目录应包含 `global.pcd`。

```bash
ros2 launch super_lio loclite.launch.py \
  config:=/path/to/loclite_livox.yaml \
  map_path:=/path/to/map_dir
```

地图路径优先级：CLI / launch 在的 `map_path` → 配置 `system.map_path` 下的 `global.pcd` → `fixed_map.global_pcd`。路径以当前工作目录解析，相对路径不会拼接源码目录；部署建议使用绝对路径。地图不存在、为空或加载失败时进程非零退出。

配置采用 **Super-LIO 的 ROS 2 YAML 格式**（`/**: ros__parameters:`），不能直接传入 hikari_loclite 的原始 YAML。使用本包 `config/loclite_livox.yaml`，按传感器调整 `lio.sensor.*`、`lio.ros.*`、`lio.extrinsic.lidar_imu`。后者表示 IMU ← LiDAR，平移单位为米，旋转矩阵沿用 Super-LIO 原有排列约定。

## 初始化与恢复

初始化在设备**静止**时累积 10 帧点云与 IMU（重力拉平），对每个候选位姿执行 NDT 粗配 → [GenZ-ICP](https://github.com/cocel-postech/genz-icp) 精配 → **FC 假阳性屏障**，通过后开始跟踪。候选来源：

1. **`/initialpose`**（RViz 2D Pose Estimate）：默认给出 **map ← base_link** 初值。消息头仍填 map。后台任务结束后优先处理新初值。
2. **开机与重新启用**。先以 `reloc.origin_prior.{x,y,z}` 为中心枚举航向，默认每 45° 一个初值。没有通过的候选时，再用 [KISS-Matcher](https://github.com/MIT-SPARK/KISS-Matcher) 在整张固定图上搜索。
   - `reloc.origin_prior.workers` 默认 4，范围 1 到 4。每路独立使用 NDT，额外索引占用内存，设为 1 可串行运行。全部候选完成后按原顺序比较，若通过的候选彼此与最优解偏差超过歧义阈值，本轮拒绝。
   - `reloc.origin_prior.adaptive_verify` 默认开启。仅首轮原点匹配通过且无歧义时，按最优候选的 FC 指标缩短验证窗口。下表每行条件需同时满足，优先采用较短窗口。未满足、重试或关闭此开关时使用完整窗口。手动初值、KISS 和运行中恢复沿用原验证策略。

     | 验证帧数 | 总内点率 ≥ | 墙面内点率 ≥ | 覆盖率 ≥ | RMSE ≤ | 平移修正 ≤ | 旋转修正 ≤ |
     |---|---|---|---|---|---|---|
     | 3 | 95% | 90% | 87.5% | 0.05 m | 0.5 m | 5° |
     | 5 | 90% | 85% | 75% | 0.065 m | 1 m | 10° |

     窗口不超过 `reloc.verify.frames`（默认 10，设为 0 仍关闭冷启动验证）。逐帧验证通过前保持 INIT，不发布定位。阈值为初始建议值，部署前应回放重复结构场景并测量资源占用。
3. **运行中 LOST**。本次启用期间已完成初始化后，自动恢复跳过原点搜索。优先围绕可信位置推算的中心搜索三个航向，俯仰和横滚取自当前重力方向。缺少连续推算时，仅在最近通过初始化验证的位置仍在有效期内且之后没有运动证据时，使用该位置作单个初值。局部匹配没有通过时尝试 KISS。局部结果在跟踪验证阶段失败后，下一轮跳过局部初值，仍用有效预测检查全局候选。没有可用来源时等待 `/initialpose`。手动初值可覆盖自动恢复，成功后重新建立参考。

### 可信位置与恢复验证

- 定位器按激光扫描结束时间选择轮速样本。使用底盘到 IMU 的外参、杆臂和去偏陀螺仪推算 IMU 位姿，避免用发生漂移的滤波速度积分。轮速过期、运动时缺少外参、角速度矛盾、扫描逆序或间隔超过 0.5 秒时撤销推算。跟踪重置保留有效参考，停用或恢复出厂地图时清除。
- 启用 `reloc.last_pose.enable` 时，预测中心允许的平移误差为 `min(last_pose.max_delta_trans, recovery.base_radius + recovery.travel_error × 累计轮速路程)`，默认从 0.5 m 增长到最多 1 m。旋转误差上限由 `reloc.last_pose.max_delta_rot_deg` 控制。局部和 KISS 候选都要通过该检查。参考在 `reloc.recovery.max_age` 秒后过期，默认 30 秒。
- 可信参考只在可靠轮速和 IMU 支持下刷新。连续 `reloc.recovery.trust_frames` 帧（默认 5 帧）满足基图匹配要求才允许刷新。复用 `map_update` 下的匹配数、比例、基图墙面数和 RMSE 阈值，即使关闭地图写入也生效。停车期间不跟随小幅连续漂移移动参考点。
- 车辆速度与轮速推算的 IMU 速度相差超过 `reloc.recovery.max_velocity_error`（默认 0.25 m/s），或位姿超出有效推算范围时，暂停该帧地图采集和定位输出。连续 `reloc.recovery.conflict_frames` 帧（默认 3 帧）冲突触发 LOST。
- 运行中自动恢复至少验证 1 帧，默认 10 帧。验证时检测到确认运动、速度矛盾或超出有效预测范围会拒绝结果。静止漂移上限取 `reloc.verify.max_still_drift` 与 `reloc.recovery.max_still_drift`（默认 0.08 m）中较小者。开机和手动验证沿用原阈值。

建议用同一份地图和带时间戳的激光、IMU、轮速、TF 及运动指令回放，对照固定地标检查恢复误差。覆盖倒车停车、原地转向、轮速中断、打滑和人工搬运。若车辆被外力搬动或轮速失真，独立推算也可能失效，应核实全局结果或提供人工初值。

FC 对精配结果逐项检查，全部通过才接受：0.3 m 内点率 ≥ 0.85、墙面带（传感器高度 −0.5～+1.0 m，排除地面和天花板）内点率 ≥ 0.8、有观测的 45° 扇区覆盖率 ≥ 0.5、内点 RMSE ≤ 0.08 m、相对候选初值的位移/转角不超限。若多个候选都通过但彼此相距 > 1 m 或 > 10°，判为对称歧义，整个窗口放弃（不再退到 KISS）并用下一窗口重试；KISS 还要求至少 `reloc.kiss.min_agreeing_candidates`（默认 2）个候选通过且一致，避免退化场景里单个候选碰巧对上。冷启动失败会持续重试（`reloc.cold_start.max_attempts`，0 = 不限），运动中累积的点云通常过不了 FC，因此设备需静止等待；状态为 1（INIT）。日志前缀 `[FC-Init]` 会列出每个候选的各项指标。

默认阈值来自一条 Mid360 bag 与同一次建图的地图（真匹配 1.0 / 1.0 / 0.05 m，最强错匹配 0.875 / 0.77 / 0.10 m）；跨天、场景有变化的地图会让真匹配内点率下降，请用实际地图 + bag 复核后再调 `reloc.fc.*`。整图 KISS 的目标点数上限为 `reloc.kiss.max_target_points`（0.2 m 降采样后），超出时禁用 KISS。

```bash
ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  '{header: {frame_id: map}, pose: {pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}}'
```

`reloc.initial_pose_frame` 指定消息描述的车体坐标系。默认 base_link。若与 system.base_frame_id 相同则使用配置外参，否则查询雷达到车体的 TF（关闭轮速 TF 且车体系匹配时使用配置外参）。缺少 TF 时等待重试。二维车头方向结合 IMU 重力恢复倾角，完整三维车体姿态和位置按外参转换。旧发布端发送雷达位姿时，将该参数设为 system.lidar_frame_id 的实际值（如 livox_frame）。非法数值、零四元数、非地图 frame 会被拒绝。运行中可再次发送初值，暂停输出并重新验证。`lio.relocation.init_pose` 是旧重定位入口的配置，纯定位模式使用 `/initialpose`。

`~/set_active` 服务可停用/启用传感器订阅（`loclite.launch.py` 启动时节点名为 `super_lio_loc`，即 `/super_lio_loc/set_active`；`ros2 run` 直接启动时为 `/super_lio/set_active`，与同样用 `ros2 run` 启动的建图节点同名，同时运行时需用 `--ros-args -r __node:=<name>` 改名）；重新启用后重新发送 `/initialpose`，固定地图仍保留。有效匹配不足或输入掉线后停止发布跟踪位姿，转入等待初值恢复流程。

## 输出约定

| Topic | 类型 | 内容 |
|---|---|---|
| `/hikari_loc/odom` | `nav_msgs/msg/Odometry` | map ← lidar_frame；线速度在 lidar_frame 中表达 |
| `/hikari_loc/path` | `nav_msgs/msg/Path` | map 下雷达轨迹；最小间隔 0.1 s，最多 5000 点，重新初始化时清空 |
| `/pcdmap` | `sensor_msgs/msg/PointCloud2` | map 下固定地图，可靠、transient-local、深度 1，支持晚订阅 |
| `/hikari_loc/loc_state` | `std_msgs/msg/Int32` | 与 hikari_loclite 同一枚举编号 |
| `/hikari_loc/ndt_status` | `std_msgs/msg/Int32` | 固定 0，单层 NDT |
| `/hikari_loc/loc_status` | `visualization_msgs/msg/Marker` | 定位状态文字 |
| `/hikari_loc/status` | `std_msgs/msg/Float32MultiArray` | `[state, ndt_conf, imu_age_s, lidar_age_s, fps, in_map]` |
| `/hikari_loc/map_patch` | `sensor_msgs/msg/PointCloud2` | L1 场景变化补丁点云（`+1` 新增、`-1` 擦除，transient-local） |

### 动态改图与回滚服务

启用 `map_update.enable`（默认开启）时，节点仅在状态 2（GOOD）、非验证窗口、非静止且 L0 底图支撑比例达标的关键帧上累积多视角证据，确认静态新增障碍或射线擦除已搬离的旧物体；`vehicle.*` 与 `/driverseat_*` 区域自动豁免且绝不写入持久层。当未提交的 L1 变更达到 `map_update.min_changed_voxels` 或连通块达到 `map_update.min_cluster_voxels` 时，后台线程先将出厂地图备份至 `<map_path>/patch/*.origin.*`，再原子更新 `global.pcd`、`map.pgm` / `map.yaml`（可选通知 `/map_server/load_map`）并热切换 NDT / GenZ-ICP / FC / KISS 目标点云。调用 `~/reset_map_to_origin`（`std_srvs/srv/Trigger`）可一键从备份还原出厂 `global.pcd` 与 `map.pgm` 并清空内存补丁。

### 定位状态

`loc_state` 与 `status[0]` 使用 hikari_loclite 的同一组编号，本实现用到其中 1/2/3/4/5：

| 值 | 名称 | 本实现中的含义 | 输出 |
|---|---|---|---|
| 0 | 未初始化 | 未使用 | — |
| 1 | INIT | 收到 `/initialpose` 或冷启动开始累积点云，正在配准；配准通过后在验证窗口（首轮原点匹配可缩短）内仍保持 1 | 不发布 odom / path / TF |
| 2 | GOOD | 初始化配准与验证窗口均已通过，且当前帧有效匹配 ≥ 10 点、状态有限、IMU 和雷达未超时 | 发布 odom / path / TF，`fps`、`in_map=1` 有效 |
| 3 | DEGRADED | 处于 GOOD 且静止（ZUPT 或姿态保持生效，轮速确认静止或回退指令空闲）时 IMU / 雷达超时：位姿保持不变，不复位滤波器 | 无新数据故不发布新位姿，`in_map=1` |
| 4 | LOST | 跟踪中有效匹配 < 10 点或状态非有限；或处于 GOOD 且非静止时 IMU / 雷达超时（默认 1 / 2 秒）；或 DEGRADED 期间收到运动指令、断流超过 `runtime.still_dropout_max_sec`（默认 5 秒） | 停止发布新位姿 |
| 5 | WAIT_FOR_INITIALPOSE | 节点启动初值、重置后、冷启动达到 `reloc.cold_start.max_attempts` 仍失败、或节点被 `set_active` 停用 | 不发布位姿 |

状态转移：

| 从 | 到 | 条件 |
|---|---|---|
| 5 | 1 | 收到 `/initialpose`，或冷启动可用（`reloc.cold_start.enable` 且有 KISS 或原点先验、次数未用尽）并开始累积 |
| 1 | 1 | 配准失败：清空累积重试（手动初值等待重发或冷启动继续） |
| 1 | 5 | 冷启动配准失败且次数已用尽 |
| 1 | 2 | 配准通过且验证窗口逐帧通过（`reloc.verify.frames=0` 时配准通过即为 2） |
| 1 | 5 | 验证窗口内某帧未通过：下一处理周期重置 |
| 1（验证窗口）/ 2 | 4 | 有效匹配 < 10 点或状态非有限；仅 2 时另有非静止状态下的 IMU / 雷达超时 |
| 2 | 3 | 静止时 IMU / 雷达超时（打印 WARNING） |
| 3 | 2 | 数据恢复且已输出一帧有效跟踪结果 |
| 3 | 4 | 收到运动指令，或断流超过 `runtime.still_dropout_max_sec`；恢复后的首帧匹配 < 10 点同样进入 4 |
| 4 | 5 | 下一处理周期重置滤波器；若冷启动仍可用随即进入 1 自动重定位（运行中先尝试可信局部初值，再尝试 KISS，不回到原点搜索），否则等待 `/initialpose` |
| 任意 | 1 | 收到新的 `/initialpose`：重置后重新配准 |
| 任意 | 5 | `set_active` 停用 |
- 姿态保持（`hold`）在状态 2 / 3 下运行，车旁地图更新与 `map_update` 场景改图只在状态 2 下运行，避免把未验证或已丢失的位姿写入结果。
- GOOD 仅表示通过初始化配准且跟踪有足够匹配，不代表 hikari_loclite 的完整稳定性/退化判定。

`ndt_conf=-1` 表示不可用，不能把 PCL 的 ICP fitness 当成 hikari_loclite 的 NDT 置信度。未收到输入时 age 为 -1。状态以 5 Hz 发布；默认 IMU / 雷达掉线阈值为 1 / 2 秒。

纯定位不发布旧 `/lio/*` 输出；SC 专用调试 topic、手动全局重定位服务及 `run_loclite_offline` 不在此模式中。可使用普通 rosbag 回放验证（从设备静止的时刻开始回放即可触发冷启动）：

```bash
ros2 launch super_lio loclite.launch.py map_path:=/path/to/map_dir use_sim_time:=true
# 另一个终端；初始化时保持对应 bag 段静止，冷启动自动进行，也可发送 /initialpose
ros2 bag play /path/to/bag --clock
```

车辆层采集期间，`/driverseat_in_done` 为真时停止并保留，为假时停止并清除本次临时层。没有正在进行的采集时忽略完成消息。车速超过 `reloc.verify.max_speed` 或匹配率低于 `reloc.verify.min_match_ratio` 的扫描不写入车辆层。

## 轮速融合

跟踪时默认订阅 `/wheel_speed`（`nav_msgs/msg/Odometry`），使用驱动轴中心在底盘坐标系下的平面速度和偏航角速度。请核对 `wheel_odom.frame_id`、雷达到底盘的静态 TF 和 `base_to_wheel_xyz`。没有 TF 时仍可判断静止，但会跳过运动速度融合。

轮速、雷达和 ROS 节点应使用同一时钟。每帧选择不晚于扫描结束的最近轮速，允许最大间隔 0.25 秒。零时间戳按节点接收时间处理。

### 扫描匹配前

- **速度融合**。每个时间戳最多融合一次。直行、转弯和纯旋转都检查轮速与底盘坐标系下去偏陀螺仪的偏航角速度差，默认上限为 `wheel_odom.max_yaw_error`（0.15 rad/s）。轮速报告转动时还检查旋转方向。未取得 TF 时允许在有效期内重试，已被创新量或角速度检查拒绝的样本不再使用。复用已接受的样本时，仍需通过当前帧的一致性检查。
- **静止约束**。只统计最后一次运动指令之后连续静止的轮速样本，至少覆盖 `wheel_odom.still_hold_sec`（默认 0.2 秒）。轮速超时后再等待一个确认周期才能使用指令回退，默认距最后一条轮速至少 0.45 秒。回退要求指令源在线，且距最后一次运动指令至少 `still.cmd_hold_sec`（默认 1 秒）。两条路径均要求 IMU 平稳，预测速度不超过 `wheel_odom.still_max_speed`（默认 0.08 m/s）和启用的 `wheel_odom.max_innovation`。
- **断流看门狗**。轮速确认静止时以实际轮速样本时间为准，指令回退时以扫描结束时间为准。更早的乱序运动包不会撤销静止状态，更新的运动事件会使旧的静止证据失效。

### 扫描匹配后

- **运动确认**。启用 `reloc.still_gate` 时，初始化窗口和后台配准期间的运动指令或运动轮速会使本次结果失效。验证期间，可信轮速可以确认运动。缺少 TF 时可结合轮速幅值和连续两帧的同向位移判断平移。没有轮速时，平移回退还需要扫描结束前的近期运动指令。旋转回退要求连续转动且与陀螺仪方向、幅值一致。证据不足时继续检查静止漂移。
- **地图采集**。车辆临时层和动态地图都要求运动已确认，且当前帧匹配后的位姿变化与估计速度或陀螺仪一致。仅有运动指令、车轮空转但位姿不变、单帧回退跳变，都不会开启地图采集。暂停采集时仍处理已提交的后台任务。

连续性检查使用扫描结束时间，帧间隔超过 0.5 秒时重新积累。单帧平移量需超过 1 mm 和线速度静止阈值乘以帧间隔，转角需超过 0.001 rad 和角速度静止阈值乘以帧间隔。方向一致要求向量夹角余弦大于 0.7。极慢移动可能暂时达不到采集门限。

## TF

默认配置：

```text
map → livox_frame → level_frame
```

- `common.map_frame_id` 默认 `map`。
- `system.lidar_frame_id` 默认 `livox_frame`，也是 odom 的 child frame，不随输入点云 header 自动改变。
- `system.base_frame_id` 默认 `livox_frame`。若改成 `base_link`，动态 TF 为 `map → base_link`，计算式为 `T_map_lidar × inverse(T_base_lidar)`。外参由 `system.base_to_lidar_{x,y,z,roll,pitch,yaw}` 指定，角度单位为弧度。请由机器人已有 TF 发布器提供与该外参一致的 `base_link → livox_frame` 静态变换。
- `livox_frame → level_frame` 是零平移旋转，去掉 roll/pitch、保留地图中的 yaw。这里按滤波后的雷达姿态直接计算，未移植 hikari_loclite 的独立重力低通滤波器。
- TF、odom 使用雷达帧末时间戳。此模式不做 IMU 高频 TF 外推。重初始化和 LOST 期间不发布新位姿。

## 验证

构建并加载环境后，在独立 ROS domain 运行合成地图集成测试：

```bash
ROS_DOMAIN_ID=173 python3 src/super_lio/test/localization_smoke.py
```

测试覆盖轮速运动否决、延迟轮速包、受阻时暂停采集、有轮速及禁用轮速或缺少 TF 的地图采集与恢复、CLI 错误处理、固定地图晚订阅、等待初值、`/initialpose` 的 NDT/GenZ-ICP/FC 初始化、原点先验冷启动、雷达位姿/TF/状态接口、重复初值、停用/重新启用和地图文件不变。真实场景中的精度、动态干扰与长时间漂移仍需用对应地图和 rosbag 评估。
