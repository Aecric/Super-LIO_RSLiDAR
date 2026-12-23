# Super-LIO 训练数据录制

在车辆上加载 ROS 2、Livox 和底盘消息包的环境。在工作区根目录构建并加载新消息，重启建图或定位节点。录制终端也需要加载相同环境。

```bash
colcon build --packages-up-to super_lio
source install/setup.bash
ros2 interface show super_lio/msg/MatchingQuality
ros2 run super_lio record_motion A01_static --duration 120
```

也可直接执行 Python 脚本。旧节点仍能录制原有话题，只有更新后的节点会发布匹配质量。

```bash
python3 src/super_lio/scripts/record_motion.py --help
python3 src/super_lio/scripts/record_motion.py first --dry-run
python3 src/super_lio/scripts/record_motion.py first -t 300
python3 src/super_lio/scripts/record_motion.py B01_corridor -p train --split 600 -o /data/bags
python3 src/super_lio/scripts/record_motion.py B02_open --skip /livox/pointcloud --add /clock
```

- 默认保存至 `~/datasets/motion_moe/场景_预设_年月日_时分秒`。按 Ctrl+C 停止，等待保存完成。`-t` 包含启动和发现话题时间，`--split` 只控制分卷，单位均为秒。
- `train` 录制 Livox 原始点云、两路 IMU、两路扫描、轮速、控制指令、里程计、两路匹配质量、定位状态、初始位姿、TF 和诊断。默认 `full` 还包括 PointCloud2、CAN 反馈、去畸变点云、控制状态和日志等。用 `--dry-run` 查看具体清单。`--add` 和 `--skip` 可以重复。
- 录制期间保持话题发现，结束时读取 metadata.yaml 报告未收到消息的话题。事件未触发、节点未启用时部分话题为空属正常。若只录到日志或参数事件，工具返回非零退出码。首轮用 `ros2 bag info <录包目录>` 核对 IMU、点云、轮速和相应质量话题的计数，确认静态 TF 完整，另存车辆外参、参数和地图。
- 长时间采集前确认 `/livox/lidar` 是实际输入。若只发布 `/livox/pointcloud`，精简预设需加 `--skip /livox/lidar --add /livox/pointcloud`。

## 匹配质量

建图使用 `/lio/matching_quality`，地图定位使用 `/hikari_loc/matching_quality`。两者均为 `super_lio/msg/MatchingQuality`，使用 best-effort QoS。有订阅者时，每次执行跟踪观测更新后按激光帧末时间发布。初始化、传感器断流以及进入匹配前丢弃的帧没有质量消息。

```bash
ros2 topic echo /hikari_loc/matching_quality --qos-reliability best_effort --once
```

- 点数依次对应原始输入、驱动消息解析与筛选后、体素降采样后和最后一次匹配有效点。匹配率以降采样点数为分母。残差单位为米，标准差使用有符号残差。无匹配时比率为零，残差和谱信息为 NaN。
- 几何信息只使用激光点到平面的雅可比，旋转列除以固定的 5 m 参考长度，再按匹配点数取平均。特征值从小到大，特征向量按列存放，矩阵按行展开。最小值不超过最大值的 1e-12 倍时条件数为正无穷。训练前要显式处理非有限值。
- 状态顺序为 IMU 局部旋转、世界系平移。协方差和修正量来自联合滤波更新，旋转修正采用旋转向量，单位 rad。质量消息早于最终定位有效性检查，不能单独作为真值。训练当前帧融合策略时应避免把该帧更新后的状态当作更新前输入。
- 轮速指标来自定位节点。无有效轮速或缺少外参、IMU 统计时，误差为 NaN。`wheel_accepted` 仅表示本帧滤波器实际使用了轮速速度观测。静止零速约束由 `zupt_active` 单独标记。
