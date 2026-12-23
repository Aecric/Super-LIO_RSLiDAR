#!/usr/bin/env python3
"""Record a Super-LIO training run using the ROS 2 rosbag recorder."""
import argparse
from datetime import datetime
from pathlib import Path
import shlex
import signal
import subprocess
import sys


TRAIN = """
/livox/imu /livox/lidar /imu /wheel_speed /scan1 /scan2
/cmd_vel /odom /robot_odom
/lio/odom /lio/imu/odom /lio/robo/odom /lio/matching_quality
/hikari_loc/odom /hikari_loc/imu_prediction /hikari_loc/loc_state
/hikari_loc/status /hikari_loc/matching_quality /initialpose
/tf /tf_static /diagnostics
""".split()

EXTRA = """
/livox/pointcloud /from_can_bus /control_command /emergency_stop
/lio/odom_body /lio/cloud_body /hikari_loc/ndt_status
/state_estimation /state_estimation2 /navigation/raw_cmd_vel
/navigation/control_state /navigation/mpc_debug /parameter_events /rosout
""".split()


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser(description="录制 Super-LIO 训练数据，按 Ctrl+C 停止并保存")
    parser.add_argument("scene", nargs="?", default="motion", help="场景名称，如 A01_static")
    parser.add_argument("-p", "--profile", choices=["full", "train"], default="full",
                        help="full 首次完整试采（默认），train 长期精简采集")
    parser.add_argument("-o", "--output", type=Path, default=Path("~/datasets/motion_moe"),
                        help="保存目录，自动创建带时间戳的子目录")
    parser.add_argument("-t", "--duration", type=positive, help="自动停止秒数，默认持续录制")
    parser.add_argument("--split", type=positive, help="每隔多少秒分卷")
    parser.add_argument("--add", action="append", default=[], help="增加一个话题，可重复")
    parser.add_argument("--skip", action="append", default=[], help="跳过一个话题，可重复")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令")
    args = parser.parse_args()
    if not args.scene or any(not (c.isalnum() or c in '_-') for c in args.scene):
        parser.error("场景名称仅支持字母、数字、中文、下划线和短横线")
    topics = TRAIN + (EXTRA if args.profile == "full" else []) + args.add
    if any(not topic.startswith("/") for topic in args.add):
        parser.error("--add 需要以 / 开头的完整话题名")
    for topic in args.skip:
        if topic not in topics:
            parser.error(f"{topic} 不在当前录制清单中")
    args.topics = [t for t in dict.fromkeys(topics) if t not in args.skip]
    if not args.topics:
        parser.error("录制清单为空")
    return args


def record(cmd, duration):
    # Forward a single SIGINT, giving rosbag time to flush and write metadata.
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True) as recorder:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            return recorder.wait(timeout=duration)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("\n正在保存录包，请等待写入完成…", flush=True)
            recorder.send_signal(signal.SIGINT)
            return recorder.wait()


def main():
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bag = args.output.expanduser() / f"{args.scene}_{args.profile}_{stamp}"
    cmd = ["ros2", "bag", "record", "-o", str(bag)]
    if args.split:
        cmd.extend(["--max-bag-duration", str(args.split)])
    cmd.extend(args.topics)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0

    import yaml
    bag.parent.mkdir(parents=True, exist_ok=True)
    if bag.exists():
        sys.exit(f"录包目录已存在，未覆盖 {bag}")
    code = record(cmd, args.duration)
    if code not in (0, -signal.SIGINT, 130):
        sys.exit(f"ros2 bag record 退出码 {code}，请检查上方日志")
    metadata = bag / "metadata.yaml"
    if not metadata.is_file():
        sys.exit(f"未找到 {metadata}，请检查录制日志")
    info = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
    counts = {t["topic_metadata"]["name"]: t["message_count"]
              for t in info["topics_with_message_count"]}
    print(f"录包目录 {bag}，共 {info['message_count']} 条消息")
    missing = [t for t in args.topics if not counts.get(t)]
    if missing:
        print("以下话题未录到消息（含未触发的事件话题）", *missing, sep="\n  ", file=sys.stderr)
    # The recorder can populate /rosout even when no vehicle is connected.
    if not any(n for topic, n in counts.items() if topic not in ("/rosout", "/parameter_events")):
        sys.exit("未录到车辆数据，请检查 ROS 域、话题名及消息类型")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        sys.exit(str(error))
