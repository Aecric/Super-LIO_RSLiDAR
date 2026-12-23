#!/usr/bin/env python3
"""ROS integration smoke test. Run after sourcing a built super_lio workspace.

Creates a synthetic fixed map and stationary Livox/IMU stream in a temporary
folder. No robot or real map is needed. Use an isolated ROS_DOMAIN_ID.
"""
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from livox_ros_driver2.msg import CustomMsg, CustomPoint
from nav_msgs.msg import Odometry, Path as RosPath
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Int32, Float32MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_msgs.msg import TFMessage


# Three offset planes constrain all six pose dimensions.
POINTS = [p for a in range(-20, 21) for b in range(-10, 21)
          for p in ((4.0, a * .13, b * .13), (a * .13, 3.5, b * .13), (a * .13, b * .13, -.8))]
YAW = .3
C, S = math.cos(YAW), math.sin(YAW)


def write_map(directory):
    """Fixed map = the scan seen from map<-lidar (2, -1, .6, yaw .3)."""
    world = [(C*x-S*y+2, S*x+C*y-1, z+.6) for x, y, z in POINTS]
    map_file = Path(directory) / 'global.pcd'
    map_file.write_text('VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n'
                        'TYPE F F F F\nCOUNT 1 1 1 1\n'
                        f'WIDTH {len(world)}\nHEIGHT 1\nPOINTS {len(world)}\nDATA ascii\n' +
                        ''.join(f'{x} {y} {z} 10\n' for x, y, z in world))
    return map_file


class LocalizationSmoke(unittest.TestCase):
    def test_launch_map_override(self):
        share = Path(get_package_share_directory('super_lio'))
        with tempfile.TemporaryDirectory(prefix='super-lio-launch-test-') as directory:
            config = Path(directory) / 'loclite.yaml'
            config.write_text((share / 'config/loclite_livox.yaml').read_text().replace(
                'system.map_path: ""', 'system.map_path: "/nonexistent/config-map"'))
            (Path(directory) / 'global.pcd').write_text(
                'VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n'
                'TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3 4\n')
            with tempfile.TemporaryFile(mode='w+') as output:
                process = subprocess.Popen([
                    'ros2', 'launch', 'super_lio', 'loclite.launch.py',
                    'config:='+str(config), 'map_path:='+directory,
                    'use_sim_time:=true'], stdout=output, stderr=output)
                try:
                    time.sleep(3)
                    self.assertIsNone(process.poll())
                finally:
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=10)
                output.seek(0)
                text = output.read()
                self.assertIn('Map init success', text)
                self.assertNotIn('process has died', text)

    def test_fixed_map_session(self):
        executable = str(Path(get_package_prefix('super_lio')) / 'lib/super_lio/run_loclite_online')
        config = str(Path(get_package_share_directory('super_lio')) / 'config/loclite_livox.yaml')
        self.assertEqual(subprocess.run([executable, '--help'], capture_output=True).returncode, 0)
        self.assertNotEqual(subprocess.run([executable, '--config'], capture_output=True).returncode, 0)
        self.assertNotEqual(subprocess.run([executable, '--config', config, '--map_path',
                                           '/nonexistent/super-lio-map'], capture_output=True).returncode, 0)
        with tempfile.TemporaryDirectory(prefix='super-lio-loc-test-') as directory:
            points, yaw, c, s = POINTS, YAW, C, S
            map_file = write_map(directory)
            original = map_file.read_bytes()
            log = open(Path(directory) / 'node.log', 'w+')
            # This session covers the /initialpose workflow; cold start has its own test.
            process = subprocess.Popen([executable, '--config='+config, '--map_path='+directory,
                                       '--ros-args', '-p', 'system.base_frame_id:=base_link',
                                       '-p', 'system.base_to_lidar_x:=0.4',
                                       '-p', 'reloc.cold_start.enable:=false'],
                                       stdout=log, stderr=log)
            rclpy.init()
            node = rclpy.create_node('localization_smoke')
            odoms, paths, transforms, states, maps, rich = [], [], [], [], [], []
            predictions = []
            subscriptions = [
                node.create_subscription(Odometry, '/hikari_loc/odom', odoms.append, 10),
                node.create_subscription(Odometry, '/hikari_loc/imu_prediction', predictions.append,
                                         qos_profile_sensor_data),
                node.create_subscription(RosPath, '/hikari_loc/path', paths.append, 10),
                node.create_subscription(TFMessage, '/tf', lambda msg: transforms.extend(msg.transforms), 100),
                node.create_subscription(Int32, '/hikari_loc/loc_state', lambda msg: states.append(msg.data), 10),
                node.create_subscription(Float32MultiArray, '/hikari_loc/status', rich.append, 10),
                node.create_subscription(PointCloud2, '/pcdmap', maps.append,
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)),
            ]
            imu_pub = node.create_publisher(Imu, '/livox/imu', 50)
            lidar_pub = node.create_publisher(CustomMsg, '/livox/lidar', 10)
            initial_pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)

            def spin_for(seconds, feed=False):
                end = time.monotonic() + seconds
                counter = 0
                while time.monotonic() < end:
                    self.assertIsNone(process.poll(), 'localization node exited')
                    if feed:
                        stamp = node.get_clock().now().to_msg()
                        imu = Imu()
                        imu.header.stamp = stamp
                        imu.linear_acceleration.z = 9.7946
                        imu_pub.publish(imu)
                        if counter % 5 == 0:
                            scan = CustomMsg()
                            scan.header.stamp = stamp
                            scan.header.frame_id = 'raw_sensor_frame'
                            scan.point_num = len(points)
                            scan.points = [CustomPoint(x=float(x), y=float(y), z=float(z),
                                reflectivity=10, tag=0, line=0,
                                offset_time=int(i * 50_000_000 / len(points)))
                                for i, (x, y, z) in enumerate(points)]
                            lidar_pub.publish(scan)
                        counter += 1
                    rclpy.spin_once(node, timeout_sec=.01)
                    time.sleep(.01)

            def initial():
                pose = PoseWithCovarianceStamped()
                pose.header.frame_id = 'map'
                pose.pose.pose.position.x = 2. - .4 * math.cos(yaw)
                pose.pose.pose.position.y = -1. - .4 * math.sin(yaw)
                pose.pose.pose.position.z = .6
                pose.pose.pose.orientation.z = math.sin(yaw/2)
                pose.pose.pose.orientation.w = math.cos(yaw/2)
                initial_pub.publish(pose)

            try:
                spin_for(2)
                self.assertIn(5, states)
                self.assertTrue(maps, 'late subscriber must receive transient-local map')
                self.assertEqual(maps[-1].header.frame_id, 'map')
                spin_for(.5, feed=True)
                self.assertFalse(odoms, 'must wait for initialpose')
                self.assertFalse(predictions, 'prediction must wait for a validated pose')
                initial()
                spin_for(6, feed=True)
                self.assertTrue(odoms, 'registration should succeed')
                self.assertGreater(len(predictions), 1)
                predicted = predictions[-1]
                self.assertEqual((predicted.header.frame_id, predicted.child_frame_id), ('map', 'base_link'))
                self.assertAlmostEqual(predicted.pose.pose.position.x, 2. - .4*c, delta=.15)
                self.assertAlmostEqual(predicted.pose.pose.position.y, -1. - .4*s, delta=.15)
                stamps = [(p.header.stamp.sec, p.header.stamp.nanosec) for p in predictions]
                self.assertTrue(all(a < b for a, b in zip(stamps, stamps[1:])))
                log.flush()
                log.seek(0)
                diagnostic = log.read()
                self.assertIn('[LidarTiming]', diagnostic)
                self.assertIn('[ImuPrediction] anchor=', diagnostic)
                odom = odoms[-1]
                self.assertEqual((odom.header.frame_id, odom.child_frame_id), ('map', 'livox_frame'))
                self.assertAlmostEqual(odom.pose.pose.position.x, 2., delta=.15)
                self.assertAlmostEqual(odom.pose.pose.position.y, -1., delta=.15)
                self.assertAlmostEqual(odom.pose.pose.position.z, .6, delta=.15)
                self.assertTrue(paths)
                self.assertEqual(paths[-1].poses[-1].header.frame_id, 'map')
                self.assertIn(('map', 'base_link'), [(t.header.frame_id, t.child_frame_id) for t in transforms])
                base_tf = [t for t in transforms if t.child_frame_id == 'base_link'][-1]
                self.assertAlmostEqual(base_tf.transform.translation.x, 2. - .4*c, delta=.15)
                self.assertAlmostEqual(base_tf.transform.translation.y, -1. - .4*s, delta=.15)
                self.assertIn(('livox_frame', 'level_frame'), [(t.header.frame_id, t.child_frame_id) for t in transforms])
                self.assertNotIn('world', [t.header.frame_id for t in transforms])
                self.assertEqual(len(rich[-1].data), 6)
                self.assertEqual(rich[-1].data[1], -1.)
                self.assertIn(2, states)
                count = len(odoms)
                initial()
                spin_for(4, feed=True)
                self.assertGreater(len(odoms), count, 'repeated initialpose must reacquire')
                client = node.create_client(SetBool, '/super_lio/set_active')
                self.assertTrue(client.wait_for_service(timeout_sec=2))
                for active in [False, True]:
                    future = client.call_async(SetBool.Request(data=active))
                    rclpy.spin_until_future_complete(node, future, timeout_sec=2)
                    self.assertTrue(future.result().success)
                    spin_for(.3)
                count = len(odoms)
                initial()
                spin_for(4, feed=True)
                self.assertGreater(len(odoms), count, 'reactivation must preserve fixed map')
                spin_for(2.5)
                self.assertTrue(4 in states[-15:] or 5 in states[-15:], 'watchdog must leave GOOD')
                self.assertEqual(map_file.read_bytes(), original)
                self.assertEqual(list(Path(directory).glob('*.pcd')), [map_file])
            except Exception:
                log.flush()
                log.seek(0)
                print(log.read()[-12000:])
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()

    def test_cold_start_origin_prior(self):
        """No /initialpose: the origin prior (set to the true spot) localizes."""
        executable = str(Path(get_package_prefix('super_lio')) / 'lib/super_lio/run_loclite_online')
        config = str(Path(get_package_share_directory('super_lio')) / 'config/loclite_livox.yaml')
        with tempfile.TemporaryDirectory(prefix='super-lio-cold-test-') as directory:
            write_map(directory)
            log = open(Path(directory) / 'node.log', 'w+')
            process = subprocess.Popen([executable, '--config='+config, '--map_path='+directory,
                                       '--ros-args', '-p', 'reloc.origin_prior.x:=2.0',
                                       '-p', 'reloc.origin_prior.y:=-1.0',
                                       '-p', 'reloc.origin_prior.z:=0.6',
                                       # Exercise two opposite headings without the 90-degree symmetry.
                                       '-p', 'reloc.origin_prior.yaw_step_deg:=180.0'],
                                       stdout=log, stderr=log)
            rclpy.init()
            node = rclpy.create_node('cold_start_smoke')
            odoms, states = [], []
            node.create_subscription(Odometry, '/hikari_loc/odom', odoms.append, 10)
            node.create_subscription(Int32, '/hikari_loc/loc_state', lambda msg: states.append(msg.data), 10)
            imu_pub = node.create_publisher(Imu, '/livox/imu', 50)
            lidar_pub = node.create_publisher(CustomMsg, '/livox/lidar', 10)
            try:
                end = time.monotonic() + 15
                counter = 0
                while time.monotonic() < end and not odoms:
                    self.assertIsNone(process.poll(), 'localization node exited')
                    stamp = node.get_clock().now().to_msg()
                    imu = Imu()
                    imu.header.stamp = stamp
                    imu.linear_acceleration.z = 9.7946
                    imu_pub.publish(imu)
                    if counter % 5 == 0:
                        scan = CustomMsg()
                        scan.header.stamp = stamp
                        scan.point_num = len(POINTS)
                        scan.points = [CustomPoint(x=float(x), y=float(y), z=float(z),
                            reflectivity=10, tag=0, line=0,
                            offset_time=int(i * 50_000_000 / len(POINTS)))
                            for i, (x, y, z) in enumerate(POINTS)]
                        lidar_pub.publish(scan)
                    counter += 1
                    rclpy.spin_once(node, timeout_sec=.01)
                    time.sleep(.01)
                self.assertTrue(odoms, 'cold start should localize without /initialpose')
                log.flush()
                output = Path(log.name).read_text()
                self.assertIn('origin candidate 2/2', output)
                self.assertIn('origin workers=2 verify_frames=', output)
                self.assertIn('[Verify] passed', output)
                self.assertIn(1, states)
                pose = odoms[-1].pose.pose
                self.assertAlmostEqual(pose.position.x, 2., delta=.15)
                self.assertAlmostEqual(pose.position.y, -1., delta=.15)
                self.assertAlmostEqual(pose.position.z, .6, delta=.15)
                self.assertAlmostEqual(2 * math.atan2(pose.orientation.z, pose.orientation.w), YAW, delta=.05)
            except Exception:
                log.flush()
                log.seek(0)
                print(log.read()[-12000:])
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()

    def test_dropout_while_standing(self):
        """Sensor dropout with an idle command: DEGRADED, pose kept; too long: LOST,
        then relocalized from the last GOOD pose."""
        from geometry_msgs.msg import Twist
        executable = str(Path(get_package_prefix('super_lio')) / 'lib/super_lio/run_loclite_online')
        config = str(Path(get_package_share_directory('super_lio')) / 'config/loclite_livox.yaml')
        with tempfile.TemporaryDirectory(prefix='super-lio-dropout-test-') as directory:
            write_map(directory)
            log = open(Path(directory) / 'node.log', 'w+')
            process = subprocess.Popen([executable, '--config='+config, '--map_path='+directory,
                                       '--ros-args', '-p', 'reloc.origin_prior.x:=2.0',
                                       '-p', 'reloc.origin_prior.y:=-1.0',
                                       '-p', 'reloc.origin_prior.z:=0.6',
                                       '-p', 'reloc.origin_prior.yaw_step_deg:=360.0',
                                       # Force the no-global-matcher recovery path.
                                       '-p', 'reloc.kiss.max_target_points:=10',
                                       '-p', 'reloc.initial_pose_frame:=livox_frame',
                                       '-p', 'runtime.still_dropout_max_sec:=3.0',
                                       # Short hold: a command expires well before the IMU timeout.
                                       '-p', 'still.cmd_hold_sec:=0.3'],
                                       stdout=log, stderr=log)
            rclpy.init()
            node = rclpy.create_node('dropout_smoke')
            initial_pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
            odoms, states = [], []
            node.create_subscription(Odometry, '/hikari_loc/odom', odoms.append, 10)
            node.create_subscription(Int32, '/hikari_loc/loc_state', lambda msg: states.append(msg.data), 10)
            imu_pub = node.create_publisher(Imu, '/livox/imu', 50)
            lidar_pub = node.create_publisher(CustomMsg, '/livox/lidar', 10)
            # A command source that stays at zero: the robot is standing (ZUPT / hold).
            cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)

            wheel_pub = node.create_publisher(Odometry, '/wheel_speed', 10)

            def spin_for(seconds, feed, until=None, turn_for=0., wheel_speed=None):
                start = time.monotonic()
                end = start + seconds
                counter = 0
                while time.monotonic() < end and not (until and until()):
                    self.assertIsNone(process.poll(), 'localization node exited')
                    if time.monotonic() - start < turn_for:
                        twist = Twist()
                        twist.angular.z = .1
                        cmd_pub.publish(twist)
                    elif counter % 10 == 0:
                        cmd_pub.publish(Twist())
                    if wheel_speed is not None:
                        wheel = Odometry()
                        wheel.header.stamp = node.get_clock().now().to_msg()
                        wheel.child_frame_id = 'base_link'
                        wheel.twist.twist.linear.x = wheel_speed
                        wheel_pub.publish(wheel)
                    if feed:
                        stamp = node.get_clock().now().to_msg()
                        imu = Imu()
                        imu.header.stamp = stamp
                        imu.linear_acceleration.z = 9.7946
                        imu_pub.publish(imu)
                        if counter % 5 == 0:
                            scan = CustomMsg()
                            scan.header.stamp = stamp
                            scan.point_num = len(POINTS)
                            scan.points = [CustomPoint(x=float(x), y=float(y), z=float(z),
                                reflectivity=10, tag=0, line=0,
                                offset_time=int(i * 50_000_000 / len(POINTS)))
                                for i, (x, y, z) in enumerate(POINTS)]
                            lidar_pub.publish(scan)
                    counter += 1
                    rclpy.spin_once(node, timeout_sec=.01)
                    time.sleep(.01)

            def node_log():
                log.flush()
                log.seek(0)
                return log.read()

            def check_pose():
                pose = odoms[-1].pose.pose
                self.assertAlmostEqual(pose.position.x, 2., delta=.15)
                self.assertAlmostEqual(pose.position.y, -1., delta=.15)
                self.assertAlmostEqual(2 * math.atan2(pose.orientation.z, pose.orientation.w), YAW, delta=.05)

            try:
                # Quiet IMU and idle command must not override moving wheels during init.
                spin_for(5, False, until=lambda: wheel_pub.get_subscription_count() > 0)
                self.assertGreater(wheel_pub.get_subscription_count(), 0)
                spin_for(3, True, wheel_speed=.2)
                self.assertNotIn(2, states)
                self.assertIn('motion during initialization', node_log())
                spin_for(20, True, until=lambda: 2 in states, wheel_speed=0.)
                self.assertIn(2, states, 'cold start should reach GOOD')
                spin_for(2, True, wheel_speed=0.)
                self.assertIn('[ZUPT] on: wheels idle', node_log())

                # A delayed motion packet from before the stop must not cause LOST.
                mark = len(states)
                spin_for(.4, False)
                old = Odometry()
                old.header.stamp = node.get_clock().now().to_msg()
                old.header.stamp.sec -= 2
                old.child_frame_id = 'base_link'
                old.twist.twist.linear.x = .2
                wheel_pub.publish(old)
                spin_for(1.6, False)
                self.assertIn(3, states[mark:], 'dropout while standing must be DEGRADED')
                self.assertNotIn(4, states[mark:])
                self.assertNotIn(5, states[mark:])
                count = len(odoms)
                spin_for(2, True)
                self.assertEqual(states[-1], 2, 'must return to GOOD when data is back')
                self.assertNotIn(4, states[mark:])
                self.assertGreater(len(odoms), count)
                check_pose()
                text = node_log()
                self.assertIn('DEGRADED: sensor timeout while standing still', text)
                self.assertIn('GOOD again', text)
                self.assertNotIn('[Loc] LOST', text)

                # A motion command during the dropout, expired before the timeout
                # fires: the robot may have moved, so LOST, not DEGRADED.
                mark = len(states)
                spin_for(2, False, turn_for=.1)
                self.assertIn(4, states[mark:] + [5], 'motion during a dropout must be LOST')
                self.assertNotIn(3, states[mark:], 'motion during a dropout must not be DEGRADED')
                self.assertIn('[Loc] LOST: sensor timeout, imu_age', node_log())
                count = len(odoms)
                offset = len(node_log())
                # Unobserved motion invalidates both local references. Even
                # though the startup origin fits perfectly, it is off limits.
                spin_for(3, True)
                self.assertEqual(len(odoms), count)
                self.assertEqual(states[-1], 5)
                self.assertNotIn('origin candidate', node_log()[offset:])
                pose = PoseWithCovarianceStamped()
                pose.header.frame_id = 'map'
                pose.pose.pose.position.x, pose.pose.pose.position.y, pose.pose.pose.position.z = 2., -1., .6
                pose.pose.pose.orientation.z = math.sin(YAW/2)
                pose.pose.pose.orientation.w = math.cos(YAW/2)
                initial_pub.publish(pose)
                spin_for(20, True, until=lambda: len(odoms) > count and states[-1] == 2)
                self.assertGreater(len(odoms), count, 'manual pose must override recovery wait')
                self.assertIn('initialpose candidate 1/1 PASS', node_log()[offset:])
                check_pose()
                spin_for(2, True)   # ZUPT / hold engage again

                # Longer than runtime.still_dropout_max_sec: LOST, then the last
                # GOOD pose is the first cold start candidate.
                mark = len(states)
                spin_for(4.5, False)
                self.assertIn(3, states[mark:])
                self.assertTrue(4 in states[mark:] or 5 in states[mark:], 'long dropout must leave DEGRADED')
                self.assertIn('LOST: sensor timeout after DEGRADED (dropout too long)', node_log())
                count = len(odoms)
                spin_for(20, True, until=lambda: len(odoms) > count)
                self.assertGreater(len(odoms), count, 'must relocalize after LOST')
                self.assertIn('last pose candidate 1/1 PASS', node_log())
                check_pose()
            except Exception:
                print(node_log()[-12000:])
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()

    def test_last_pose_only_recovery(self):
        """No origin prior and no KISS: after /initialpose and LOST, the last GOOD
        pose alone arms the cold start and relocalizes."""
        self._last_pose_only_session()

    def test_failed_manual_init_preserves_last_pose(self):
        """A failed manual verification after last-pose recovery keeps the cache."""
        self._last_pose_only_session(reject_manual=True)

    def _last_pose_only_session(self, reject_manual=False):
        executable = str(Path(get_package_prefix('super_lio')) / 'lib/super_lio/run_loclite_online')
        config = str(Path(get_package_share_directory('super_lio')) / 'config/loclite_livox.yaml')
        with tempfile.TemporaryDirectory(prefix='super-lio-lastpose-test-') as directory:
            write_map(directory)
            log = open(Path(directory) / 'node.log', 'w+')
            process = subprocess.Popen([executable, '--config='+config, '--map_path='+directory,
                                       '--ros-args', '-p', 'reloc.origin_prior.enable:=false',
                                       # Map larger than the KISS limit: KISS disabled.
                                       '-p', 'reloc.kiss.max_target_points:=10',
                                       '-p', 'reloc.initial_pose_frame:=livox_frame',
                                       '-p', 'runtime.still_dropout_max_sec:=0.0'],
                                       stdout=log, stderr=log)
            rclpy.init()
            node = rclpy.create_node('last_pose_smoke')
            odoms, states = [], []
            node.create_subscription(Odometry, '/hikari_loc/odom', odoms.append, 10)
            node.create_subscription(Int32, '/hikari_loc/loc_state', lambda msg: states.append(msg.data), 10)
            imu_pub = node.create_publisher(Imu, '/livox/imu', 50)
            lidar_pub = node.create_publisher(CustomMsg, '/livox/lidar', 10)
            initial_pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)

            def spin_for(seconds, feed, until=None, points=POINTS):
                end = time.monotonic() + seconds
                counter = 0
                while time.monotonic() < end and not (until and until()):
                    self.assertIsNone(process.poll(), 'localization node exited')
                    if feed:
                        stamp = node.get_clock().now().to_msg()
                        imu = Imu()
                        imu.header.stamp = stamp
                        imu.linear_acceleration.z = 9.7946
                        imu_pub.publish(imu)
                        if counter % 5 == 0:
                            scan = CustomMsg()
                            scan.header.stamp = stamp
                            scan.point_num = len(points)
                            scan.points = [CustomPoint(x=float(x), y=float(y), z=float(z),
                                reflectivity=10, tag=0, line=0,
                                offset_time=int(i * 50_000_000 / len(points)))
                                for i, (x, y, z) in enumerate(points)]
                            lidar_pub.publish(scan)
                    counter += 1
                    rclpy.spin_once(node, timeout_sec=.01)
                    time.sleep(.01)

            def node_log():
                log.flush()
                log.seek(0)
                return log.read()

            try:
                spin_for(1.5, True)
                self.assertFalse(odoms, 'no guess source: must wait for /initialpose')
                self.assertNotIn('cold start: keep still', node_log())
                pose = PoseWithCovarianceStamped()
                pose.header.frame_id = 'map'
                pose.pose.pose.position.x, pose.pose.pose.position.y, pose.pose.pose.position.z = 2., -1., .6
                pose.pose.pose.orientation.z = math.sin(YAW/2)
                pose.pose.pose.orientation.w = math.cos(YAW/2)
                initial_pub.publish(pose)
                spin_for(10, True, until=lambda: 2 in states)
                self.assertIn(2, states, '/initialpose should reach GOOD')
                mark = len(states)
                spin_for(2, False)
                self.assertTrue(4 in states[mark:] or 5 in states[mark:], 'dropout must be LOST')
                count = len(odoms)
                spin_for(20, True, until=lambda: len(odoms) > count)
                self.assertGreater(len(odoms), count, 'last pose alone must relocalize')
                self.assertIn('last pose candidate 1/1 PASS', node_log())
                last = odoms[-1].pose.pose
                self.assertAlmostEqual(last.position.x, 2., delta=.15)
                self.assertAlmostEqual(last.position.y, -1., delta=.15)
                if reject_manual:
                    # The last recovery left the initialization source as "last
                    # pose". Accept a new manual registration, then feed scans
                    # far outside the map during its verification window.
                    mark = len(node_log())
                    initial_pub.publish(pose)
                    spin_for(10, True, until=lambda: '[Verify] tracking' in node_log()[mark:])
                    self.assertIn('initialpose candidate 1/1 PASS', node_log()[mark:])
                    self.assertIn('[Verify] tracking', node_log()[mark:])
                    count = len(odoms)
                    bad_points = [(x+30., y+30., z) for x, y, z in POINTS]
                    spin_for(2, True, until=lambda: '[Loc] LOST:' in node_log()[mark:],
                             points=bad_points)
                    self.assertIn('[Loc] LOST:', node_log()[mark:], 'manual verification must fail')
                    self.assertEqual(len(odoms), count, 'unverified manual pose must not be published')
                    self.assertNotIn('last pose rejected while verifying', node_log()[mark:],
                                     'manual verification must preserve the cached GOOD pose')
                    spin_for(20, True, until=lambda: len(odoms) > count)
                    self.assertGreater(len(odoms), count, 'cached pose must still arm automatic recovery')
                    self.assertIn('last pose candidate 1/1 PASS', node_log()[mark:])
                    last = odoms[-1].pose.pose
                    self.assertAlmostEqual(last.position.x, 2., delta=.15)
                    self.assertAlmostEqual(last.position.y, -1., delta=.15)
            except Exception:
                print(node_log()[-12000:])
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()

    def test_dynamic_map_update_and_reset(self):
        """Static obstacle addition commits global.pcd + map.pgm and resets to origin."""
        self._check_map_motion('wheel_odom.use_tf:=false')

    def test_dynamic_map_without_wheels(self):
        self._check_map_motion('wheel_odom.enable:=false')

    def test_dynamic_map_without_tf(self):
        self._check_map_motion('wheel_odom.use_tf:=true')

    def _check_map_motion(self, wheel_param):
        from geometry_msgs.msg import Twist
        executable = str(Path(get_package_prefix('super_lio')) / 'lib/super_lio/run_loclite_online')
        config = str(Path(get_package_share_directory('super_lio')) / 'config/loclite_livox.yaml')
        box_pts = [(2.2, y, z) for y in (-0.30, 0.0, 0.30) for z in (-0.40, -0.15, 0.10)]
        with tempfile.TemporaryDirectory(prefix='super-lio-mapupdate-test-') as directory:
            map_file = write_map(directory)
            original = map_file.read_bytes()
            log = open(Path(directory) / 'node.log', 'w+')
            process = subprocess.Popen([
                executable, '--config=' + config, '--map_path=' + directory,
                '--ros-args',
                '-p', 'reloc.origin_prior.x:=2.0',
                '-p', 'reloc.origin_prior.y:=-1.0',
                '-p', 'reloc.origin_prior.z:=0.6',
                '-p', 'reloc.origin_prior.yaw_step_deg:=360.0',
                '-p', wheel_param,
                '-p', 'map_update.kf_trans_thresh:=0.0',
                '-p', 'map_update.kf_rot_thresh_deg:=0.0',
                '-p', 'map_update.confirm_hits:=2',
                '-p', 'map_update.confirm_min_age_sec:=0.1',
                # The short synthetic fixture verifies the patch/commit/reset path.
                '-p', 'map_update.quarantine_sec:=0.0',
                '-p', 'map_update.require_neighbor_support:=false',
                '-p', 'map_update.min_wall_eig:=0.0',
                '-p', 'map_update.min_base_wall_matched:=0',
                '-p', 'map_update.min_wall_anisotropy:=0.0',

                '-p', 'map_update.min_changed_voxels:=2',
                '-p', 'map_update.min_cluster_voxels:=2',
                '-p', 'map_update.commit_cooldown_sec:=0.2',
                '-p', 'map_update.max_commit_defer_sec:=0.2',
            ], stdout=log, stderr=log)
            rclpy.init()
            node = rclpy.create_node('map_update_smoke')
            states, patches = [], []
            node.create_subscription(Int32, '/hikari_loc/loc_state', lambda msg: states.append(msg.data), 10)
            node.create_subscription(
                PointCloud2, '/hikari_loc/map_patch', patches.append,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            imu_pub = node.create_publisher(Imu, '/livox/imu', 50)
            lidar_pub = node.create_publisher(CustomMsg, '/livox/lidar', 10)
            cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)

            wheel_pub = node.create_publisher(Odometry, '/wheel_speed', 10)

            def node_log():
                log.flush()
                log.seek(0)
                return log.read()

            def spin_for(seconds, moving=False, extra_pts=(), until=None, blocked=False):
                start = time.monotonic()
                end = time.monotonic() + seconds
                counter = 0
                pts = POINTS + list(extra_pts)
                while time.monotonic() < end and not (until and until()):
                    self.assertIsNone(process.poll(), 'localization node exited')
                    if counter % 5 == 0:
                        twist = Twist()
                        if moving or blocked:
                            twist.linear.x = 0.08
                        cmd_pub.publish(twist)
                    stamp = node.get_clock().now().to_msg()
                    wheel = Odometry()
                    wheel.header.stamp = stamp
                    wheel.child_frame_id = 'base_link'
                    wheel.twist.twist.linear.x = 0.08 if moving else 0.0
                    wheel_pub.publish(wheel)
                    imu = Imu()
                    imu.header.stamp = stamp
                    imu.linear_acceleration.z = 9.7946
                    imu_pub.publish(imu)
                    if counter % 5 == 0:
                        # Translate the sensor along its X axis, keeping the map fixed.
                        travel = (time.monotonic() - start) * wheel.twist.twist.linear.x
                        scan = CustomMsg()
                        scan.header.stamp = stamp
                        scan.point_num = len(pts)
                        scan.points = [
                            CustomPoint(
                                x=float(x - travel), y=float(y), z=float(z),
                                reflectivity=10, tag=0, line=0,
                                offset_time=int(i * 50_000_000 / len(pts)))
                            for i, (x, y, z) in enumerate(pts)
                        ]
                        lidar_pub.publish(scan)
                    counter += 1
                    rclpy.spin_once(node, timeout_sec=.01)
                    time.sleep(.01)

            try:
                spin_for(20, moving=False, until=lambda: 2 in states)
                self.assertIn(2, states, 'cold start should reach GOOD')

                origin_backup = Path(directory) / 'patch' / 'global.origin.pcd'
                pgm_origin_backup = Path(directory) / 'patch' / 'map.origin.pgm'
                pgm_file = Path(directory) / 'map.pgm'
                yaml_file = Path(directory) / 'map.yaml'

                spin_for(2, blocked=True, extra_pts=box_pts)
                self.assertEqual(map_file.read_bytes(), original)
                self.assertFalse(any(msg.width for msg in patches))
                spin_for(
                    10, moving=True, extra_pts=box_pts,
                    until=lambda: 'swapped persisted map' in node_log())
                self.assertTrue(patches and patches[-1].width > 0, 'map_patch should publish added voxels')
                self.assertTrue(origin_backup.exists(), 'factory map backup must be created')
                self.assertFalse(pgm_origin_backup.exists(), 'absent factory PGM must not be backed up')
                self.assertEqual(origin_backup.read_bytes(), original)
                self.assertNotEqual(map_file.read_bytes(), original, 'global.pcd must be updated on commit')
                self.assertTrue(pgm_file.exists() and yaml_file.exists(), 'map.pgm and map.yaml must be generated')

                reset_client = node.create_client(Trigger, '/super_lio/reset_map_to_origin')
                self.assertTrue(reset_client.wait_for_service(timeout_sec=2))
                fut = reset_client.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=5)
                self.assertTrue(fut.result().success, fut.result().message)
                self.assertEqual(map_file.read_bytes(), original, 'reset_map_to_origin must restore factory PCD')
                self.assertFalse(pgm_file.exists() or yaml_file.exists(),
                                 'reset_map_to_origin must remove generated occupancy files')
            except Exception:
                print(node_log()[-12000:])
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()


if __name__ == '__main__':
    unittest.main()
