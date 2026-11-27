#!/usr/bin/env python3
import math
import time
import threading
import numpy as np
import torch

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Float32

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import ActuatorMotors
from px4_msgs.msg import SensorGps
from px4_msgs.msg import VehicleAttitude
from px4_msgs.msg import SensorCombined



class PID:
    def __init__(self):
        self.prev_error = 0.0
        self.prev_time = None
        self.integral = 0.0

    def compute(self, target, actual, kp, ki, kd, current_time):
        error = target - actual
        dt = 0.1

        derivative = 0.0
        if self.prev_time is not None:
            dt = current_time - self.prev_time
            if dt > 0:
                derivative = (error - self.prev_error) / dt

        self.integral += error * dt
        self.prev_error = error
        self.prev_time = current_time

        return kp * error + ki * self.integral + kd * derivative

    def reset(self):
        self.prev_error = 0.0
        self.prev_time = None
        self.integral = 0.0


class InfoGetter(object):
    def __init__(self):
        self._event = threading.Event()
        self._msg = None

    def __call__(self, msg):
        self._msg = msg
        self._event.set()

    def get_msg(self, timeout=None):
        self._event.wait(timeout)
        return self._msg

    def has_msg(self):
        return self._msg is not None


def yaw_from_px4_quaternion(q):
    """
    PX4 VehicleAttitude.q 通常为 [w, x, y, z]
    """
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(siny_cosp, cosy_cosp)


def angle_diff(target, current):
    diff = target - current
    return math.atan2(math.sin(diff), math.cos(diff))


class GameState:
    """
    PX4 实船版 GameState。

    尽量保持原 ROS1/Gazebo 版本接口不变：
    - reset()
    - game_step(time_step=0.1, action=[])
    - observation_space
    - action_space

    Gazebo 替换关系：
    - Gazebo Odometry -> PX4 GPS + Attitude + IMU
    - Gazebo left/right thrust topics -> /fmu/in/actuator_motors
    - Gazebo reset model -> 实船只清空内部状态，不重置物理位置
    """

    def __init__(
        self,
        dry_run=True,
        auto_arm=False,
        max_thrust=0.05,
        desired_surge_default=0.3,
        desired_yaw_default=0.0,
        rate_hz=20.0,
        require_gps_for_live=True,
        transformer_path=None,
    ):
        from pathlib import Path
        if transformer_path is None or not Path(transformer_path).is_file():
            raise FileNotFoundError("Supply --transformer_path with the original trained predictor checkpoint.")
        try:
            from transformer import USVTransformer
        except ImportError as exc:
            raise ImportError("Cannot import transformer.py. Add the px4 directory to PYTHONPATH.") from exc
        if not math.isfinite(max_thrust) or not 0 < max_thrust <= 1:
            raise ValueError("max_thrust must be finite and in (0, 1].")
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("rate_hz must be positive and finite.")
        if not rclpy.ok():
            rclpy.init(args=None)

        self.node = Node("usv_pid_test_env_px4")

        self.dry_run = bool(dry_run)
        self.auto_arm = bool(auto_arm)
        self.max_thrust = float(max_thrust)
        self.desired_surge_default = float(desired_surge_default)
        self.desired_yaw_default = float(desired_yaw_default)
        self.rate_hz = float(rate_hz)
        self.require_gps_for_live = bool(require_gps_for_live)

        self.px4_sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # ===== 数据缓存 =====
        self.get_desired_surge = InfoGetter()
        self.get_desired_yaw = InfoGetter()

        self.latest_gps = None
        self.latest_attitude = None
        self.latest_sensor = None

        self.current_left_thrust = 0.0
        self.current_right_thrust = 0.0

        # ===== ROS2 Subscribers =====
        self.sub_desired_surge = self.node.create_subscription(
            Float32,
            "/desired_surge",
            self.get_desired_surge,
            10
        )

        self.sub_desired_yaw = self.node.create_subscription(
            Float32,
            "/desired_yaw",
            self.get_desired_yaw,
            10
        )

        self.sub_gps = self.node.create_subscription(
            SensorGps,
            "/fmu/out/vehicle_gps_position",
            self.gps_callback,
            self.px4_sensor_qos
        )

        self.sub_attitude = self.node.create_subscription(
            VehicleAttitude,
            "/fmu/out/vehicle_attitude",
            self.attitude_callback,
            self.px4_sensor_qos
        )

        self.sub_sensor = self.node.create_subscription(
            SensorCombined,
            "/fmu/out/sensor_combined",
            self.sensor_callback,
            self.px4_sensor_qos
        )

        # ===== ROS2 Publishers =====
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.pub_offboard = self.node.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            px4_qos
        )

        self.pub_vehicle_command = self.node.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            px4_qos
        )

        self.pub_actuator_motors = self.node.create_publisher(
            ActuatorMotors,
            "/fmu/in/actuator_motors",
            px4_qos
        )

        # ===== PID Controllers =====
        self.pid_vx = PID()
        self.pid_wz = PID()

        # ===== PID 基础参数，保持原逻辑 =====
        self.kp_vx, self.ki_vx, self.kd_vx = 2.118, 1.158, 0.015
        self.kp_wz, self.ki_wz, self.kd_wz = 3.200, 1.256, 1.819

        # ===== Transformer =====
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.transformer = USVTransformer(
            state_dim=6,
            control_dim=2
        ).to(self.device)

        # Predictor path is supplied explicitly; no author-machine path is assumed.

        self.transformer.load_state_dict(
            torch.load(
                transformer_path,
                map_location=self.device, weights_only=True
            )
        )

        self.transformer.eval()

        # ===== State Buffer =====
        self.history_len = 20
        self.state_buffer = []
        self.control_buffer = []

        # ===== 状态空间与动作空间，保持原接口 =====
        self.state_num = 130
        self.action_num = 6
        self.action_space = np.empty(self.action_num)
        self.observation_space = np.empty(self.state_num)

        self.last_action = np.zeros(6)

        self.omega_u = 0.5
        self.omega_r = 0.5

        self.current_step = 0
        self.thrust_violate_count = 0
        self.goal_reach_count = 0

        self.start_time = time.time()
        self.offboard_sent = False
        self.armed_sent = False
        self.offboard_counter = 0

        self.node.get_logger().info("PX4 real-boat GameState started.")
        self.node.get_logger().warn(f"dry_run={self.dry_run}, auto_arm={self.auto_arm}, max_thrust={self.max_thrust}")
        self.node.get_logger().warn("Gazebo input/output has been replaced by PX4 GPS + Attitude + IMU + ActuatorMotors.")

    def now_us(self):
        return int(self.node.get_clock().now().nanoseconds / 1000)

    def spin_some(self, duration_sec=0.0):
        rclpy.spin_once(self.node, timeout_sec=duration_sec)

    def gps_callback(self, msg):
        self.latest_gps = msg

    def attitude_callback(self, msg):
        self.latest_attitude = msg

    def sensor_callback(self, msg):
        self.latest_sensor = msg

    def get_desired_command(self):
        surge_msg = self.get_desired_surge.get_msg(timeout=0.0)
        yaw_msg = self.get_desired_yaw.get_msg(timeout=0.0)

        desired_surge = self.desired_surge_default if surge_msg is None else float(surge_msg.data)
        desired_yaw = self.desired_yaw_default if yaw_msg is None else float(yaw_msg.data)

        return desired_surge, desired_yaw

    def gps_velocity_valid(self):
        if self.latest_gps is None:
            return False

        return bool(self.latest_gps.vel_ned_valid)

    def get_usv_velocity(self):
        """
        替代原 Gazebo Odometry:
        原来: u = odom.twist.twist.linear.x
             v = odom.twist.twist.linear.y
             yaw = euler_from_quaternion(odom.pose.pose.orientation)

        现在:
             u   = GPS vel_m_s，GPS 无效则为 0
             v   = 0
             yaw = vehicle_attitude.q 转换
        """
        self.spin_some(0.0)

        if self.latest_gps is not None and self.latest_gps.vel_ned_valid:
            u = float(self.latest_gps.vel_m_s)
        else:
            u = 0.0

        v = 0.0

        if self.latest_attitude is not None:
            yaw = yaw_from_px4_quaternion(self.latest_attitude.q)
        else:
            yaw = 0.0

        return np.array([u, v, yaw], dtype=np.float32)

    def get_yaw_rate(self):
        self.spin_some(0.0)

        if self.latest_sensor is not None:
            return float(self.latest_sensor.gyro_rad[2])

        return 0.0

    def publish_offboard_control_mode(self):
        if self.dry_run:
            return

        msg = OffboardControlMode()
        msg.timestamp = self.now_us()

        msg.position = False
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.thrust_and_torque = False
        msg.direct_actuator = True

        self.pub_offboard.publish(msg)

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0):
        if self.dry_run:
            return

        msg = VehicleCommand()
        msg.timestamp = self.now_us()

        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param3 = 0.0
        msg.param4 = 0.0
        msg.param5 = 0.0
        msg.param6 = 0.0
        msg.param7 = 0.0

        msg.command = command

        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True

        self.pub_vehicle_command.publish(msg)

    def engage_offboard_mode(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            1.0,
            6.0
        )
        self.node.get_logger().warn("Offboard mode command sent.")

    def arm(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            1.0,
            0.0
        )
        self.node.get_logger().warn("Arm command sent.")

    def disarm(self):
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            0.0,
            0.0
        )
        self.node.get_logger().warn("Disarm command sent.")

    def publish_actuator_motors(self, left, right):
        self.current_left_thrust = float(left)
        self.current_right_thrust = float(right)

        if self.dry_run:
            return

        msg = ActuatorMotors()
        msg.timestamp = self.now_us()
        msg.timestamp_sample = self.now_us()

        # 你已经确认 left=control[0], right=control[1]
        msg.control = [
            float(left),
            float(right),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        ]

        msg.reversible_flags = 3

        self.pub_actuator_motors.publish(msg)

    def build_transformer_input_state(self):
        seq = np.asarray(self.state_buffer, dtype=np.float32).reshape(-1, 6)

        if len(seq) < self.history_len:
            pad = np.zeros((self.history_len - len(seq), 6))
            seq = np.vstack((pad, seq))

        return torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)

    def build_transformer_input_control(self):
        seq = np.asarray(self.control_buffer, dtype=np.float32).reshape(-1, 2)

        if len(seq) < self.history_len:
            pad = np.zeros((self.history_len - len(seq), 2))
            seq = np.vstack((pad, seq))

        return torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)

    def reset(self):
        """
        实船不能像 Gazebo 一样 reset 位置。
        这里仅清空算法内部状态。
        """
        self.current_step = -1

        self.kp_vx, self.ki_vx, self.kd_vx = 2.118, 1.158, 0.015
        self.kp_wz, self.ki_wz, self.kd_wz = 3.200, 1.256, 1.819

        self.pid_vx.reset()
        self.pid_wz.reset()

        self.state_buffer = []
        self.control_buffer = []
        self.last_action = np.zeros(6)

        self.thrust_violate_count = 0
        self.goal_reach_count = 0

        self.start_time = time.time()
        self.offboard_sent = False
        self.armed_sent = False
        self.offboard_counter = 0

        initial_state = np.zeros(self.state_num)

        return initial_state

    def game_step(self, time_step=0.1, action=None):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("action must contain six finite PID increments.")
        if not math.isfinite(time_step) or time_step <= 0:
            raise ValueError("time_step must be positive and finite.")
        self.current_step += 1
        start_time = time.time()
        record_time_step = 0.0

        # 处理 ROS2 回调
        self.spin_some(0.0)

        # 上一个时间步状态
        last_surge, last_sway, last_yaw = self.get_usv_velocity()
        last_yaw_rate = self.get_yaw_rate()

        desired_surge, desired_yaw = self.get_desired_command()

        last_left_thrust = self.current_left_thrust
        last_right_thrust = self.current_right_thrust

        last_force = (last_left_thrust + last_right_thrust) / 2.0
        last_torque = last_right_thrust - last_left_thrust

        # TD3 action 更新 PID 参数，保持原逻辑
        action = np.array(action, dtype=np.float32)

        self.kp_vx += action[0]
        self.ki_vx += action[1]
        self.kd_vx += action[2]

        self.kp_wz += action[3]
        self.ki_wz += action[4]
        self.kd_wz += action[5]

        current_time = time.time()

        # PID 输出，保持原思想
        u_vx_pid = self.pid_vx.compute(
            desired_surge,
            last_surge,
            self.kp_vx,
            self.ki_vx,
            self.kd_vx,
            current_time
        )

        yaw_error = angle_diff(desired_yaw, last_yaw)

        u_wz_pid = self.pid_wz.compute(
            0.0,
            -yaw_error,
            self.kp_wz,
            self.ki_wz,
            self.kd_wz,
            current_time
        )

        # 限幅。实船初期用 max_thrust 保护。
        u_wz_pid = np.clip(u_wz_pid, -self.max_thrust, self.max_thrust)
        u_vx_pid = np.clip(u_vx_pid, 0.0, self.max_thrust)

        # 临时实船测试：先关闭 yaw 差速修正，让左右推进器同推，确认船能前进
        left = np.clip(u_vx_pid, 0.0, self.max_thrust)
        right = np.clip(u_vx_pid, 0.0, self.max_thrust)

        # 如果 live 模式并且要求 GPS 有效，但 GPS 无效，则不发推力
        if (not self.dry_run) and self.require_gps_for_live and (not self.gps_velocity_valid()):
            left = 0.0
            right = 0.0
            self.node.get_logger().warn(
                "GPS velocity invalid, live thrust forced to 0.",
                throttle_duration_sec=2.0
            )

        while record_time_step < time_step:
            self.spin_some(0.0)

            self.publish_offboard_control_mode()

            if (not self.dry_run) and self.offboard_counter == int(self.rate_hz * 2.0):
                self.engage_offboard_mode()
                self.offboard_sent = True

                if self.auto_arm:
                    self.arm()
                    self.armed_sent = True

            self.publish_actuator_motors(left, right)

            time.sleep(1.0 / self.rate_hz)
            self.offboard_counter += 1
            record_time_step = time.time() - start_time

        # 当前状态
        current_surge, current_sway, current_yaw = self.get_usv_velocity()
        current_yaw_rate = self.get_yaw_rate()

        delta_surge = desired_surge - current_surge
        delta_yaw = angle_diff(desired_yaw, current_yaw)

        # 加速度/变化量，尽量保持原状态结构
        surge_dot = current_surge - last_surge
        sway_dot = current_sway - last_sway
        yaw_dot = current_yaw_rate

        current_left_thrust = self.current_left_thrust
        current_right_thrust = self.current_right_thrust
        current_force = (current_left_thrust + current_right_thrust) / 2.0
        current_torque = current_right_thrust - current_left_thrust

        # 更新历史状态
        self.state_buffer.append(
            [current_surge, current_sway, current_yaw, surge_dot, sway_dot, yaw_dot]
        )
        if len(self.state_buffer) > self.history_len:
            self.state_buffer.pop(0)

        self.control_buffer.append(
            [current_force, current_torque]
        )
        if len(self.control_buffer) > self.history_len:
            self.control_buffer.pop(0)

        # Transformer Prediction，保持原逻辑
        with torch.no_grad():
            hist_state = self.build_transformer_input_state()
            hist_control = self.build_transformer_input_control()
            future_pred = self.transformer.predict(hist_state, hist_control)

        future_flat = future_pred.cpu().numpy().reshape(-1)
        if future_flat.shape != (120,) or not np.isfinite(future_flat).all():
            raise ValueError("Predictor must return 20 x 6 finite values; checkpoint/interface mismatch.")

        self.last_action = action.copy()

        state = np.concatenate([
            np.array([delta_surge, delta_yaw]),
            future_flat,
            self.last_action,
            np.array([last_force, last_torque])
        ])

        # 奖励函数，保持原结构
        r_track = -(self.omega_u * delta_surge ** 2 +
                    self.omega_r * delta_yaw ** 2)

        r_goal = 0.0
        done = False

        surge_tol = 0.05
        yaw_tol = 0.03
        goal_hold_steps = 20

        if abs(delta_surge) < surge_tol and abs(delta_yaw) < yaw_tol:
            self.goal_reach_count += 1
        else:
            self.goal_reach_count = 0

        if self.goal_reach_count >= goal_hold_steps:
            r_goal = 10.0
            done = True

        r_constraint = 0.0
        thrust_limit = self.max_thrust

        if current_left_thrust > thrust_limit or current_right_thrust > thrust_limit:
            r_constraint -= 1.0

        max_violate_steps = 50

        if current_left_thrust > thrust_limit or current_right_thrust > thrust_limit:
            self.thrust_violate_count += 1
        else:
            self.thrust_violate_count = 0

        if self.thrust_violate_count >= max_violate_steps:
            r_constraint -= 20.0
            done = True

        reward = r_track + r_goal + r_constraint

        self.node.get_logger().info(
            f"step={self.current_step}, dry_run={self.dry_run}, "
            f"target_u={desired_surge:.3f}, current_u={current_surge:.3f}, "
            f"target_yaw={desired_yaw:.3f}, current_yaw={current_yaw:.3f}, "
            f"left={left:.3f}, right={right:.3f}, gps_valid={self.gps_velocity_valid()}",
            throttle_duration_sec=0.5
        )

        return reward, state, done

    def close(self):
        self.publish_actuator_motors(0.0, 0.0)
        if not self.dry_run:
            self.disarm()
        self.node.destroy_node()
