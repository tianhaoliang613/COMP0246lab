import rclpy
from rclpy.node import Node
import numpy as np
from typing import Optional, Tuple
from numpy.typing import NDArray
import os
import time

from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped, Quaternion
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from rclpy.duration import Duration
import matplotlib.pyplot as plt


from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

import PyKDL
from youbot_kinematics.urdf import treeFromUrdfModel
from youbot_kinematics.urdf_parser import URDF

from ament_index_python.packages import get_package_share_directory

import yaml


class TrajDemo(Node):
    def __init__(self):
        super().__init__("traj_demo")

        self.joint_state_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 5
        )
        self.joint_state_sub  # prevent unused variable warning
        self.traj_publisher = self.create_publisher(
            JointTrajectory, "/franka_arm_controller/joint_trajectory", 5
        )
        self.traj_publisher

        # load from urdf file
        self.declare_parameter("urdf_package", "franka_description")
        self.urdf_package = (
            self.get_parameter("urdf_package").get_parameter_value().string_value
        )
        self.urdf_package_path = get_package_share_directory(self.urdf_package)
        self.declare_parameter("urdf_path_in_package", "urdfs/fr3.urdf")
        self.urdf_path_in_package = (
            self.get_parameter("urdf_path_in_package")
            .get_parameter_value()
            .string_value
        )
        self.urdf_name_path = os.path.join(
            self.urdf_package_path, self.urdf_path_in_package
        )

        self.get_logger().info(
            f"loading robot into KDL from urdf: {self.urdf_name_path}"
        )

        robot = URDF.from_xml_file(self.urdf_name_path)

        (ok, self.kine_tree) = treeFromUrdfModel(robot)

        if not ok:
            raise RuntimeError("couldn't load URDF into KDL tree succesfully")

        self.declare_parameter("base_link", "base")
        self.declare_parameter("ee_link", "fr3_link8")
        self.base_link = (
            self.get_parameter("base_link").get_parameter_value().string_value
        )
        self.ee_link = self.get_parameter("ee_link").get_parameter_value().string_value

        self.kine_chain = self.kine_tree.getChain(self.base_link, self.ee_link)
        self.NJoints = self.kine_chain.getNrOfJoints()
        self.current_joint_position = PyKDL.JntArray(self.NJoints)
        self.current_joint_velocity = PyKDL.JntArray(self.NJoints)
        # KDL solvers
        self.ik_solver = PyKDL.ChainIkSolverPos_LMA(self.kine_chain)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # loading trajectory structure

        self.declare_parameter("traj_cfg_pkg", "trajectory_demo")
        self.traj_cfg_pkg = (
            self.get_parameter("traj_cfg_pkg").get_parameter_value().string_value
        )
        self.traj_cfg_pkg_path = get_package_share_directory(self.traj_cfg_pkg)
        self.declare_parameter("traj_cfg_path_within_pkg", "cfg/traj_waypoints.yaml")
        self.traj_cfg_path_within_pkg = (
            self.get_parameter("traj_cfg_path_within_pkg")
            .get_parameter_value()
            .string_value
        )

        self.traj_cfg_path = os.path.join(
            self.traj_cfg_pkg_path, self.traj_cfg_path_within_pkg
        )

        with open(self.traj_cfg_path) as stream:
            self.traj_cfg = yaml.safe_load(stream)

        assert type(self.traj_cfg["joint_names"]) == list, type(
            self.traj_cfg["joint_names"]
        )
        assert len(self.traj_cfg["joint_names"]) == self.NJoints

        self.created_traj = False

        self.get_logger().info(f"got traj cfg:\n{self.traj_cfg}")

        # TODO: modify to create a datastructure to store joint positions and cartesian positions along the trajectory
        self.joint_positions_history = []
        self.cartesian_positions_history = []
        self.joint_velocities_history = []
        self.orientation_history_rpy = []
        self.start_time = None


    def joint_state_callback(self, msg: JointState):
        """Callback for the joint states of the robot arm. It will get joint positions and velocities, and eventually the cartesian position of the end-effector and save this. It allows initializes the trajectory once the first joint state message comes through.

        Args:
            msg (JointState): ROS Joint State Message.
        """
        for i in range(len(msg.name)):
            n = msg.name[i]
            pos = msg.position[i]
            vel = msg.velocity[i]

            self.current_joint_position[i] = pos
            self.current_joint_velocity[i] = vel

        joint_pos, joint_vel = self.kdl_to_np(
            self.current_joint_position
        ), self.kdl_to_np(self.current_joint_velocity)
        # TODO: modify to save position and velocities into some array to plot later
        self.joint_positions_history.append(joint_pos)
        self.joint_velocities_history.append(joint_vel)

        # TODO: modify to save the position of end effector using get_ee_pos_ros
        ee_data = self.get_ee_pos_ros()  #include orientation and position
 
        if ee_data is not None:
            ee_pos, ee_rot_quat = ee_data
            self.cartesian_positions_history.append(ee_pos)
            self.orientation_history_rpy.append(self.quaternion_to_rpy(ee_rot_quat))

        # we do this after we have our first callback to have current joint positions
        if not self.created_traj:
            joint_traj = self.create_traj()
            self.traj_publisher.publish(joint_traj)
            self.created_traj = True
            self.start_time = time.time()

    def kdl_to_np(self, data: PyKDL.JntArray) -> NDArray:
        """Helper Function to go from KDL arrays to numpy arrays

        Args:
            data (PyKDL.JntArray): desired KDL array to convert

        Returns:
            NDArray: converted NP Array
        """
        is_1d = data.columns() == 1
        np_shape = (data.rows(), data.columns()) if not is_1d else (data.rows(),)
        mat = np.zeros(np_shape)
        for i in range(data.rows()):
            if not is_1d:
                for j in range(data.columns()):
                    mat[i, j] = data[i, j]
            else:
                mat[i] = data[i]
        return mat

    def quaternion_to_rpy(self, quat: Quaternion) -> Tuple[float, float, float]:
        """Helper Function to convert Quaternion to RPY

        Args:
            quat (Quaternion): desired Quaternion to convert

        Returns:
            Tuple[float, float, float]: converted RPY
        """
        kdl_quat = PyKDL.Rotation.Quaternion(quat.x, quat.y, quat.z, quat.w)
        return kdl_quat.GetRPY()

    def get_ee_pos_ros(self) -> Tuple[float]:
        """FK function that uses TF2 ROS to do forward kinematics and return world coordinates of the end effector.

        Returns:
            Tuple[float]: position, 3 dimensional.
        """
        # TODO: Modify this to get current position of the robot's end effector using the TF2 Library
        BASE = self.base_link
        EE = self.ee_link
        try:
            t = self.tf_buffer.lookup_transform(BASE, EE, rclpy.time.Time())
            pos = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
            rot_quat = t.transform.rotation
            return pos,rot_quat
        except TransformException as e:
            self.get_logger().info(f"TransformException: {e}")
            return None


    def get_joint_pos(
        self,
        current_angles: Tuple[float],
        target_position: Tuple[float],
        target_orientation: Optional[Tuple[float]] = None,
    ) -> Tuple[float]:
        """Helper function to solve inverse kinematics using the KDL library

        Args:
            current_angles (Tuple[float]): current joint angles of the robot arm
            target_position (Tuple[float]): target cartesian position, 3 dimensional, of the end effector in world coordinates
            target_orientation (Optional[Tuple[float]], optional): target orientation in RPY format, optional. Defaults to None.

        Raises:
            RuntimeError: raises error if IK fails to solve. Check the workspace of the robot if this happens.

        Returns:
            Tuple[float]: joint angles that were found to satisfy targets
        """

        assert len(target_position) == 3
        assert target_orientation is None or len(target_orientation) == 3
        assert len(current_angles) == self.NJoints

        pos = PyKDL.Vector(target_position[0], target_position[1], target_position[2])
        if target_orientation is not None:
            # Constructs a rotation by first applying a rotation of r around the x-axis, then a rotation of p around the original y-axis, and finally a rotation of y around the original z-axis
            rot = PyKDL.Rotation.RPY(
                target_orientation[0], target_orientation[1], target_orientation[2]
            )

        seed_array = PyKDL.JntArray(self.NJoints)
        for i in range(self.NJoints):
            seed_array[i] = current_angles[i]

        if target_orientation is not None:
            goal_pose = PyKDL.Frame(rot, pos)
        else:
            goal_pose = PyKDL.Frame(pos)
        result_angles = PyKDL.JntArray(self.NJoints)

        if self.ik_solver.CartToJnt(seed_array, goal_pose, result_angles) >= 0:
            result = list(result_angles)
            return result
        else:
            raise RuntimeError(
                f"Did not solve for goal_pose: {goal_pose} with initial seed {seed_array}"
            )

    def create_traj(self) -> JointTrajectory:
        """Helper function to generate the trajectory to send to the arm.  Loops over cartesian waypoints from the config file, processing them into joint positions using the IK Solver

        Returns:
            JointTrajectory: Ros JointTrajectory to publish
        """
        cartesian_waypoints = self.traj_cfg["waypoints"]["cartesion"]

        cur_joint_pos = self.kdl_to_np(self.current_joint_position)

        goal_positions = []
        goal_times = []
        
        time_since_start = 0.0

        for waypoint in cartesian_waypoints:
            pos = waypoint["position"]
            orientation = waypoint.get("orientation", None)
            seg = float(waypoint["time"])
            assert len(pos) == 3
            time_since_start += seg
            goal_times.append(time_since_start)
            cur_joint_pos = self.get_joint_pos(cur_joint_pos, pos,target_orientation=orientation)
            goal_positions.append(cur_joint_pos)

        # TODO: instantiate a JointTrajectory message, populate it, and publish it via the publisher class member
        # note, populate the header with the relevant frame id and timestamp, in addition to the trajectory

        joint_traj = JointTrajectory()
        joint_traj.header.stamp = self.get_clock().now().to_msg()
        joint_traj.header.frame_id = self.base_link
        joint_traj.joint_names = self.traj_cfg["joint_names"]

        for i, pos in enumerate(goal_positions):
            point = JointTrajectoryPoint()
            point.positions = pos  
            point.time_from_start = Duration(seconds=goal_times[i]).to_msg() 
            joint_traj.points.append(point)

        return joint_traj

    def plot_joint_traj(self):
        """Helper function to plot the desired results from following the trajectory. Will be called once the process is interupted via a Keyboard Interupt."""
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

        if len(self.cartesian_positions_history) > 0:
            # 裁剪到“首次进入第一个路点阈值”之后
            traj = np.array(self.cartesian_positions_history, dtype=float)
            first_target = np.array(self.traj_cfg["waypoints"]["cartesion"][0]["position"], dtype=float)
            start_tol = 0.02  # 2 cm
            d = np.linalg.norm(traj - first_target, axis=1)
            idx0 = next((i for i, di in enumerate(d) if di <= start_tol), 0)
            traj = traj[idx0:]

            if traj.shape[0] > 0:
                xs, ys, zs = traj[:, 0], traj[:, 1], traj[:, 2]
                ax.plot(xs, ys, zs, label='End Effector Trajectory')

                # 用裁剪后的轨迹作为真实起点/终点
                start_x, start_y, start_z = traj[0]
                ax.scatter([start_x], [start_y], [start_z],
                        color='green', s=80, marker='o', label='Start', zorder=5)
                ax.text(start_x, start_y, start_z, ' Start', color='green')

                end_x, end_y, end_z = traj[-1]
                ax.scatter([end_x], [end_y], [end_z],
                        color='red', s=100, marker='X', label='End', zorder=6)
                ax.text(end_x, end_y, end_z, ' End', color='red')


        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('End Effector Cartesian Trajectory')
        ax.legend()
        ax.grid(True)

        plt.show()

    def plot_orientation_traj(self):
        """绘制末端执行器姿态 (RPY) 随时间变化的轨迹。"""
        self.get_logger().info("--- Plotting orientation trajectory ---")
        if not self.orientation_history_rpy:
            self.get_logger().warning("No orientation data recorded, cannot plot orientation.")
            return
        
        # 创建一个包含3个上下排列的子图的图形
        fig, axes = plt.subplots(3, 1, sharex=True)
        fig.suptitle('End Effector Orientation (RPY) Trajectory')
        
        # 使用 zip(*...) 的技巧来把 [(r1,p1,y1), (r2,p2,y2), ...] 转换成 ([r1,r2,...], [p1,p2,...], [y1,y2,...])
        rolls, pitches, yaws = zip(*self.orientation_history_rpy)
        
        time_steps = range(len(rolls))

        # 绘制 Roll
        axes[0].plot(time_steps, rolls, label='Roll')
        axes[0].set_ylabel('Roll (rad)')
        axes[0].grid(True)
        axes[0].legend()

        # 绘制 Pitch
        axes[1].plot(time_steps, pitches, label='Pitch')
        axes[1].set_ylabel('Pitch (rad)')
        axes[1].grid(True)
        axes[1].legend()

        # 绘制 Yaw
        axes[2].plot(time_steps, yaws, label='Yaw')
        axes[2].set_ylabel('Yaw (rad)')
        axes[2].set_xlabel('Time step')
        axes[2].grid(True)
        axes[2].legend()

        plt.show()


def main(args=None):
    rclpy.init(args=args)
    traj_demo = TrajDemo()

    try:
        rclpy.spin(traj_demo)
    except KeyboardInterrupt:
        if traj_demo.start_time is not None:
            end_time = time.time()
            duration = end_time - traj_demo.start_time
            traj_demo.get_logger().info(
                f"--- Trajectory execution took: {duration:.2f} seconds. ---"
            )
        pass

    traj_demo.plot_joint_traj()
    traj_demo.plot_orientation_traj()
    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    traj_demo.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":

    main()
