import rclpy
from rclpy.node import Node
from scipy.linalg import expm
from scipy.linalg import logm
from itertools import permutations
import time
import threading
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

import numpy as np
from youbot_kinematics.youbotKineStudent import YoubotKinematicStudent
from youbot_kinematics.target_data import TARGET_JOINT_POSITIONS


class YoubotTrajectoryPlanning(Node):
    def __init__(self):
        # Initialize node
        super().__init__("youbot_trajectory_planner")

        # Save question number for check in main run method
        self.kdl_youbot = YoubotKinematicStudent()

        # Create trajectory publisher and a checkpoint publisher to visualize checkpoints
        self.traj_pub = self.create_publisher(
            JointTrajectory, "/youbot_arm_controller/joint_trajectory", 5
        )
        self.checkpoint_pub = self.create_publisher(Marker, "checkpoint_positions", 100)

    def run(self):
        """This function is the main run function of the class. When called, it runs question 6 by calling the q6()
        function to get the trajectory. Then, the message is filled out and published to the /command topic.
        """
        print("run q6a")
        self.get_logger().info("Waiting 5 seconds for everything to load up.")
        time.sleep(2.0)
        traj = self.q6()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = [
            "arm_joint_1",
            "arm_joint_2",
            "arm_joint_3",
            "arm_joint_4",
            "arm_joint_5",
        ]
        self.traj_pub.publish(traj)

    def q6(self):
        """This is the main q6 function. Here, other methods are called to create the shortest path required for this
        question. Below, a general step-by-step is given as to how to solve the problem.
        Returns:
            traj (JointTrajectory): A list of JointTrajectory points giving the robot joint positions to achieve in a
            given time period.
        """
        # TODO: implement this
        # Steps to solving Q6.
        # 1. Load in targets from the bagfile (checkpoint data and target joint positions).
        # 2. Compute the shortest path achievable visiting each checkpoint Cartesian position.
        # 3. Determine intermediate checkpoints to achieve a linear path between each checkpoint and have a full list of
        #    checkpoints the robot must achieve. You can publish them to see if they look correct. Look at slides 39 in lecture 7
        # 4. Convert all the checkpoints into joint values using an inverse kinematics solver.
        # 5. Create a JointTrajectory message.

        # Your code starts here ------------------------------
        
        # 步骤1：加载目标检查点 / Step 1: Load target checkpoints
        target_checkpoint_tfs, target_joint_pos = self.load_targets()
        
        # 步骤2：计算最短路径 / Step 2: Calculate shortest path
        min_perm, min_dist = self.get_shortest_path(target_checkpoint_tfs)
        self.get_logger().info("sorted permutation of checkpoints: " + str(min_perm))
        self.get_logger().info("sorted minimum distances of permutations: " + str(min_dist))
        
        # 步骤3：生成中间插值点，实现直线路径 / Step 3: Generate intermediate waypoints for linear path
        self.get_logger().info("Getting Intermediate Checkpoints")
        full_checkpoint_tfs = self.intermediate_tfs(min_perm, target_checkpoint_tfs, 5)
        
        # 可视化路径点 / Visualize trajectory points
        self.get_logger().info(f"publishing {full_checkpoint_tfs.shape[2]} trajectory points")
        self.get_logger().info(f"last checkpoint {str(full_checkpoint_tfs[:, :, -1])}")
        self.publish_traj_tfs(full_checkpoint_tfs)
        
        # 步骤4：将笛卡尔路径转换为关节轨迹 / Step 4: Convert Cartesian path to joint trajectory
        q_checkpoints = self.full_checkpoints_to_joints(
            full_checkpoint_tfs, target_joint_pos[:, 0]
        )
        
        # 步骤5：构建ROS轨迹消息 / Step 5: Construct ROS trajectory message
        traj = JointTrajectory()
        dt = 1  # 时间间隔（秒） / Time interval (seconds)
        t = 0
        
        for q in q_checkpoints:
            traj_point = JointTrajectoryPoint()
            traj_point.positions = q.tolist()
            t = t + dt
            traj_point.time_from_start.sec = t
            traj.points.append(traj_point)
        
        # Your code ends here ------------------------------

        assert isinstance(traj, JointTrajectory)
        return traj

    def load_targets(self):  #给出目标关节角度和变换矩阵 / Provide target joint angles and transformation matrices 
        """This function loads the checkpoint data from the TARGET_JOINT_POSITIONS variable. In this variable you will find each
        row has target joint positions. You need to use forward kinematics to get the goal end-effector position.
        Returns:
            target_cart_tf (4x4x5 np.ndarray): The target 4x4 homogenous transformations of the checkpoints found in the
            bag file. There are a total of 5 transforms (4 checkpoints + 1 initial starting cartesian position).
            target_joint_positions (5x5 np.ndarray): The target joint values for the 4 checkpoints + 1 initial starting
            position.
        """
        num_target_positions = len(TARGET_JOINT_POSITIONS)
        self.get_logger().info(f"{num_target_positions} target positions")
        # Initialize arrays for checkpoint transformations and joint positions
        target_joint_positions = np.zeros((5, num_target_positions + 1))  #对应五个关节.初始化关节角度矩阵 / Corresponds to 5 joints. Initialize joint angle matrix
        # Create a 4x4 transformation matrix, then stack 6 of these matrices together for each checkpoint 初始化T矩阵 / Initialize T matrix
        target_cart_tf = np.repeat(
            np.identity(4), num_target_positions + 1, axis=1
        ).reshape((4, 4, num_target_positions + 1))

        # Get the current starting position of the robot
        target_joint_positions[:, 0] = self.kdl_youbot.current_joint_position
        # Initialize the first checkpoint as the current end effector position
        target_cart_tf[:, :, 0] = self.kdl_youbot.forward_kinematics(   
            target_joint_positions[:, 0].tolist()
        )

        # TODO: populate the transforms in the target_cart_tf object
        # populate the joint positions in the target_joint_positions object
        # Your code starts here ------------------------------
        for i in range(num_target_positions):
            target_joint_positions[:, i + 1] = TARGET_JOINT_POSITIONS[i]
            target_cart_tf[:,:,i+1] = self.kdl_youbot.forward_kinematics(target_joint_positions[:, i + 1].tolist())
        # Your code ends here ------------------------------

        self.get_logger().info(f"{target_cart_tf.shape} target poses")
        assert isinstance(target_cart_tf, np.ndarray)
        assert target_cart_tf.shape == (4, 4, num_target_positions + 1)
        assert isinstance(target_joint_positions, np.ndarray)
        assert target_joint_positions.shape == (5, num_target_positions + 1)

        return target_cart_tf, target_joint_positions

    def get_shortest_path(self, checkpoints_tf):
        """This function takes the checkpoint transformations and computes the order of checkpoints that results
        in the shortest overall path.
        Args:
            checkpoints_tf (np.ndarray): The target checkpoints transformations as a 4x4x5 numpy ndarray.
        Returns:
            sorted_order (np.array): An array of size 5 indicating the order of checkpoint
            min_dist:  (float): The associated distance to the sorted order giving the total estimate for travel
            distance.
        """
        num_checkpoints = checkpoints_tf.shape[2]
        # TODO: implement this method. Make it flexible to accomodate different numbers of targets.
        # Your code starts here ------------------------------
        if num_checkpoints <= 7:   #在下面封装了枚举和贪心两个函数 / Enumeration and greedy algorithms encapsulated below
            sorted_order, min_dist = self.enumerate_search(checkpoints_tf)
        else:
            sorted_order, min_dist = self.greedy_search(checkpoints_tf)
        # Your code ends here ------------------------------

        assert isinstance(sorted_order, np.ndarray)
        assert sorted_order.shape == (num_checkpoints,)
        assert isinstance(min_dist, float)

        return sorted_order, min_dist

    def enumerate_search(self, checkpoints_tf):
        other_points_indices = range(1, checkpoints_tf.shape[2])
        permutaions_index = list(permutations(other_points_indices))
        min_permutation = []
        min_distance = []
        min_dist_so_far = float('inf')
        for permutation in permutaions_index:
            permutation = [0] + list(permutation) #完整的带起始点的路径 / Complete path with starting point

            distance = 0
            for i in range(len(permutation) - 1):   #计算当前路径距离是多少 / Calculate the distance of current path
                distance += np.linalg.norm(checkpoints_tf[:3,3,permutation[i]] - checkpoints_tf[:3,3,permutation[i+1]])

            if distance < min_dist_so_far:
                min_dist_so_far = distance
                min_permutation = permutation

        sorted_order = np.array(min_permutation)
        min_distance = float(min_dist_so_far)
        return sorted_order, min_distance

    def greedy_search(self, checkpoints_tf):
        """Greedy nearest-neighbor search for TSP"""
        positions = checkpoints_tf[:3, 3, :]
        num_checkpoints = checkpoints_tf.shape[2]

        # 初始化从起点0开始 / Initialize starting from point 0
        path = [0]
        total_distance = 0.0
        unvisited_indices = list(range(1, num_checkpoints))
        current_index = 0
        
        # 循环访问所有未访问的点 / Loop to visit all unvisited points
        while unvisited_indices:
            min_dist_to_next = float('inf')
            nearest_neighbor_index = -1

            # 在未访问点中找最近的 / Find the nearest point among unvisited points
            for next_index in unvisited_indices:
                dist = np.linalg.norm(positions[:, current_index] - positions[:, next_index])
                if dist < min_dist_to_next:
                    min_dist_to_next = dist
                    nearest_neighbor_index = next_index
            
            # 移动到最近点并更新状态 / Move to nearest point and update state
            if nearest_neighbor_index != -1:
                total_distance += min_dist_to_next
                current_index = nearest_neighbor_index
                path.append(current_index)
                unvisited_indices.remove(current_index)
            else:
                break

        sorted_order = np.array(path)
        min_dist = total_distance
        
        return sorted_order, min_dist

    def  publish_traj_tfs(self, tfs):
        """This function gets a np.ndarray of transforms and publishes them in a color coded fashion to show how the
        Cartesian path of the robot end-effector.
        Args:
            tfs (np.ndarray): A array of 4x4xn homogenous transformations specifying the end-effector trajectory.
        """
        id = 0
        for i in range(0, tfs.shape[2]):
            marker = Marker()
            marker.id = id
            id += 1
            marker.header.frame_id = "base_link"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.type = marker.SPHERE
            marker.action = marker.ADD
            marker.scale.x = 0.1
            marker.scale.y = 0.1
            marker.scale.z = 0.1
            marker.color.a = 1.0
            marker.color.r = 0.0
            marker.color.g = 0.0 + id * 0.05
            marker.color.b = 1.0 - id * 0.05
            marker.pose.orientation.w = 1.0
            marker.pose.position.x = tfs[0, -1, i]
            marker.pose.position.y = tfs[1, -1, i]
            marker.pose.position.z = tfs[2, -1, i]
            self.checkpoint_pub.publish(marker)

    def intermediate_tfs(
        self, sorted_checkpoint_idx, target_checkpoint_tfs, num_points
    ):
        """This function takes the target checkpoint transforms and the desired order based on the shortest path sorting,
        and calls the decoupled_rot_and_trans() function.
        Args:
            sorted_checkpoint_idx (list): List describing order of checkpoints to follow.
            target_checkpoint_tfs (np.ndarray): the state of the robot joints. In a youbot those are revolute
            num_points (int): Number of intermediate points between checkpoints.
        Returns:
            full_checkpoint_tfs: 4x4x(4xnum_points + 5) homogeneous transformations matrices describing the full desired
            poses of the end-effector position.
        """
        # TODO: implement this
        # Your code starts here ------------------------------
        #多少段路径 / Number of path segments
        num_segments = len(sorted_checkpoint_idx) - 1
        # 中间点总数 / Total number of intermediate points
        total_intermediate_points = num_segments * num_points

        full_checkpoint_tfs = np.zeros((4, 4, total_intermediate_points))
        for i in range(num_segments):
            start_point_index = sorted_checkpoint_idx[i]
            end_point_index = sorted_checkpoint_idx[i+1]

            #起点和终点的T矩阵 / T matrices of start and end points
            start_tf = target_checkpoint_tfs[:, :, start_point_index]
            end_tf = target_checkpoint_tfs[:, :, end_point_index]

            #调用插值函数，生成这一段路径上的所有中间点 / Call interpolation function to generate all intermediate points on this path segment
            intermediate_tfs_segment = self.decoupled_rot_and_trans(
                start_tf, end_tf, num_points
            )
            start_slice_index = i * num_points
            end_slice_index = start_slice_index + num_points

            full_checkpoint_tfs[:, :, start_slice_index:end_slice_index] = intermediate_tfs_segment
        # Your code ends here ------------------------------

        return full_checkpoint_tfs

    def decoupled_rot_and_trans(self, checkpoint_a_tf, checkpoint_b_tf, num_points):
        """This function takes two checkpoint transforms and computes the intermediate transformations
        that follow a straight line path by decoupling rotation and translation.
        Args:
            checkpoint_a_tf (np.ndarray): 4x4 transformation describing pose of checkpoint a.
            checkpoint_b_tf (np.ndarray): 4x4 transformation describing pose of checkpoint b.
            num_points (int): Number of intermediate points between checkpoint a and checkpoint b.
        Returns:
            tfs: 4x4x(num_points) homogeneous transformations matrices describing the full desired
            poses of the end-effector position from checkpoint a to checkpoint b following a linear path.
        """
        self.get_logger().info("checkpoint a")
        self.get_logger().info(str(checkpoint_a_tf))
        self.get_logger().info("checkpoint b")
        self.get_logger().info(str(checkpoint_b_tf))
        # TODO: implement this
        # Your code starts here ------------------------------
        s = np.linspace(0, 1, num_points)

        interpolated_transforms = np.repeat(np.identity(4), num_points, axis=1).reshape((4, 4, num_points))
        
        # 对每个插值参数计算对应的位姿 / Calculate corresponding pose for each interpolation parameter
        for i, t in enumerate(s):
            # 位置插值（线性） / Position interpolation (linear)
            start_position = checkpoint_a_tf[:3, 3]  
            end_position = checkpoint_b_tf[:3, 3]    
            interpolated_position = start_position + t * (end_position - start_position)
            
            # 旋转插值 / Rotation interpolation
            start_rotation = checkpoint_a_tf[:3, :3] 
            end_rotation = checkpoint_b_tf[:3, :3]  
            
            # 计算相对旋转并插值 / Calculate relative rotation and interpolate
            relative_rotation = start_rotation.T @ end_rotation
            rotation_increment = expm(t * logm(relative_rotation))
            interpolated_rotation = start_rotation @ rotation_increment
            
            interpolated_transforms[:3, :3, i] = interpolated_rotation    
            interpolated_transforms[:3, 3, i] = interpolated_position     
        
        # Your code ends here ------------------------------
        return interpolated_transforms

    def full_checkpoints_to_joints(self, full_checkpoint_tfs, init_joint_position):
        """This function takes the full set of checkpoint transformations, including intermediate checkpoints,
        and computes the associated joint positions by calling the ik_position_only() function.
        Args:
            full_checkpoint_tfs (np.ndarray, 4x4xn): 4x4xn transformations describing all the desired poses of the end-effector
            to follow the desired path.
            init_joint_position (np.ndarray):A 5x1 array for the initial joint position of the robot.
        Returns:
            q_checkpoints (np.ndarray, 5xn): For each pose, the solution of the position IK to get the joint position
            for that pose.
        """
        # TODO: Implement this
        # Your code starts here ------------------------------
        
        joint_trajectory = []
        current_joint_guess = init_joint_position.copy()
        
        # 对每个目标位姿求解逆运动学 / Solve inverse kinematics for each target pose
        for checkpoint_idx in range(full_checkpoint_tfs.shape[2]):
            target_pose = full_checkpoint_tfs[:, :, checkpoint_idx]
            
            # 调用逆运动学求解器 / Call inverse kinematics solver
            joint_solution, ik_error = self.ik_position_only(
                target_pose, current_joint_guess
            )
            
            joint_trajectory.append(joint_solution)
            
            # 更新初始猜测为当前解，确保轨迹连续性 / Update initial guess to current solution to ensure trajectory continuity
            current_joint_guess = joint_solution
        
        q_checkpoints = joint_trajectory
        
        # Your code ends here ------------------------------

        return q_checkpoints

    def ik_position_only(self, pose, q0, lam=0.25, num=500):
        """This function implements position only inverse kinematics.
        Args:
            pose (np.ndarray, 4x4): 4x4 transformations describing the pose of the end-effector position.
            q0 (np.ndarray, 5x1):A 5x1 array for the initial starting point of the algorithm.
        Returns:
            q (np.ndarray, 5x1): The IK solution for the given pose.
            error (float): The Cartesian error of the solution.
        """

        # TODO: Implement this
        # Some useful notes:
        # We are only interested in position control - take only the position part of the pose as well as elements of the
        # Jacobian that will affect the position of the error.

        # Your code starts here ------------------------------
        target_position = pose[:3, 3]
        current_joints = q0.copy()
        
        for iteration in range(num):
            # 计算当前关节角度对应的末端位置 / Calculate end-effector position for current joint angles
            current_transform = self.kdl_youbot.forward_kinematics(current_joints.tolist())
            current_position = current_transform[:3, 3]

            position_error = target_position - current_position
            if np.linalg.norm(position_error) < 1e-3:  # 1mm精度 / 1mm precision
                break
            
            # 计算雅可比矩阵（只取位置相关的前3行） / Calculate Jacobian matrix (only first 3 rows for position)
            jacobian_full = self.kdl_youbot.get_jacobian(current_joints.tolist())
            jacobian_position = jacobian_full[:3, :]
            
            # 阻尼最小二乘法计算关节增量 / Calculate joint increment using Damped Least Squares
            #minimize ||JΔq - e||^2 + λ||Δq||^2
            # Δq = J^T × (J×J^T + λI)^(-1) × e
            JJT = jacobian_position @ jacobian_position.T  # J×J^T
            damped_inverse = np.linalg.inv(JJT + lam * np.eye(JJT.shape[0]))  # (J×J^T + λI)^(-1)
            joint_increment = jacobian_position.T @ damped_inverse @ position_error # delta q
            
            # 更新关节角度 / Update joint angles
            current_joints += joint_increment
        
        # 计算最终误差 / Calculate final error
        final_transform = self.kdl_youbot.forward_kinematics(current_joints.tolist())
        final_position = final_transform[:3, 3]
        final_error = np.linalg.norm(target_position - final_position)
        
        q = current_joints
        error = float(final_error)
        
        # Your code ends here ------------------------------

        return q, error


def main(args=None):
    rclpy.init(args=args)

    youbot_planner = YoubotTrajectoryPlanning()

    youbot_planner.run()

    rclpy.spin(youbot_planner)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    youbot_planner.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()