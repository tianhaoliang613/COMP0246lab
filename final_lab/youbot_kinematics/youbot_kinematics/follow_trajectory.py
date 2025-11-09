import rclpy
from rclpy.node import Node
from scipy.linalg import expm
from scipy.linalg import logm
from itertools import permutations
import time
import threading
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker

import numpy as np

from youbot_kinematics.youbotKineStudent import YoubotKinematicStudent
from youbot_kinematics.target_data import TARGET_JOINT_POSITIONS


class YoubotTrajectoryFollower(Node):
    def __init__(self):
        # Initialize node
        super().__init__("youbot_trajectory_follower")

        self.trajectory_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.pub_tf,
            1,
        )

        self.youbot_kin = YoubotKinematicStudent()
        self.arm_joints = [
            "arm_joint_1",
            "arm_joint_2",
            "arm_joint_3",
            "arm_joint_4",
            "arm_joint_5",
        ]

    def pub_tf(self, msg: JointState):

        joint_pos = []

        for joint_name in self.arm_joints:

            joint_idx = msg.name.index(joint_name)
            pos = msg.position[joint_idx]
            joint_pos.append(pos)

        current_pose = self.youbot_kin.forward_kinematics(joint_pos)
        self.youbot_kin.broadcast_pose(current_pose)


def main(args=None):
    rclpy.init(args=args)

    youbot_follower = YoubotTrajectoryFollower()

    rclpy.spin(youbot_follower)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    youbot_follower.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
