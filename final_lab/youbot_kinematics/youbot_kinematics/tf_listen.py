import rclpy
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster
from youbot_kinematics.youbotKineStudent import YoubotKinematicStudent
from transform_helpers.utils import rotmat2q
from geometry_msgs.msg import TransformStamped

class YoubotTfListener(Node):
    def __init__(self):
        super().__init__("youbot_tf_listener")

        self.kinematics = YoubotKinematicStudent()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.subscription = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10)

    def joint_state_callback(self, msg):
        arm_joint_names = [
            "arm_joint_1", "arm_joint_2", "arm_joint_3",
            "arm_joint_4", "arm_joint_5"
        ] #jointstate_msg contains all the joint informations,but we only need the arm joints
        
        #name is unsorted, so we use dict to store the joint name and corresponding positions
        joint_positions_map = dict(zip(msg.name, msg.position))
        current_joint_angles = [joint_positions_map.get(name, 0.0) for name in arm_joint_names]
        #if the key is not found, return 0.0, it's safer than just using get(name)

        end_effector_pose = self.kinematics.forward_kinematics(current_joint_angles)
        
        #create tf message,first we initialize the message,then we set the position and rotation
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = 'follower_frame'

        # the fourth column of the T matrix is the position
        t.transform.translation.x = end_effector_pose[0, 3]
        t.transform.translation.y = end_effector_pose[1, 3]
        t.transform.translation.z = end_effector_pose[2, 3]

        rotation_matrix = end_effector_pose[:3, :3]
        #tf needs quaternion
        q = rotmat2q(rotation_matrix)
        t.transform.rotation = q

        self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    tf_follower_node = YoubotTfListener()
    rclpy.spin(tf_follower_node)
    tf_follower_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
