---
name: robotics-testing
description: >
  Testing strategies, patterns, and tools for robotics software. Use this skill when writing unit tests,
  integration tests, simulation tests, or hardware-in-the-loop tests for robot systems. Trigger whenever
  the user mentions testing ROS nodes, pytest with ROS, launch_testing, simulation testing, CI/CD for
  robotics, test fixtures for sensors, mock hardware, deterministic replay, regression testing for robot
  behaviors, or validating perception/planning/control pipelines. Also covers property-based testing
  for kinematics, fuzz testing for message handlers, golden-file testing for trajectories, TF tree
  validation, service call testing, lifecycle node testing, command multiplexer testing, costmap/nav2
  testing, and QoS-aware integration patterns.
---

# Robotics Testing Skill

## When to Use This Skill
- Writing unit tests for ROS1/ROS2 nodes
- Setting up integration tests with launch_testing
- Mocking hardware (sensors, actuators) for CI/CD
- Building simulation-based test suites
- Testing perception pipelines with ground truth
- Validating trajectory planners and controllers
- Setting up CI/CD pipelines for robotics packages
- Debugging flaky tests in robotics systems
- Testing TF tree integrity and transform chains
- Testing ROS2 service interfaces (request/response)
- Testing lifecycle node state transitions
- Testing command velocity multiplexers and priority logic
- Testing costmap consumers and OccupancyGrid-based nodes
- Validating QoS compatibility across node boundaries

## The Robotics Testing Pyramid

```
                    ╱╲
                   ╱  ╲        Field Tests
                  ╱    ╲       (Real robot, real environment)
                 ╱──────╲
                ╱        ╲     Hardware-in-the-Loop (HIL)
               ╱          ╲    (Real hardware, controlled environment)
              ╱────────────╲
             ╱              ╲   Simulation Tests
            ╱                ╲  (Full sim, realistic physics)
           ╱──────────────────╲
          ╱                    ╲  Integration Tests
         ╱                      ╲ (Multi-node, message passing)
        ╱────────────────────────╲
       ╱                          ╲ Unit Tests
      ╱____________________________╲ (Single function/class, fast, deterministic)

MORE tests at the bottom, FEWER at the top.
Bottom = fast, cheap, deterministic. Top = slow, expensive, realistic.
```

## Unit Testing Patterns

### Testing ROS2 Nodes with pytest

```python
# test_perception_node.py
import pytest
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from my_pkg.perception_node import PerceptionNode
import numpy as np

@pytest.fixture(scope='module')
def ros_context():
    """Initialize ROS2 context once per test module"""
    rclpy.init()
    yield
    rclpy.shutdown()

@pytest.fixture
def perception_node(ros_context):
    """Create a fresh perception node for each test"""
    node = PerceptionNode()
    yield node
    node.destroy_node()

@pytest.fixture
def test_image():
    """Generate a synthetic test image"""
    msg = Image()
    msg.height = 256
    msg.width = 256
    msg.encoding = 'rgb8'
    msg.step = 256 * 3
    msg.data = np.random.randint(0, 255, (256, 256, 3),
                                  dtype=np.uint8).tobytes()
    return msg

class TestPerceptionNode:

    def test_initialization(self, perception_node):
        """Node should initialize with correct default parameters"""
        assert perception_node.get_parameter('confidence_threshold').value == 0.7
        assert perception_node.get_parameter('rate_hz').value == 30.0

    def test_parameter_validation(self, perception_node):
        """Node should reject invalid parameter values"""
        from rcl_interfaces.msg import SetParametersResult
        result = perception_node.set_parameters([
            rclpy.parameter.Parameter('confidence_threshold',
                                       value=-0.5)  # Invalid!
        ])
        assert not result[0].successful

    def test_image_callback_publishes_detections(self, perception_node, test_image):
        """Processing an image should produce detection output"""
        received = []

        # Create a test subscriber
        sub_node = Node('test_subscriber')
        sub_node.create_subscription(
            DetectionArray, '/perception/detections',
            lambda msg: received.append(msg), 10)

        # Simulate image callback
        perception_node.image_callback(test_image)

        # Spin briefly to allow message propagation
        rclpy.spin_once(sub_node, timeout_sec=1.0)
        rclpy.spin_once(perception_node, timeout_sec=1.0)

        # Verify
        assert len(received) > 0
        sub_node.destroy_node()

    def test_empty_image_handling(self, perception_node):
        """Node should handle empty/corrupted images gracefully"""
        empty_msg = Image()  # No data
        # Should not crash
        perception_node.image_callback(empty_msg)
```

### Testing Pure Functions (No ROS Dependency)

```python
# test_kinematics.py
import pytest
import numpy as np
from my_pkg.kinematics import (
    forward_kinematics, inverse_kinematics,
    quaternion_multiply, transform_point
)

class TestForwardKinematics:

    @pytest.mark.parametrize("joint_angles,expected_pos", [
        # Home position
        (np.zeros(7), np.array([0.088, 0.0, 1.033])),
        # Known calibrated pose
        (np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785]),
         np.array([0.307, 0.0, 0.59])),
    ])
    def test_known_poses(self, joint_angles, expected_pos):
        """FK should match known calibrated positions"""
        result = forward_kinematics(joint_angles)
        np.testing.assert_allclose(result[:3], expected_pos, atol=0.01)

    def test_fk_ik_roundtrip(self):
        """FK(IK(pose)) should return the original pose"""
        original_pose = np.array([0.4, 0.1, 0.5, 1.0, 0.0, 0.0, 0.0])
        joint_angles = inverse_kinematics(original_pose)
        recovered_pose = forward_kinematics(joint_angles)
        np.testing.assert_allclose(recovered_pose, original_pose, atol=1e-4)

    def test_joint_limits_respected(self):
        """IK should not return angles outside joint limits"""
        target = np.array([0.5, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
        joints = inverse_kinematics(target)
        for i, (lo, hi) in enumerate(JOINT_LIMITS):
            assert lo <= joints[i] <= hi, \
                f"Joint {i}: {joints[i]} outside [{lo}, {hi}]"


class TestQuaternionMath:

    def test_identity_multiply(self):
        """q * identity = q"""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        result = quaternion_multiply(q, identity)
        np.testing.assert_allclose(result, q, atol=1e-10)

    def test_inverse_multiply(self):
        """q * q_inv = identity"""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        q_inv = np.array([0.5, -0.5, -0.5, -0.5])
        result = quaternion_multiply(q, q_inv)
        np.testing.assert_allclose(result, [1, 0, 0, 0], atol=1e-10)

    @pytest.mark.parametrize("q", [
        np.random.randn(4) for _ in range(20)  # Random quaternions
    ])
    def test_unit_quaternion_preserved(self, q):
        """Multiplication of unit quaternions should produce unit quaternion"""
        q = q / np.linalg.norm(q)  # Normalize
        q2 = np.array([0.707, 0.707, 0, 0])  # 90° rotation
        result = quaternion_multiply(q, q2)
        assert abs(np.linalg.norm(result) - 1.0) < 1e-10
```

### Property-Based Testing with Hypothesis

```python
from hypothesis import given, strategies as st, settings
import hypothesis.extra.numpy as hnp

class TestTrajectoryInterpolation:

    @given(
        start=hnp.arrays(np.float64, (7,),
            elements=st.floats(min_value=-3.14, max_value=3.14)),
        end=hnp.arrays(np.float64, (7,),
            elements=st.floats(min_value=-3.14, max_value=3.14)),
        num_steps=st.integers(min_value=2, max_value=1000),
    )
    @settings(max_examples=200)
    def test_interpolation_properties(self, start, end, num_steps):
        """Trajectory interpolation should satisfy mathematical properties"""
        traj = linear_interpolate(start, end, num_steps)

        # Property 1: Correct number of steps
        assert len(traj) == num_steps

        # Property 2: Starts at start, ends at end
        np.testing.assert_allclose(traj[0], start, atol=1e-10)
        np.testing.assert_allclose(traj[-1], end, atol=1e-10)

        # Property 3: Monotonic progress (each step closer to goal)
        for i in range(1, len(traj)):
            dist_prev = np.linalg.norm(traj[i-1] - end)
            dist_curr = np.linalg.norm(traj[i] - end)
            assert dist_curr <= dist_prev + 1e-10

        # Property 4: No jumps exceed max step size
        diffs = np.diff(traj, axis=0)
        max_step = np.max(np.abs(diffs))
        expected_max = np.max(np.abs(end - start)) / (num_steps - 1)
        assert max_step <= expected_max + 1e-10

    @given(
        points=hnp.arrays(np.float64, (3,),
            elements=st.floats(min_value=-10, max_value=10, allow_nan=False)),
    )
    def test_transform_roundtrip(self, points):
        """Transform followed by inverse transform = identity"""
        T = random_transform_matrix()
        T_inv = np.linalg.inv(T)
        transformed = transform_point(T, points)
        recovered = transform_point(T_inv, transformed)
        np.testing.assert_allclose(recovered, points, atol=1e-8)
```

## Integration Testing

### ROS2 Launch Testing

```python
# test_integration.py
import pytest
import launch_testing
from launch import LaunchDescription
from launch_ros.actions import Node
import rclpy
import unittest

@pytest.mark.launch_test
def generate_test_description():
    """Launch the nodes we want to test"""
    perception_node = Node(
        package='my_pkg', executable='perception_node',
        parameters=[{'use_sim_time': True}],
    )
    planner_node = Node(
        package='my_pkg', executable='planner_node',
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([
        perception_node,
        planner_node,
        launch_testing.actions.ReadyToTest(),
    ])


class TestPerceptionPlannerIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('integration_test')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_perception_publishes_to_planner(self):
        """Perception detections should reach the planner"""
        # Publish a test image
        pub = self.node.create_publisher(Image, '/camera/image_raw', 10)
        test_img = create_test_image_with_object()
        pub.publish(test_img)

        # Wait for planner output
        received = []
        sub = self.node.create_subscription(
            Path, '/planner/path',
            lambda msg: received.append(msg), 10)

        end_time = self.node.get_clock().now() + rclpy.duration.Duration(seconds=5)
        while self.node.get_clock().now() < end_time and not received:
            rclpy.spin_once(self.node, timeout_sec=0.1)

        self.assertGreater(len(received), 0, "Planner should produce a path")
        self.assertGreater(len(received[0].poses), 0, "Path should have poses")
```

### Event-Driven Test Fixtures

Replace time-based `spin_for` with event-driven waiting helpers that avoid flaky tests.

```python
# conftest.py — event-driven integration fixtures
import pytest
import threading
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy


@pytest.fixture(scope="session")
def rclpy_init():
    """Session-scoped ROS2 context — initialized once, shared across all tests."""
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def test_node(rclpy_init):
    """Fresh ROS2 node per test, automatically destroyed."""
    node = Node("integration_test_node")
    yield node
    node.destroy_node()


@pytest.fixture
def wait_for_message(test_node):
    """
    Event-driven message waiter. Returns the first message received on a topic.

    Usage:
        msg = wait_for_message(String, '/my_topic', timeout_sec=5.0)
        assert msg is not None
    """
    def _wait(msg_type, topic, timeout_sec=5.0, qos=10):
        received = []
        event = threading.Event()

        sub = test_node.create_subscription(
            msg_type, topic,
            lambda msg: (received.append(msg), event.set()),
            qos)

        # Spin in background thread so event.wait() can block
        spin_thread = threading.Thread(
            target=lambda: rclpy.spin_until_future_complete(
                test_node,
                rclpy.task.Future(),  # never completes — cancelled by event
                timeout_sec=timeout_sec))
        spin_thread.start()

        event.wait(timeout=timeout_sec)
        spin_thread.join(timeout=1.0)
        test_node.destroy_subscription(sub)
        return received[0] if received else None

    return _wait


@pytest.fixture
def wait_for_messages(test_node):
    """
    Collect N messages from a topic with timeout.

    Usage:
        msgs = wait_for_messages(Odometry, '/odom', count=10, timeout_sec=5.0)
        assert len(msgs) == 10
    """
    def _wait(msg_type, topic, count=1, timeout_sec=5.0, qos=10):
        received = []
        event = threading.Event()

        def _cb(msg):
            received.append(msg)
            if len(received) >= count:
                event.set()

        sub = test_node.create_subscription(msg_type, topic, _cb, qos)

        spin_thread = threading.Thread(
            target=lambda: rclpy.spin_until_future_complete(
                test_node, rclpy.task.Future(), timeout_sec=timeout_sec))
        spin_thread.start()

        event.wait(timeout=timeout_sec)
        spin_thread.join(timeout=1.0)
        test_node.destroy_subscription(sub)
        return received

    return _wait


@pytest.fixture
def publish_and_wait(test_node, wait_for_message):
    """
    Publish a message on one topic, wait for a response on another.
    Tests the input→output contract of a node.

    Usage:
        response = publish_and_wait(
            pub_type=Twist, pub_topic='/cmd_vel', pub_msg=twist_msg,
            sub_type=Odometry, sub_topic='/odom', timeout_sec=3.0)
    """
    def _pub_wait(pub_type, pub_topic, pub_msg,
                  sub_type, sub_topic, timeout_sec=5.0, qos=10):
        pub = test_node.create_publisher(pub_type, pub_topic, qos)

        # Set up subscriber first, then publish
        received = []
        event = threading.Event()

        sub = test_node.create_subscription(
            sub_type, sub_topic,
            lambda msg: (received.append(msg), event.set()),
            qos)

        # Brief spin to let DDS discover pub/sub
        rclpy.spin_once(test_node, timeout_sec=0.1)
        pub.publish(pub_msg)

        spin_thread = threading.Thread(
            target=lambda: rclpy.spin_until_future_complete(
                test_node, rclpy.task.Future(), timeout_sec=timeout_sec))
        spin_thread.start()

        event.wait(timeout=timeout_sec)
        spin_thread.join(timeout=1.0)
        test_node.destroy_subscription(sub)
        test_node.destroy_publisher(pub)
        return received[0] if received else None

    return _pub_wait
```

### Service Call Testing

```python
# conftest.py — service testing fixtures

@pytest.fixture
def call_service(test_node):
    """
    Synchronous service call helper for integration tests.

    Usage:
        response = call_service(Trigger, '/logger/start_recording', Trigger.Request())
        assert response.success
    """
    def _call(srv_type, service_name, request, timeout_sec=5.0):
        client = test_node.create_client(srv_type, service_name)

        # Wait for service to be available
        assert client.wait_for_service(timeout_sec=timeout_sec), \
            f"Service {service_name} not available after {timeout_sec}s"

        future = client.call_async(request)
        rclpy.spin_until_future_complete(test_node, future, timeout_sec=timeout_sec)

        assert future.done(), f"Service call to {service_name} timed out"
        test_node.destroy_client(client)
        return future.result()

    return _call


# Example: testing a service-heavy node
@pytest.mark.integration
class TestMissionManagerServices:

    def test_list_maps_returns_response(self, call_service):
        """Mission manager should respond to list_maps service"""
        from remote_telemetry_interfaces.srv import ListMaps
        response = call_service(ListMaps, '/mission_manager/list_maps',
                                ListMaps.Request())
        assert hasattr(response, 'map_names')

    def test_delete_map_requires_confirmation(self, call_service):
        """Delete should fail without confirm flag"""
        from remote_telemetry_interfaces.srv import DeleteMapSession
        req = DeleteMapSession.Request()
        req.map_name = 'nonexistent_map'
        req.confirm = False
        response = call_service(DeleteMapSession,
                                '/mission_manager/delete_map', req)
        assert not response.success

    def test_save_then_load_roundtrip(self, call_service):
        """Save a map, then load it — verify the roundtrip"""
        from remote_telemetry_interfaces.srv import SaveMapWithFolder, LoadMapByName
        save_req = SaveMapWithFolder.Request()
        save_req.map_name = 'test_map'
        save_resp = call_service(SaveMapWithFolder,
                                 '/mission_manager/save_map_with_folder', save_req)
        assert save_resp.success

        load_req = LoadMapByName.Request()
        load_req.map_name = 'test_map'
        load_resp = call_service(LoadMapByName,
                                 '/mission_manager/load_map', load_req)
        assert load_resp.success
```

### TF Tree Testing

```python
# conftest.py — TF testing fixtures
import tf2_ros
from geometry_msgs.msg import TransformStamped
import math


@pytest.fixture
def tf_broadcaster(test_node):
    """Publish static or dynamic TF transforms for testing."""
    broadcaster = tf2_ros.TransformBroadcaster(test_node)
    static_broadcaster = tf2_ros.StaticTransformBroadcaster(test_node)

    class TFHelper:
        def broadcast(self, parent, child, translation=(0, 0, 0),
                      rotation=(0, 0, 0, 1)):
            t = TransformStamped()
            t.header.stamp = test_node.get_clock().now().to_msg()
            t.header.frame_id = parent
            t.child_frame_id = child
            t.transform.translation.x = float(translation[0])
            t.transform.translation.y = float(translation[1])
            t.transform.translation.z = float(translation[2])
            t.transform.rotation.x = float(rotation[0])
            t.transform.rotation.y = float(rotation[1])
            t.transform.rotation.z = float(rotation[2])
            t.transform.rotation.w = float(rotation[3])
            broadcaster.sendTransform(t)

        def broadcast_static(self, parent, child, translation=(0, 0, 0),
                             rotation=(0, 0, 0, 1)):
            t = TransformStamped()
            t.header.stamp = test_node.get_clock().now().to_msg()
            t.header.frame_id = parent
            t.child_frame_id = child
            t.transform.translation.x = float(translation[0])
            t.transform.translation.y = float(translation[1])
            t.transform.translation.z = float(translation[2])
            t.transform.rotation.x = float(rotation[0])
            t.transform.rotation.y = float(rotation[1])
            t.transform.rotation.z = float(rotation[2])
            t.transform.rotation.w = float(rotation[3])
            static_broadcaster.sendTransform(t)

    return TFHelper()


@pytest.fixture
def tf_buffer(test_node):
    """TF2 buffer+listener for looking up transforms in tests."""
    buf = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buf, test_node)
    # Spin briefly to allow listener to connect
    rclpy.spin_once(test_node, timeout_sec=0.2)
    return buf


@pytest.fixture
def assert_tf_available(tf_buffer, test_node):
    """
    Assert that a TF frame exists and is reachable within timeout.

    Usage:
        assert_tf_available('map', 'base_link', timeout_sec=3.0)
    """
    def _assert(parent_frame, child_frame, timeout_sec=3.0):
        import time
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            rclpy.spin_once(test_node, timeout_sec=0.1)
            if tf_buffer.can_transform(parent_frame, child_frame,
                                       rclpy.time.Time()):
                return tf_buffer.lookup_transform(
                    parent_frame, child_frame, rclpy.time.Time())
            time.sleep(0.1)
        raise AssertionError(
            f"TF {parent_frame} → {child_frame} not available "
            f"after {timeout_sec}s")

    return _assert


# Example: testing localization monitor's TF jump detection
@pytest.mark.integration
class TestTFJumpDetection:

    def test_stable_tf_no_alert(self, tf_broadcaster, wait_for_message, test_node):
        """Stable TF should not trigger jump alert"""
        # Publish steady map→odom transform
        for _ in range(20):
            tf_broadcaster.broadcast('map', 'odom',
                                     translation=(1.0, 2.0, 0.0))
            rclpy.spin_once(test_node, timeout_sec=0.05)

        status = wait_for_message(
            LocalizationStatus, '/localization_monitor/localization_status',
            timeout_sec=3.0)
        assert status is not None
        assert status.tf_jump_detected is False

    def test_large_tf_jump_triggers_alert(self, tf_broadcaster,
                                          wait_for_message, test_node):
        """A sudden large TF jump should be detected"""
        # Publish initial transform
        tf_broadcaster.broadcast('map', 'odom', translation=(1.0, 0.0, 0.0))
        rclpy.spin_once(test_node, timeout_sec=0.1)

        # Jump to a very different position
        tf_broadcaster.broadcast('map', 'odom', translation=(5.0, 5.0, 0.0))
        rclpy.spin_once(test_node, timeout_sec=0.1)

        status = wait_for_message(
            TFJumpStatus, '/localization_monitor/tf_jump_status',
            timeout_sec=3.0)
        assert status is not None
        assert status.jump_detected is True

    def test_tf_chain_integrity(self, tf_broadcaster, assert_tf_available):
        """Full TF chain map→odom→base_footprint→base_link should resolve"""
        tf_broadcaster.broadcast_static('base_footprint', 'base_link',
                                        translation=(0, 0, 0.1311))
        tf_broadcaster.broadcast('odom', 'base_footprint',
                                 translation=(1.0, 0.5, 0.0))
        tf_broadcaster.broadcast('map', 'odom',
                                 translation=(0.0, 0.0, 0.0))

        # Should be able to look up map→base_link through the chain
        transform = assert_tf_available('map', 'base_link')
        assert abs(transform.transform.translation.x - 1.0) < 0.01
        assert abs(transform.transform.translation.z - 0.1311) < 0.01
```

### Lifecycle Node Testing

```python
# Testing nodes that implement the ROS2 Managed Node (lifecycle) protocol.
from lifecycle_msgs.srv import ChangeState, GetState
from lifecycle_msgs.msg import Transition, State


@pytest.fixture
def lifecycle_client(test_node):
    """
    Drive lifecycle transitions and assert state for managed nodes.

    Usage:
        lifecycle_client.configure('grid_pattern_planner')
        lifecycle_client.activate('grid_pattern_planner')
        state = lifecycle_client.get_state('grid_pattern_planner')
        assert state == State.PRIMARY_STATE_ACTIVE
    """
    class LifecycleHelper:
        def _change_state(self, node_name, transition_id, timeout_sec=5.0):
            client = test_node.create_client(
                ChangeState, f'/{node_name}/change_state')
            assert client.wait_for_service(timeout_sec=timeout_sec), \
                f"Lifecycle service for {node_name} not available"

            req = ChangeState.Request()
            req.transition.id = transition_id
            future = client.call_async(req)
            rclpy.spin_until_future_complete(
                test_node, future, timeout_sec=timeout_sec)
            assert future.result().success, \
                f"Transition {transition_id} failed for {node_name}"
            test_node.destroy_client(client)

        def configure(self, node_name):
            self._change_state(node_name, Transition.TRANSITION_CONFIGURE)

        def activate(self, node_name):
            self._change_state(node_name, Transition.TRANSITION_ACTIVATE)

        def deactivate(self, node_name):
            self._change_state(node_name, Transition.TRANSITION_DEACTIVATE)

        def cleanup(self, node_name):
            self._change_state(node_name, Transition.TRANSITION_CLEANUP)

        def shutdown(self, node_name):
            self._change_state(
                node_name,
                Transition.TRANSITION_ACTIVE_SHUTDOWN)

        def get_state(self, node_name, timeout_sec=5.0):
            client = test_node.create_client(
                GetState, f'/{node_name}/get_state')
            assert client.wait_for_service(timeout_sec=timeout_sec)
            future = client.call_async(GetState.Request())
            rclpy.spin_until_future_complete(
                test_node, future, timeout_sec=timeout_sec)
            test_node.destroy_client(client)
            return future.result().current_state.id

    return LifecycleHelper()


# Example: testing a coverage planner lifecycle node
@pytest.mark.integration
class TestGridPlannerLifecycle:

    def test_configure_creates_publishers(self, lifecycle_client, test_node):
        """After configure, planner topics should exist but not publish"""
        lifecycle_client.configure('grid_pattern_planner')
        state = lifecycle_client.get_state('grid_pattern_planner')
        assert state == State.PRIMARY_STATE_INACTIVE

        # Topic should exist but no messages yet
        topics = dict(test_node.get_topic_names_and_types())
        assert '/grid_planner/pattern_status' in topics

    def test_activate_starts_publishing(self, lifecycle_client,
                                        wait_for_message):
        """After activate, status messages should be published"""
        lifecycle_client.configure('grid_pattern_planner')
        lifecycle_client.activate('grid_pattern_planner')

        status = wait_for_message(
            GridPatternStatus, '/grid_planner/pattern_status',
            timeout_sec=3.0)
        assert status is not None

    def test_deactivate_stops_execution(self, lifecycle_client, call_service):
        """Deactivating mid-execution should abort the pattern"""
        lifecycle_client.configure('grid_pattern_planner')
        lifecycle_client.activate('grid_pattern_planner')

        # Start a pattern execution
        call_service(Trigger, '/grid_planner/execute_pattern',
                     Trigger.Request())

        # Deactivate should abort cleanly
        lifecycle_client.deactivate('grid_pattern_planner')
        state = lifecycle_client.get_state('grid_pattern_planner')
        assert state == State.PRIMARY_STATE_INACTIVE
```

### Command Velocity Multiplexer Testing

```python
# Testing priority-based twist_mux command routing and emergency stop behavior.
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
import time


@pytest.fixture
def twist_publisher(test_node):
    """Create publishers for multiple cmd_vel input sources."""
    class TwistPubs:
        def __init__(self):
            self.auto = test_node.create_publisher(
                Twist, '/cmd_vel_auto', 10)
            self.teleop = test_node.create_publisher(
                Twist, '/joy_cmd_vel', 10)
            self.estop = test_node.create_publisher(
                Bool, '/emergency_stop', 10)

        def send_auto(self, linear_x=0.0, angular_z=0.0):
            msg = Twist()
            msg.linear.x = linear_x
            msg.angular.z = angular_z
            self.auto.publish(msg)

        def send_teleop(self, linear_x=0.0, angular_z=0.0):
            msg = Twist()
            msg.linear.x = linear_x
            msg.angular.z = angular_z
            self.teleop.publish(msg)

        def send_estop(self, locked=True):
            msg = Bool()
            msg.data = locked
            self.estop.publish(msg)

    return TwistPubs()


@pytest.mark.integration
class TestTwistMuxPriority:

    def test_auto_passes_through_alone(self, twist_publisher,
                                        wait_for_message):
        """Auto nav commands should reach /cmd_vel when no teleop active"""
        twist_publisher.send_auto(linear_x=0.5)
        msg = wait_for_message(Twist, '/cmd_vel', timeout_sec=3.0)
        assert msg is not None
        assert abs(msg.linear.x - 0.5) < 0.01

    def test_teleop_overrides_auto(self, twist_publisher, wait_for_messages,
                                    test_node):
        """Teleop (priority 100) should override auto (priority 50)"""
        # Send both simultaneously
        twist_publisher.send_auto(linear_x=0.5)
        rclpy.spin_once(test_node, timeout_sec=0.05)
        twist_publisher.send_teleop(linear_x=1.0)

        msgs = wait_for_messages(Twist, '/cmd_vel', count=3, timeout_sec=3.0)
        # The most recent output should be teleop's value
        last = msgs[-1]
        assert abs(last.linear.x - 1.0) < 0.01

    def test_emergency_stop_locks_output(self, twist_publisher,
                                          wait_for_messages, test_node):
        """E-stop should lock the mux — no commands pass through"""
        twist_publisher.send_estop(locked=True)
        rclpy.spin_once(test_node, timeout_sec=0.1)

        twist_publisher.send_teleop(linear_x=1.0)
        msgs = wait_for_messages(Twist, '/cmd_vel', count=1, timeout_sec=1.0)

        # Either no message or zero velocity
        if msgs:
            assert abs(msgs[-1].linear.x) < 0.01

    def test_teleop_timeout_falls_back_to_auto(self, twist_publisher,
                                                wait_for_messages, test_node):
        """After teleop timeout (0.2s), auto should pass through again"""
        # Start with teleop active
        twist_publisher.send_teleop(linear_x=1.0)
        rclpy.spin_once(test_node, timeout_sec=0.05)

        # Stop teleop, keep auto sending
        time.sleep(0.3)  # Wait for teleop timeout
        twist_publisher.send_auto(linear_x=0.5)

        msgs = wait_for_messages(Twist, '/cmd_vel', count=3, timeout_sec=3.0)
        last = msgs[-1]
        assert abs(last.linear.x - 0.5) < 0.01
```

### Costmap and OccupancyGrid Testing

```python
# Synthetic costmap generation for testing nodes that consume OccupancyGrid.
from nav_msgs.msg import OccupancyGrid, MapMetaData
from geometry_msgs.msg import Pose
import numpy as np


@pytest.fixture
def costmap_publisher(test_node):
    """
    Publish synthetic OccupancyGrid costmaps with known obstacle placements.

    Usage:
        costmap_publisher.publish_empty(width=100, height=100, resolution=0.05)
        costmap_publisher.publish_with_obstacle(
            obstacle_x=2.0, obstacle_y=1.0, obstacle_radius=0.3)
    """
    pub = test_node.create_publisher(
        OccupancyGrid, '/local_costmap/costmap', 10)

    class CostmapHelper:
        def _make_grid(self, width, height, resolution, origin_x=0.0,
                       origin_y=0.0):
            grid = OccupancyGrid()
            grid.header.stamp = test_node.get_clock().now().to_msg()
            grid.header.frame_id = 'map'
            grid.info.resolution = resolution
            grid.info.width = width
            grid.info.height = height
            grid.info.origin.position.x = origin_x
            grid.info.origin.position.y = origin_y
            grid.data = [0] * (width * height)
            return grid

        def publish_empty(self, width=200, height=200, resolution=0.05):
            """Publish an obstacle-free costmap."""
            grid = self._make_grid(width, height, resolution,
                                   origin_x=-width * resolution / 2,
                                   origin_y=-height * resolution / 2)
            pub.publish(grid)
            return grid

        def publish_with_obstacle(self, obstacle_x, obstacle_y,
                                  obstacle_radius=0.3,
                                  width=200, height=200, resolution=0.05):
            """Publish a costmap with a circular obstacle at world coordinates."""
            grid = self._make_grid(width, height, resolution,
                                   origin_x=-width * resolution / 2,
                                   origin_y=-height * resolution / 2)
            data = list(grid.data)

            for gy in range(height):
                for gx in range(width):
                    wx = grid.info.origin.position.x + gx * resolution
                    wy = grid.info.origin.position.y + gy * resolution
                    dist = math.sqrt((wx - obstacle_x)**2 +
                                     (wy - obstacle_y)**2)
                    if dist <= obstacle_radius:
                        data[gy * width + gx] = 100  # lethal

            grid.data = data
            pub.publish(grid)
            return grid

        def publish_wall(self, wall_x, wall_y_start, wall_y_end,
                         width=200, height=200, resolution=0.05):
            """Publish a costmap with a wall (line of lethal cells)."""
            grid = self._make_grid(width, height, resolution,
                                   origin_x=-width * resolution / 2,
                                   origin_y=-height * resolution / 2)
            data = list(grid.data)

            gx = int((wall_x - grid.info.origin.position.x) / resolution)
            gy_start = int((wall_y_start - grid.info.origin.position.y)
                          / resolution)
            gy_end = int((wall_y_end - grid.info.origin.position.y)
                        / resolution)

            for gy in range(max(0, gy_start), min(height, gy_end)):
                if 0 <= gx < width:
                    data[gy * width + gx] = 100

            grid.data = data
            pub.publish(grid)
            return grid

    return CostmapHelper()


# Example: testing proximity detection with synthetic costmaps
@pytest.mark.integration
class TestProximityDetection:

    def test_no_obstacles_no_alert(self, costmap_publisher, tf_broadcaster,
                                   wait_for_message, test_node):
        """Empty costmap should produce zero danger levels"""
        tf_broadcaster.broadcast('map', 'base_link')
        rclpy.spin_once(test_node, timeout_sec=0.1)

        costmap_publisher.publish_empty()

        alert = wait_for_message(
            ProximityAlert, '/obstacle_proximity', timeout_sec=3.0)
        assert alert is not None
        for zone in alert.zones:
            assert zone.danger_level == 0.0

    def test_obstacle_ahead_detected(self, costmap_publisher, tf_broadcaster,
                                     wait_for_message, test_node):
        """Obstacle directly ahead should trigger front zone alert"""
        tf_broadcaster.broadcast('map', 'base_link')
        rclpy.spin_once(test_node, timeout_sec=0.1)

        # Place obstacle 0.3m ahead of robot
        costmap_publisher.publish_with_obstacle(
            obstacle_x=0.3, obstacle_y=0.0, obstacle_radius=0.1)

        alert = wait_for_message(
            ProximityAlert, '/obstacle_proximity', timeout_sec=3.0)
        assert alert is not None

        # Front zone (0°) should have high danger
        front_zone = [z for z in alert.zones
                      if abs(z.angle_degrees) < 10][0]
        assert front_zone.danger_level > 0.5
        assert front_zone.obstacle_detected is True
```

### QoS-Aware Testing

```python
# Testing QoS compatibility — mismatched QoS is a common ROS2 integration bug.
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, \
    HistoryPolicy


@pytest.fixture
def qos_profiles():
    """Common QoS profiles for testing compatibility."""
    class QoSProfiles:
        # Match sensor data publishers (best effort, volatile)
        sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=5)

        # Match reliable publishers (default)
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=10)

        # Match transient_local publishers (late-joining subscribers get last msg)
        transient_local = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=1)

        # Match action/service QoS
        services = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=10)

    return QoSProfiles()


@pytest.mark.integration
class TestQoSCompatibility:

    def test_sensor_topic_best_effort(self, test_node, qos_profiles):
        """Sensor topics should be subscribable with BEST_EFFORT QoS"""
        received = []
        sub = test_node.create_subscription(
            LaserScan, '/scan',
            lambda msg: received.append(msg),
            qos_profiles.sensor)
        # Verify subscription created without QoS mismatch warning
        assert sub is not None
        test_node.destroy_subscription(sub)

    def test_transient_local_gets_last_message(self, test_node, qos_profiles):
        """Transient local topics should deliver last message to late joiners"""
        from std_msgs.msg import String

        # Publish with transient_local before subscriber exists
        pub = test_node.create_publisher(
            String, '/test_transient', qos_profiles.transient_local)
        msg = String()
        msg.data = 'persisted_value'
        pub.publish(msg)
        rclpy.spin_once(test_node, timeout_sec=0.1)

        # Late-joining subscriber should still receive it
        received = []
        event = threading.Event()
        sub = test_node.create_subscription(
            String, '/test_transient',
            lambda m: (received.append(m), event.set()),
            qos_profiles.transient_local)

        event.wait(timeout=3.0)
        assert len(received) > 0
        assert received[0].data == 'persisted_value'

        test_node.destroy_subscription(sub)
        test_node.destroy_publisher(pub)
```

## Mock Hardware Patterns

```python
class MockCamera:
    """Mock camera for testing without hardware"""

    def __init__(self, image_dir=None, resolution=(640, 480)):
        self.resolution = resolution
        self.frame_count = 0

        if image_dir:
            # Use pre-recorded test images
            self.images = self._load_test_images(image_dir)
        else:
            # Generate synthetic images
            self.images = None

    def get_frame(self):
        self.frame_count += 1
        if self.images:
            idx = self.frame_count % len(self.images)
            return self.images[idx]
        else:
            return self._generate_synthetic_frame()

    def _generate_synthetic_frame(self):
        """Generate a deterministic test frame with known objects"""
        img = np.zeros((*self.resolution[::-1], 3), dtype=np.uint8)
        # Draw a red rectangle (simulated object)
        img[100:200, 150:250] = [255, 0, 0]
        return img


class MockJointStatePublisher:
    """Publish deterministic joint states for testing"""

    def __init__(self, node, trajectory=None):
        self.pub = node.create_publisher(
            JointState, '/joint_states', 10)
        self.step = 0

        if trajectory is not None:
            self.trajectory = trajectory
        else:
            # Sinusoidal motion for testing
            t = np.linspace(0, 2*np.pi, 100)
            self.trajectory = np.column_stack([
                0.1 * np.sin(t + i * 0.5) for i in range(7)
            ])

    def publish_next(self):
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = [f'joint_{i}' for i in range(7)]
        idx = self.step % len(self.trajectory)
        msg.position = self.trajectory[idx].tolist()
        self.pub.publish(msg)
        self.step += 1
```

### Mock LaserScan Publisher

```python
class MockLaserScanPublisher:
    """Publish synthetic LaserScan data with controllable obstacles."""

    def __init__(self, node, topic='/scan', num_beams=360,
                 angle_min=-math.pi, angle_max=math.pi,
                 range_min=0.1, range_max=12.0):
        self.node = node
        self.pub = node.create_publisher(LaserScan, topic, 10)
        self.num_beams = num_beams
        self.angle_min = angle_min
        self.angle_max = angle_max
        self.range_min = range_min
        self.range_max = range_max

    def publish_clear(self):
        """All beams at max range — no obstacles."""
        msg = self._make_scan([self.range_max] * self.num_beams)
        self.pub.publish(msg)

    def publish_with_obstacle(self, angle_deg, distance, width_deg=10):
        """Place an obstacle at given angle and distance."""
        ranges = [self.range_max] * self.num_beams
        center_idx = int((math.radians(angle_deg) - self.angle_min)
                        / (self.angle_max - self.angle_min) * self.num_beams)
        width_idx = int(width_deg / 360.0 * self.num_beams)

        for i in range(center_idx - width_idx // 2,
                       center_idx + width_idx // 2):
            idx = i % self.num_beams
            ranges[idx] = distance

        msg = self._make_scan(ranges)
        self.pub.publish(msg)

    def _make_scan(self, ranges):
        msg = LaserScan()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'laser'
        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_max
        msg.angle_increment = (self.angle_max - self.angle_min) / self.num_beams
        msg.range_min = self.range_min
        msg.range_max = self.range_max
        msg.ranges = [float(r) for r in ranges]
        return msg
```

## Golden File Testing (Trajectory Regression)

```python
class TestTrajectoryRegression:
    """Compare planner output against known-good trajectories"""

    GOLDEN_DIR = Path(__file__).parent / 'golden_trajectories'

    def test_straight_line_plan(self):
        start = np.array([0.3, 0.0, 0.5])
        goal = np.array([0.5, 0.2, 0.3])

        trajectory = planner.plan(start, goal)

        golden_file = self.GOLDEN_DIR / 'straight_line.npy'
        if not golden_file.exists():
            # First run: save as golden
            np.save(golden_file, trajectory)
            pytest.skip("Golden file created — re-run to test")

        golden = np.load(golden_file)
        np.testing.assert_allclose(trajectory, golden, atol=1e-4,
            err_msg="Trajectory regression! Planner output changed.")

    def test_obstacle_avoidance_plan(self):
        start = np.array([0.3, 0.0, 0.5])
        goal = np.array([0.5, 0.2, 0.3])
        obstacles = [Sphere(center=[0.4, 0.1, 0.4], radius=0.05)]

        trajectory = planner.plan(start, goal, obstacles=obstacles)

        # Verify no collisions
        for point in trajectory:
            for obs in obstacles:
                dist = np.linalg.norm(point[:3] - obs.center)
                assert dist > obs.radius, \
                    f"Collision at {point[:3]}, dist={dist:.4f}"
```

## Simulation Testing

```python
class SimulationTestHarness:
    """Run behavior tests in simulation with deterministic physics"""

    def __init__(self, sim_config):
        self.sim = MuJoCoSimulator(sim_config)
        self.sim.set_seed(42)  # Deterministic physics

    def test_pick_and_place(self):
        """Full pick-and-place task in simulation"""
        # Setup scene
        self.sim.reset()
        self.sim.spawn_object('red_block', pose=[0.4, 0.1, 0.02])

        # Run behavior tree
        bt = create_pick_place_tree()
        bt.setup(sim=self.sim)

        max_steps = 1000
        for step in range(max_steps):
            bt.tick()
            self.sim.step()

            if bt.root.status == Status.SUCCESS:
                break

        # Verify outcome
        block_pose = self.sim.get_object_pose('red_block')
        target_pose = np.array([0.5, -0.1, 0.02])
        assert np.linalg.norm(block_pose[:3] - target_pose) < 0.02, \
            f"Block not at target: {block_pose[:3]} vs {target_pose}"
        assert step < max_steps - 1, "Task did not complete in time"

    def test_collision_safety(self):
        """Robot should never collide with table"""
        self.sim.reset()
        self.sim.spawn_object('obstacle', pose=[0.35, 0.0, 0.15])

        trajectory = planner.plan_with_obstacle(
            start=[0.3, -0.2, 0.3],
            goal=[0.3, 0.2, 0.3])

        for joints in trajectory:
            self.sim.set_joint_positions(joints)
            contacts = self.sim.get_contacts()
            robot_contacts = [c for c in contacts
                            if 'robot' in c.body1 or 'robot' in c.body2]
            assert len(robot_contacts) == 0, \
                f"Robot collision detected: {robot_contacts}"
```

## CI/CD Pipeline for Robotics

```yaml
# .github/workflows/robotics_ci.yml
name: Robotics CI

on: [push, pull_request]

jobs:
  unit-tests:
    runs-on: ubuntu-22.04
    container:
      image: ros:humble-ros-base
    steps:
      - uses: actions/checkout@v4

      - name: Install dependencies
        run: |
          apt-get update
          rosdep install --from-paths src --ignore-src -y
          pip install pytest hypothesis numpy

      - name: Build
        run: |
          source /opt/ros/humble/setup.bash
          colcon build --packages-select my_pkg
          source install/setup.bash

      - name: Unit tests
        run: |
          source install/setup.bash
          colcon test --packages-select my_pkg
          colcon test-result --verbose

  integration-tests:
    runs-on: ubuntu-22.04
    container:
      image: ros:humble-ros-base
    needs: unit-tests
    steps:
      - uses: actions/checkout@v4

      - name: Build full workspace
        run: |
          source /opt/ros/humble/setup.bash
          colcon build

      - name: Integration tests
        run: |
          source install/setup.bash
          launch_test src/my_pkg/test/test_integration.py

  simulation-tests:
    runs-on: ubuntu-22.04
    needs: integration-tests
    steps:
      - uses: actions/checkout@v4

      - name: Setup MuJoCo
        run: pip install mujoco

      - name: Simulation tests
        run: pytest tests/simulation/ -v --timeout=120
```

## Testing Anti-Patterns

### 1. Testing with `sleep()`
```python
# BAD: Flaky, slow, non-deterministic
def test_message_received():
    pub.publish(msg)
    time.sleep(2.0)  # Hope it arrives!
    assert received

# GOOD: Event-driven waiting with timeout
def test_message_received():
    pub.publish(msg)
    event = threading.Event()
    sub = create_sub(callback=lambda m: event.set())
    assert event.wait(timeout=5.0), "Message not received within timeout"
```

### 2. Not Testing Failure Cases
```python
# BAD: Only test the happy path

# GOOD: Test failures explicitly
def test_planner_unreachable_goal(self):
    """Planner should return None for unreachable goals"""
    result = planner.plan(start, unreachable_goal)
    assert result is None

def test_perception_no_objects(self):
    """Perception should return empty list when no objects visible"""
    empty_image = np.zeros((256, 256, 3), dtype=np.uint8)
    detections = perception.detect(empty_image)
    assert detections == []
```

### 3. Non-Deterministic Tests
```python
# BAD: Random seed changes between runs
trajectory = planner.plan(start, goal)  # Uses random sampling internally

# GOOD: Fix random seed for reproducibility
def test_rrt_planner(self):
    np.random.seed(42)
    trajectory = planner.plan(start, goal, seed=42)
    assert len(trajectory) > 0
```

### 4. QoS Mismatch Across Test Boundaries
```python
# BAD: Using default QoS when the node publishes with BEST_EFFORT
sub = node.create_subscription(LaserScan, '/scan', callback, 10)
# Silently receives nothing — subscriber is RELIABLE, publisher is BEST_EFFORT

# GOOD: Match the publisher's QoS profile
from rclpy.qos import qos_profile_sensor_data
sub = node.create_subscription(LaserScan, '/scan', callback,
                               qos_profile_sensor_data)
```

### 5. Forgetting DDS Discovery Time
```python
# BAD: Publish immediately after creating publisher
pub = node.create_publisher(Twist, '/cmd_vel', 10)
pub.publish(msg)  # May be lost — DDS hasn't discovered subscribers yet

# GOOD: Allow discovery time or check matched subscriptions
pub = node.create_publisher(Twist, '/cmd_vel', 10)
rclpy.spin_once(node, timeout_sec=0.1)  # Allow DDS discovery
pub.publish(msg)
```
