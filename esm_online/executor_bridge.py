"""What your writing executor must publish for the monitor (call these from your planner / state machine).

    from esm_online.executor_bridge import EsmPublisher
    pub = EsmPublisher(node)                        # node = your rclpy Node
    pub.start("十_run03", path_mm=strokes_mm, surface_z=0.0)   # strokes in the paper frame (mm), same as the sim's target_mm
    pub.phase("approach") ... pub.phase("write") ...  # every phase change: approach grasp lift tilt write retreat
    pub.spec({"phase": "write", "spec": spec_dict, "frames_world": {"surface:paper": {"p": [...], "R": [[...]]}}})   # every new spec window
    pub.stop()
The spec dict is the same JSON the planner already builds (terms, gripper); frames_world carries the frames in the base frame,
as in the sim traces. Rules read: the planner's paper frame (spec 'write'), the tool point (term 'write'/'lever' point),
the gripper width per phase, TCP goals."""
import json

from std_msgs.msg import String


class EsmPublisher:
    def __init__(self, node, ns="/esm"):
        self.p_phase = node.create_publisher(String, f"{ns}/phase", 10)
        self.p_spec = node.create_publisher(String, f"{ns}/spec", 10)
        self.p_ep = node.create_publisher(String, f"{ns}/episode", 10)

    def start(self, name, path_mm, surface_z):
        self.p_ep.publish(String(data=json.dumps({"cmd": "start", "name": name, "path_mm": path_mm, "surface_z": surface_z})))

    def stop(self):
        self.p_ep.publish(String(data=json.dumps({"cmd": "stop"})))

    def phase(self, name):
        self.p_phase.publish(String(data=name))

    def spec(self, spec):
        self.p_spec.publish(String(data=json.dumps(spec, default=float)))
