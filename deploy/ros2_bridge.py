#!/usr/bin/env python3
"""Lightweight ROS 2 Humble bridge (runs under system Python 3.10 with rclpy).

Bridges ROS 2 topics <-> infer_daksha.py (Python 3.12 lerobot env) over a local Unix socket.
- Subscribes to /RightArmSystem_ordered_joint_states + /LeftArmSystem_ordered_joint_states
  (or a single /joint_states topic)
- Subscribes to 3 camera topics (auto-detects CompressedImage when topic ends with /compressed)
- In DRY RUN (default, no --real): creates ZERO publishers, so the arm CANNOT move.
- With --real: publishes commands to /joint_cmd (JointState) or MIT JointTrajectory controllers.
"""
from __future__ import annotations

import argparse
import os
import pickle
import socket
import struct
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CompressedImage, Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def send_msg(conn: socket.socket, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(data)) + data)


def recv_msg(conn: socket.socket):
    hdr = b""
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("!I", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            return None
        buf.extend(chunk)
    return pickle.loads(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--right-joint-topic", default="/RightArmSystem_ordered_joint_states")
    ap.add_argument("--left-joint-topic", default="/LeftArmSystem_ordered_joint_states")
    ap.add_argument("--cam-topics", nargs=3, required=True)
    ap.add_argument("--real", action="store_true", help="ONLY with --real are command publishers created")
    ap.add_argument("--pub-mode", choices=["joint_cmd", "mit"], default="joint_cmd")
    ap.add_argument("--cmd-topic", default="/joint_cmd")
    ap.add_argument("--traj-lead-ms", type=float, default=50.0)
    a = ap.parse_args()

    rclpy.init()
    node = Node("daksha_vla_bridge")
    lock = threading.Lock()
    state = {"right": None, "left": None, "right_names": None, "left_names": None, "imgs": {}, "img_hz": [0, 0, 0]}

    def on_right(msg: JointState):
        with lock:
            state["right"] = list(msg.position[:8])
            state["right_names"] = list(msg.name[:8])

    def on_left(msg: JointState):
        with lock:
            state["left"] = list(msg.position[:8])
            state["left_names"] = list(msg.name[:8])

    def on_comp(idx: int):
        def cb(msg: CompressedImage):
            with lock:
                state["imgs"][idx] = ("compressed", bytes(msg.data))
                state["img_hz"][idx] += 1
        return cb

    def on_raw(idx: int):
        def cb(msg: Image):
            with lock:
                state["imgs"][idx] = ("raw", msg.height, msg.width, msg.encoding, bytes(msg.data))
                state["img_hz"][idx] += 1
        return cb

    node.create_subscription(JointState, a.right_joint_topic, on_right, 10)
    node.create_subscription(JointState, a.left_joint_topic, on_left, 10)
    for i, topic in enumerate(a.cam_topics):
        if topic.endswith("/compressed"):
            node.create_subscription(CompressedImage, topic, on_comp(i), qos_profile_sensor_data)
        else:
            node.create_subscription(Image, topic, on_raw(i), qos_profile_sensor_data)

    # Publishers are ONLY created when --real is explicitly passed
    pubs = {}
    if a.real:
        if a.pub_mode == "joint_cmd":
            joint_cmd_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
            )
            pubs["joint_cmd"] = node.create_publisher(JointState, a.cmd_topic, joint_cmd_qos)
        else:
            pubs["right_arm"] = node.create_publisher(JointTrajectory, "/right_arm_mit_controller/joint_trajectory", 10)
            pubs["left_arm"] = node.create_publisher(JointTrajectory, "/left_arm_mit_controller/joint_trajectory", 10)
            pubs["right_grip"] = node.create_publisher(JointTrajectory, "/right_gripper_mit_controller/joint_trajectory", 10)
            pubs["left_grip"] = node.create_publisher(JointTrajectory, "/left_gripper_mit_controller/joint_trajectory", 10)

    spin_t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_t.start()

    if os.path.exists(a.sock):
        os.unlink(a.sock)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.sock)
    srv.listen(1)

    lead = Duration(sec=0, nanosec=int(a.traj_lead_ms * 1e6))
    r_names = [f"right_joint_{i}" for i in range(1, 8)]
    l_names = [f"left_joint_{i}" for i in range(1, 8)]
    all_names = r_names + ["right_gripper_right_joint"] + l_names + ["left_gripper_left_joint"]

    try:
        conn, _ = srv.accept()
        with conn:
            while True:
                req = recv_msg(conn)
                if req is None or req.get("op") == "quit":
                    break
                if req["op"] == "get":
                    with lock:
                        q = (state["right"] + state["left"]) if (state["right"] is not None and state["left"] is not None) else None
                        payload = {
                            "q": q,
                            "imgs": dict(state["imgs"]),
                            "img_counts": list(state["img_hz"]),
                            "has_right": state["right"] is not None,
                            "has_left": state["left"] is not None,
                        }
                    send_msg(conn, payload)
                elif req["op"] == "pub" and a.real:
                    cmd = req["cmd"]
                    if a.pub_mode == "joint_cmd":
                        m = JointState()
                        m.header.stamp = node.get_clock().now().to_msg()
                        m.name = all_names
                        m.position = [float(v) for v in cmd]
                        pubs["joint_cmd"].publish(m)
                    else:
                        for key, jnames, vals in (
                            ("right_arm", r_names, cmd[0:7]),
                            ("left_arm", l_names, cmd[8:15]),
                            ("right_grip", ["right_gripper_right_joint"], [cmd[7]]),
                            ("left_grip", ["left_gripper_left_joint"], [cmd[15]]),
                        ):
                            m = JointTrajectory()
                            m.joint_names = jnames
                            m.points = [JointTrajectoryPoint(positions=[float(v) for v in vals], time_from_start=lead)]
                            pubs[key].publish(m)
                    send_msg(conn, {"ok": True})
                else:
                    send_msg(conn, {"ok": False})
    finally:
        srv.close()
        if os.path.exists(a.sock):
            os.unlink(a.sock)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
