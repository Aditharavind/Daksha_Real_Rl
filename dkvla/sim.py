"""MuJoCo task world for Daksha: robot (fast_policy twin, calibrated to the dataset) + belt + parcel + bin.

  * Joint convention: daksha/calib/joint_map.json (q_mujoco = sign * q_data + offset), fitted on the 268 demos and
    checked against the real chest-camera frames (hand positions good to ~1-3 cm). j5/j6 limits widened.
  * Arms and fingers are kinematic: they follow the arm/gripper response identified on the real robot (the same model
    as the replay world), so both worlds move the robot identically.
  * Grasp rule (the parcel is a soft chips bag; contact-pinching it with a rigid box and 1-3 cm hand-pose error is
    not reliable): a hand grasps the parcel when its gripper closes (closure passes GRASP_ON within GRASP_WINDOW
    ticks of being open) while the parcel's centre is within GRASP_TOL of the point between its finger pads. The held
    parcel moves with the hand (its gripper reading stalls at the bag's thickness, as on the real robot). Handover: the
    other hand takes it with the same rule. When the holding hand opens and the other hand does not hold it, the
    parcel is free: MuJoCo physics (gravity, belt, bin walls) decides where it lands.
  * Per episode the scene comes from the demo: the parcel is a box whose long axis runs from the left grip to the right
    grip at the handover (both hands hold it there, ~14 cm apart), 3 cm longer at each end. It lies on the belt in its
    pick pose (left hand at the grasp) until a hand takes it. The bin is under the right hand's release point. The grasp
    test is the distance from the finger pads to the parcel's surface (GRASP_TOL).
  * Gripper reading (data units): |g| = finger closure in metres (0 open, 0.040 closed); right = +, left = -.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOT_XML = ROOT.parent / "fast_policy/assets/mujoco/daksha_v1.xml"
CALIB = ROOT / "daksha/calib/joint_map.json"

PARCEL_HALF = np.array([0.10, 0.06, 0.03])      # default 20 x 12 x 6 cm; per episode the length comes from the demo
PARCEL_END_MARGIN = 0.03                         # m beyond each grip
PARCEL_HALF_PINCH, PARCEL_HALF_WIDE = 0.015, 0.06
PARCEL_MASS = 0.15
BIN_INNER_HALF = 0.15                            # 30 x 30 cm opening
BIN_WALL_H = 0.14
SUBSTEPS = 10                                    # 1/30 s per control tick, timestep 1/300 s (only the free parcel)
GRASP_ON = 0.012                                 # m closure: the gripper is closing
GRIP_OPEN = 0.010                                # m closure below this = open
GRASP_WINDOW = 15                                # ticks: closing must start from open within this window
GRASP_TOL = 0.025                                # m: pad midpoint to the parcel's surface (0 = inside)
HOLD_STALL = 0.030                               # m: closure reading while holding the bag (demos: 0.027-0.033)
# slip model (thresholds just above every human demo, measured on the demos' kinematics):
FIRM_GRIP = 0.022                                # m closure: the grip is firm from here
SLIP_MOVE = 0.04                                 # m the pad may travel between the grasp and a firm grip (demos p99)
SLIP_CLOSE_V = 0.15                              # m/s pad speed while the fingers close (12 -> 22 mm): 96% of the demo
                                                 # grasps that held stay below; robot run 01_real_cl_15 median 0.18,
                                                 # 1 of 46 grasps held there
SLIP_ACC = 20.0                                  # m/s^2 pad acceleration of the holding hand (26 demos replayed: none slip at 20, 2 at 14)
SLIP = True


def load_calib():
    j = json.loads(CALIB.read_text())
    return np.array(j["sign"], np.float64), np.array(j["offset"], np.float64)


def build_model():
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.option.timestep = 1.0 / (30.0 * SUBSTEPS)
    for g in spec.geoms:                           # the robot is kinematic: no robot contacts at all
        g.contype, g.conaffinity = 0, 0
    for side in ("right", "left"):                 # recorded motion exceeds the URDF limits on j5/j6
        spec.joint(f"{side}_j5").range = [-2.1, 0.1] if side == "right" else [-0.1, 2.1]
        spec.joint(f"{side}_j6").range = [-0.7, 1.65]
    wb = spec.worldbody
    belt = wb.add_body(name="belt", pos=[0.40, 0.25, 0.85])
    belt.add_geom(name="belt_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.18, 0.55, 0.02], rgba=[0.08, 0.08, 0.08, 1],
                  contype=1, conaffinity=1, friction=[0.8, 0.01, 0.001])
    binb = wb.add_body(name="bin", pos=[0.30, -0.70, 0.86])
    s, h, t = BIN_INNER_HALF, BIN_WALL_H, 0.01
    binb.add_geom(name="bin_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s + t, s + t, t], pos=[0, 0, -t],
                  rgba=[0.1, 0.3, 0.8, 1], contype=1, conaffinity=1)
    walls = ((s + t, 0, t, s + t), (-s - t, 0, t, s + t), (0, s + t, s + t, t), (0, -s - t, s + t, t))
    for k, (px, py, sx, sy) in enumerate(walls):
        binb.add_geom(name=f"bin_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, h / 2], pos=[px, py, h / 2],
                      rgba=[0.1, 0.3, 0.8, 1], contype=1, conaffinity=1)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.3, 0.3, 0.3, 1],
                contype=1, conaffinity=1)
    # look of the real scene (visual only): white backdrop behind the belt, lights; chest camera fitted to cam_global
    wb.add_geom(name="backdrop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 2.0, 0.8], pos=[1.05, 0.0, 1.3],
                rgba=[0.93, 0.93, 0.95, 1], contype=0, conaffinity=0)
    for lp in ([0.3, 0.0, 2.2], [0.8, 0.8, 2.0], [0.8, -0.8, 2.0]):
        wb.add_light(pos=lp, dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5])
    xa, ya = np.array([0.0437, -0.9990, 0.0047]), np.array([0.5635, 0.0285, 0.8256])
    za = np.cross(xa, ya)
    qc = np.zeros(4)
    mujoco.mju_mat2Quat(qc, np.stack([xa, ya, za], 1).ravel())
    spec.body("body").add_camera(name="global_fit", pos=[0.159, -0.003, 1.025], quat=qc.tolist(), fovy=83.7)
    p = wb.add_body(name="parcel", pos=[0.4, 0.2, 0.92])
    p.add_freejoint(name="parcel_free")
    p.add_geom(name="parcel_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=PARCEL_HALF.tolist(), mass=PARCEL_MASS,
               rgba=[0.85, 0.55, 0.3, 1], contype=1, conaffinity=1, friction=[1.0, 0.02, 0.002],
               solref=[0.02, 1.0], solimp=[0.6, 0.95, 0.01, 0.5, 2])
    return spec.compile()


class Scene:
    """One world per env."""

    def __init__(self, model=None):
        self.m = model if model is not None else build_model()
        m = self.m
        self.sign, self.off = load_calib()
        jq = lambda n: m.jnt_qposadr[m.joint(n).id]                                   # noqa: E731
        self.q_arm = np.array([jq(f"right_j{i}") for i in range(1, 8)] + [jq(f"left_j{i}") for i in range(1, 8)])
        self.q_fing = {"right": (jq("right_right_finger_j"), jq("right_left_finger_j")),
                       "left": (jq("left_left_finger_j"), jq("left_right_finger_j"))}
        self.parcel_q = jq("parcel_free")
        self.parcel_v = m.jnt_dofadr[m.joint("parcel_free").id]
        self.parcel_body = m.body("parcel").id
        self.belt_geom = m.geom("belt_top").id
        self.belt_body = m.body("belt").id
        self.bin_body = m.body("bin").id
        self.parcel_geom = m.geom("parcel_geom").id
        self.hand_body = {s: m.body(f"{s}_gripper_mount").id for s in ("right", "left")}
        self.pad_geoms = {s: [i for i in range(m.ngeom) if m.geom(i).name.startswith(f"{s}_")
                              and "finger_col" in m.geom(i).name] for s in ("right", "left")}
        assert all(len(v) for v in self.pad_geoms.values()), "finger collision geoms not found"
        self.finger_axis_body = {"left": m.body("left_left_finger").id, "right": m.body("right_right_finger").id}
        self.finger_axis_jnt = {"left": m.joint("left_left_finger_j").id, "right": m.joint("right_right_finger_j").id}
        self.d = mujoco.MjData(m)

    # ---------------------------------------------------------------- helpers
    def to_mj(self, s16):
        a = np.r_[s16[0:7], s16[8:15]]
        return self.sign * a + self.off

    def _set_robot(self, s16):
        d = self.d
        d.qpos[self.q_arm] = self.to_mj(s16)
        for side, g in (("right", abs(s16[7])), ("left", abs(s16[15]))):
            a, b = self.q_fing[side]
            d.qpos[a], d.qpos[b] = g, -g

    def pad_center(self, side):
        return self.d.geom_xpos[self.pad_geoms[side]].mean(0).copy()

    def parcel_pos(self):
        return self.d.qpos[self.parcel_q:self.parcel_q + 3].copy()

    # ---------------------------------------------------------------- scene from a demo
    def _hand(self, side):
        bid = self.hand_body[side]
        return self.d.xpos[bid].copy(), self.d.xmat[bid].reshape(3, 3).copy()

    def layout_from_demo(self, S, f_pick, f_hand, f_release):
        """f_pick: left fingers closed on the parcel; f_hand: both hands hold it; f_release: right opens over the bin."""
        m, d = self.m, self.d
        self._set_robot(S[f_hand])
        mujoco.mj_kinematics(m, d)
        pL, RL = self._hand("left")
        a = RL.T @ (self.pad_center("left") - pL)
        b = RL.T @ (self.pad_center("right") - pL)
        u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        fx = RL.T @ (d.xmat[self.finger_axis_body["left"]].reshape(3, 3) @ m.jnt_axis[self.finger_axis_jnt["left"]])
        y = fx - u * (fx @ u)
        y /= max(np.linalg.norm(y), 1e-6)
        R_h = np.stack([u, y, np.cross(u, y)], 1)            # parcel axes in the left-hand frame
        c_h = (a + b) / 2
        half = np.array([np.linalg.norm(b - a) / 2 + PARCEL_END_MARGIN, PARCEL_HALF_PINCH, PARCEL_HALF_WIDE])
        self._set_robot(S[f_pick])
        mujoco.mj_kinematics(m, d)
        p, R = self._hand("left")
        pos, Rw = p + R @ c_h, R @ R_h
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
        low = float((pos + corners @ Rw.T)[:, 2].min())
        self._set_robot(S[f_release])
        mujoco.mj_kinematics(m, d)
        rel = self.pad_center("right")
        return dict(pos=pos, R=Rw, half=half, belt_top=low, bin_xy=rel[:2], release_z=float(rel[2]))

    def _apply(self):
        """write this episode's parcel size / belt / bin into the (possibly shared) model"""
        m, lay = self.m, self.layout
        g = self.parcel_geom
        m.geom_size[g] = lay["half"]
        m.geom_rbound[g] = float(np.linalg.norm(lay["half"]))
        m.body_pos[self.belt_body] = [lay["pos"][0], lay["pos"][1], lay["belt_top"] - m.geom_size[self.belt_geom][2]]
        m.body_pos[self.bin_body] = [lay["bin_xy"][0], lay["bin_xy"][1], self.bin_floor]

    def reset(self, S0, layout):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self.layout, self.bin_floor = layout, min(layout["belt_top"], layout["release_z"] - 0.25)
        self._apply()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, layout["R"].ravel())
        d.qpos[self.parcel_q:self.parcel_q + 3] = layout["pos"]
        d.qpos[self.parcel_q + 3:self.parcel_q + 7] = quat
        self._set_robot(S0)
        mujoco.mj_forward(m, d)
        self.held, self.rel, self.t = "belt", None, 0   # "belt": waiting on the conveyor (frozen) until grasped
        self.last_open = {"right": 0, "left": 0}
        self.tried = set()
        self.grasp_err = {}
        self.missed = {"right": 0, "left": 0}
        self.max_lift = 0.0
        self.z0 = float(layout["pos"][2])
        self.prev_holder, self.tentative, self.slips = None, None, 0
        self.pad_hist = {"right": [], "left": []}

    def pad_to_parcel(self, side):
        """distance from the hand's pad midpoint to the parcel box (0 inside)"""
        d = self.d
        R = d.xmat[self.parcel_body].reshape(3, 3)
        x = R.T @ (self.pad_center(side) - d.xpos[self.parcel_body])
        out = np.maximum(np.abs(x) - self.m.geom_size[self.parcel_geom], 0.0)
        return float(np.linalg.norm(out))

    # ---------------------------------------------------------------- one control tick
    def step(self, s16_next):
        """s16_next: robot state (data units: arms + gripper closures) at the end of the tick, from the identified
        response. Returns the gripper closures the robot would measure (stalled on the bag while holding)."""
        m, d = self.m, self.d
        self._apply()
        self.t += 1
        self._set_robot(s16_next)
        mujoco.mj_kinematics(m, d)
        clos = {"right": abs(float(s16_next[7])), "left": abs(float(s16_next[15]))}
        for side in ("left", "right"):
            self.pad_hist[side] = (self.pad_hist[side] + [self.pad_center(side).copy()])[-3:]
        for side in ("left", "right"):
            if clos[side] < GRIP_OPEN:
                self.last_open[side] = self.t
                self.tried.discard(side)
                continue
            if self.held == side or side in self.tried:
                continue
            if clos[side] >= GRASP_ON and self.t - self.last_open[side] <= GRASP_WINDOW:
                self.tried.add(side)
                dist = self.pad_to_parcel(side)
                if dist <= GRASP_TOL:
                    self._attach(side)               # also the handover: the other hand takes it
                    self.grasp_err[side] = dist
                else:
                    self.missed[side] += 1
        if self.held in ("left", "right") and clos[self.held] < GRIP_OPEN:
            self.held, self.rel = None, None         # released: physics from here
            self.tentative = None
        if SLIP and self.held in ("left", "right"):
            self._slip(clos)
        if self.held in ("left", "right"):
            self._follow()
        elif self.held == "belt":
            pass                                     # on the conveyor, waiting to be picked
        else:
            for _ in range(SUBSTEPS):
                mujoco.mj_step(m, d)
            self._set_robot(s16_next)
            mujoco.mj_kinematics(m, d)
        self.max_lift = max(self.max_lift, float(self.parcel_pos()[2] - self.z0))
        out = dict(clos)
        if self.held in ("left", "right"):
            out[self.held] = min(out[self.held], HOLD_STALL)
        return out

    def _slip(self, clos):
        side = self.held
        slip = False
        if self.tentative is not None:
            if clos[side] >= FIRM_GRIP:
                self.tentative = None
            elif np.linalg.norm(self.pad_center(side) - self.tentative) > SLIP_MOVE:
                slip = True                          # the hand left before the fingers closed
            elif len(self.pad_hist[side]) >= 2 and \
                    np.linalg.norm(self.pad_hist[side][-1] - self.pad_hist[side][-2]) * 30.0 > SLIP_CLOSE_V:
                slip = True                          # closing on the move: shallow grip
        h = self.pad_hist[side]
        if not slip and self.tentative is None and len(h) == 3:
            slip = np.linalg.norm(h[2] - 2 * h[1] + h[0]) * 900.0 > SLIP_ACC
        if slip:
            self.slips += 1
            other = self.prev_holder
            self.tentative = None
            if other in ("left", "right") and other != side and clos[other] >= FIRM_GRIP:
                self._attach(other, tentative=False)     # the other hand still has it
            else:
                self.held, self.rel = None, None

    def _attach(self, side, tentative=True):
        self.prev_holder = self.held
        self.tentative = self.pad_center(side).copy() if tentative else None
        b = self.hand_body[side]
        p, R = self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()
        q = self.d.qpos[self.parcel_q:self.parcel_q + 7].copy()
        Rp = np.zeros(9)
        mujoco.mju_quat2Mat(Rp, q[3:7])
        self.rel = (R.T @ (q[:3] - p), R.T @ Rp.reshape(3, 3))
        self.held = side
        self._prev_parcel = q[:3].copy()

    def _follow(self):
        b = self.hand_body[self.held]
        p, R = self.d.xpos[b], self.d.xmat[b].reshape(3, 3)
        pos = p + R @ self.rel[0]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ self.rel[1]).ravel())
        d = self.d
        d.qpos[self.parcel_q:self.parcel_q + 3] = pos
        d.qpos[self.parcel_q + 3:self.parcel_q + 7] = quat
        d.qvel[self.parcel_v:self.parcel_v + 3] = (pos - self._prev_parcel) * 30.0   # thrown with the hand's speed
        d.qvel[self.parcel_v + 3:self.parcel_v + 6] = 0.0
        self._prev_parcel = pos.copy()

    # ---------------------------------------------------------------- task state
    def in_bin(self):
        p = self.parcel_pos()
        bx, by = self.layout["bin_xy"]
        return bool(abs(p[0] - bx) < BIN_INNER_HALF and abs(p[1] - by) < BIN_INNER_HALF
                    and p[2] < self.bin_floor + BIN_WALL_H)
