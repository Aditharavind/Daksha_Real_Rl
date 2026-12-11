"""Replay world for RL on Daksha: no physics sim, no URDF. Everything comes from the 268 recorded demos.

Why: the URDF/MuJoCo model doesn't match the real joint convention, so the recordings are the ground truth.

How one env step (one 30 Hz control tick) works:
  * The scene is the recording at demo time tau. The frozen VLA's plan for the frame nearest tau was precomputed
    (scripts/precompute_plans.py: recorded 3 cameras + recorded state, 6 denoising steps, fixed noise).
  * The deploy layer runs exactly as on the robot (inference/infer_daksha.py Controller): async queries with a
    latency of 6-11 ticks, skip of the stale head, cosine crossfade, Gaussian plan smoothing, rate limit + range
    clamp, motor guard (velocity/acceleration with braking), speed governor, optional speed-scale layer.
  * The RL policy (no image) adds a 16-dim residual to the played command and sets the playback rate rho.
  * Arm/gripper dynamics are identified from the demos (scripts/sysid.py), with domain randomisation.
  * Pacing: one parcel per episode: the left arm picks it from the belt, the right arm takes it (both hands for ~1 s),
    the left lets go, the right puts it in the box (on the robot's right). From the left grasp to the right release
    the robot sets the pace (tau advances by the plan progress, so a faster playback finishes sooner). Before the
    left grasp and after the release the conveyor sets the pace (tau advances 1 frame per tick whatever rho is).
  * Success proxy (no contact physics): at every gripper event of the demo (grasp/release, 8 per episode) the arm
    doing it must be within `event_tol_deg` (max over its 7 joints) of the demo pose, and its gripper command must
    switch to the demo's open/closed state within `event_grip_window` frames.

Limits of this world: the VLA's plans are those for the recorded images and recorded state, so they do not react
to the robot's deviation from the demo (rewards keep it close); RTC's prefix guidance is not modelled (the crossfade
is). The VLA was trained on every episode; held-out episodes are held out from the RL only.
"""
from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path

import numpy as np

from .data import ARM, GRIP, Dataset
from .grasp_guard import GraspGuard

H = 40                                   # VLA plan length
D = 16
HZ = 30.0
DEG = 180.0 / np.pi

# deploy-layer constants (same values as inference/infer_daksha.py)
DATA_MIN = np.array([-0.518, -1.052, -1.221, 0.297, 0.011, -0.471, -1.212, -0.002,
                     -0.945, -0.716, -0.703, 0.215, -2.002, -1.539, -0.756, -0.044], np.float32)
DATA_MAX = np.array([1.028, 0.117, 1.100, 1.649, 1.914, 1.503, 0.610, 0.044,
                     0.707, 0.161, 0.859, 1.987, -0.020, 0.578, 1.279, 0.002], np.float32)
MAX_DELTA_30HZ = np.array([0.071, 0.083, 0.110, 0.106, 0.117, 0.106, 0.117, 0.016,
                           0.081, 0.048, 0.083, 0.108, 0.087, 0.108, 0.134, 0.016], np.float32)
DEMO_VMAX = np.array([0.79, 0.90, 1.11, 1.22, 1.27, 1.17, 1.31, 0.85, 0.63, 0.96, 1.18, 1.16, 1.24, 1.37], np.float32)
DEMO_AMAX = np.array([15.7, 17.6, 21.7, 23.9, 25.0, 23.3, 25.7, 16.7, 12.6, 18.9, 23.0, 22.7, 24.3, 26.7], np.float32)
GRIP_EVENT_M = 0.0035
TRACK_LAG_TICKS = (2, 8)
R_ARM, L_ARM = np.arange(0, 7), np.arange(8, 15)
GRIP_OPEN_M = 0.010                      # |gripper| below this = OPEN (the reading is how far the fingers are closed:
                                         # ~0 open, ~0.040 closed empty, ~0.027-0.033 holding the parcel; wrist cams)


@dc.dataclass
class EnvCfg:
    # deploy layer
    replan_every: int = 27
    blend: int = 8
    smooth_sigma: float = 2.5
    rho_max: float = 2.0
    speed_scale: float = 1.0             # robot speed layer (1 = off)
    speed_governor: bool = True
    grasp_guard: bool = False            # dkvla/grasp_guard.py: slow down around grasps, wait for a firm grip, cap
                                         # the carry speed (added after the robot run 01_real_cl_15 dropped parcels)
    event_rho: float = 1.0
    confirm_rho: float = 0.25
    carry_rho: float = 1.5
    latency_ticks: tuple = (6.0, 11.0)   # VLA latency (deploy measured 249-314 ms = 7.5-9.4 ticks)
    # RL action
    residual_arm: float = 0.04           # rad, max residual per arm joint
    residual_grip: float = 0.004         # m
    speed_range: tuple = (0.75, 2.0)
    action_filter_beta: float = 0.25
    lookahead: tuple = (0, 5, 10)
    # domain randomisation (multiplicative ranges around the identified values)
    dr_alpha: tuple = (0.8, 1.2)
    dr_bias: tuple = (0.5, 1.5)
    dr_grip_rate: tuple = (0.7, 1.3)
    obs_noise: float = 0.002             # rad
    # events / success proxy
    event_tol_deg: float = 5.0
    event_grip_window: int = 15
    # rewards
    w_track: float = 0.02                # per demo frame (not per tick: going faster must not make tracking cheaper),
                                         # x mean |q - demo(tau)| [deg] over the 14 arm joints
    w_event_hit: float = 2.0
    w_event_err: float = 0.3             # x max-joint error at the event [deg]
    w_jerk: float = 300.0                # x ||second difference of the arm command||^2 [rad] per TICK (the VLA alone
                                         # pays ~0.015/tick). Per tick on purpose: going faster may not make the arm
                                         # jerkier (smoothness is a main goal on Daksha)
    jerk_per_plan_step: bool = False     # True = divide by rho^4 (Piper S2 style: speed does not count as jerk)
    w_guard: float = 0.05                # tick on which the motor guard had to limit the command
    w_residual: float = 0.05
    w_action_rate: float = 0.02
    w_speed: float = 0.03                # x (rho - 1) in the robot-paced part in free motion; elsewhere only slowing
                                         # below 1x is penalised (x (1 - rho)): arriving late to the conveyor is bad
    w_time: float = 0.01                 # per tick in the robot-paced part
    max_tick_factor: float = 1.5         # truncate at 1.5 x the episode length


class Demos:
    """All demos + precomputed plans in memory."""

    def __init__(self, data_root, plans_dir, episodes):
        ds = Dataset(data_root)
        self.ids = []
        S, A, P, Fr = [], [], [], []
        for e in episodes:
            f = Path(plans_dir) / f"ep{e:03d}.npz"
            if not f.exists():
                continue
            ep = ds.episode(e)
            if ep.glitch().any():
                continue
            z = np.load(f)
            self.ids.append(e)
            S.append(ep.S)
            A.append(ep.A)
            P.append(z["plans"])
            Fr.append(z["frames"])
        assert self.ids, "no episodes with precomputed plans"
        self.n = len(self.ids)
        self.T = np.array([len(s) for s in S])
        Tm, Fm = self.T.max(), max(len(f) for f in Fr)
        self.S = np.zeros((self.n, Tm, D), np.float32)
        self.A = np.zeros((self.n, Tm, D), np.float32)
        self.P = np.zeros((self.n, Fm, H, D), np.float16)
        self.nF = np.array([len(f) for f in Fr])
        self.stride = int(Fr[0][1] - Fr[0][0])
        for i in range(self.n):
            t = self.T[i]
            self.S[i, :t], self.A[i, :t] = S[i], A[i]
            self.S[i, t:], self.A[i, t:] = S[i][-1], A[i][-1]
            self.P[i, :self.nF[i]] = P[i]
            self.P[i, self.nF[i]:] = P[i][-1]
        # gripper events (debounced command transitions) and pacing
        M = 16
        self.ev_f = np.full((self.n, M), 10 ** 6, np.int64)
        self.ev_side = np.zeros((self.n, M), np.int64)       # 0 right, 1 left
        self.ev_open = np.zeros((self.n, M), bool)
        self.n_ev = np.zeros(self.n, np.int64)
        self.robot_paced = np.zeros((self.n, Tm), bool)
        for i in range(self.n):
            ev = []
            for side, g in ((0, 7), (1, 15)):
                for f, v in debounced_events(self.A[i, :self.T[i], g]):
                    ev.append((f, side, v))
            ev.sort()
            ev = ev[:M]
            self.n_ev[i] = len(ev)
            for k, (f, s, v) in enumerate(ev):
                self.ev_f[i, k], self.ev_side[i, k], self.ev_open[i, k] = f, s, v
            # robot-paced: from the left gripper closing on the parcel (pick from the belt) to the right gripper opening
            # after it has closed (release into the box). Before that the parcel's arrival on the belt sets the pace.
            start, r_closed = None, False
            for f, s, v in ev:
                if s == 1 and not v and start is None:
                    start, r_closed = f, False
                elif start is not None and s == 0 and not v:
                    r_closed = True
                elif start is not None and s == 0 and v and r_closed:
                    self.robot_paced[i, start:f + 1] = True
                    start = None
            if start is not None:
                self.robot_paced[i, start:self.T[i]] = True
        allS = np.concatenate(S)
        self.s_mean, self.s_std = allS.mean(0), allS.std(0) + 1e-3
        allA = np.concatenate(A)
        self.a_mean, self.a_std = allA.mean(0), allA.std(0) + 1e-3


def debounced_events(a, thr=GRIP_OPEN_M, minrun=10):
    """gripper command (T,) -> [(frame, is_open)] transitions whose new state lasts >= minrun ticks"""
    c = np.abs(a) < thr
    runs, s = [], 0
    for t in range(1, len(c) + 1):
        if t == len(c) or c[t] != c[s]:
            runs.append((s, t, bool(c[s])))
            s = t
    out, cur = [], runs[0][2]
    for s, t, v in runs:
        if t - s >= minrun and v != cur:
            out.append((s, v))
            cur = v
    return out


def smooth_chunks(x, sigma):
    """(N, H, 16) Gaussian smoothing along time, arm joints only, nearest padding (== infer_daksha.smooth_chunk)"""
    if not sigma or sigma <= 0:
        return x
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = x[:, :, ARM]
    pad = np.concatenate([np.repeat(a[:, :1], r, 1), a, np.repeat(a[:, -1:], r, 1)], 1)
    out = x.copy()
    out[:, :, ARM] = sum(k[i] * pad[:, i:i + x.shape[1]] for i in range(len(k)))
    return out


class ReplayWorld:
    def __init__(self, demos: Demos, n_envs: int, cfg: EnvCfg, sysid: dict, seed=0, dr=True, fixed_episodes=None):
        self.d, self.N, self.c, self.dr = demos, n_envs, cfg, dr
        self.rng = np.random.default_rng(seed)
        self.fixed = fixed_episodes                       # eval: env i plays demo index fixed[i]
        names = sysid["names"]
        self.alpha0 = np.zeros(D, np.float32)
        self.bias0 = np.zeros(D, np.float32)
        self.delay0 = np.zeros(D, np.int64)
        for j in ARM:
            p = sysid["arm"][names[j]]
            self.alpha0[j], self.bias0[j], self.delay0[j] = p["alpha"], p["bias"], p["delay"]
        self.g_alpha0 = np.array([sysid["grip"][names[g]]["alpha"] for g in GRIP], np.float32)
        self.g_rate0 = np.array([sysid["grip"][names[g]]["rate"] for g in GRIP], np.float32)
        self.g_lo = np.array([sysid["grip"][names[g]]["lo"] for g in GRIP], np.float32)
        self.g_hi = np.array([sysid["grip"][names[g]]["hi"] for g in GRIP], np.float32)
        self.lo, self.hi = DATA_MIN - 0.10, DATA_MAX + 0.10
        self.lo[GRIP], self.hi[GRIP] = [0.0, -0.044], [0.044, 0.0]
        self.max_delta = MAX_DELTA_30HZ.copy()
        self.K, self.blend = cfg.replan_every, cfg.blend
        self.res_scale = np.full(D, cfg.residual_arm, np.float32)
        self.res_scale[GRIP] = cfg.residual_grip
        self.act_dim = D + 1
        self.hist_len = TRACK_LAG_TICKS[1] + 1
        N = n_envs
        z = lambda *s, dt=np.float32: np.zeros((N, *s), dt)   # noqa: E731
        self.ep, self.t, self.tau = z(dt=np.int64), z(dt=np.int64), z(dt=np.float64)
        self.q, self.cmd, self.last_cmd, self.prev_cmd = z(D), z(D), z(D), z(D)
        self.cmd_buf = z(3, D)                            # last 3 commands sent (for the arm delay)
        self.gv, self.gq = z(14), z(14)                   # motor guard state
        self.chunk, self.old = z(H, D), z(H, D)
        self.ptr, self.old_ptr, self.prog = z(dt=np.float64), z(dt=np.float64), z(dt=np.float64)
        self.blend_left, self.since = z(dt=np.int64), z(dt=np.int64)
        self.pending, self.p_arrive, self.p_frame = z(dt=bool), z(dt=np.int64), z(dt=np.int64)
        self.p_prog, self.p_t = z(dt=np.float64), z(dt=np.int64)
        self.lat, self.last_rho, self.cur_scale, self.gov_cap = z(), z(), z(), z()
        self.cmd_hist = z(self.hist_len, D)
        self.n_hist = z(dt=np.int64)
        self.alpha, self.bias, self.delay = z(D), z(D), z(D, dt=np.int64)
        self.g_alpha, self.g_rate = z(2), z(2)
        self.filt, self.prev_a = z(self.act_dim), z(self.act_dim)
        self.k_pose, self.k_grip = z(dt=np.int64), z(dt=np.int64)
        self.ev_err = z(16)
        self.ev_hit = z(16, dt=bool)
        self.grip_seen = z(16, dt=bool)
        # per-episode accumulators (for eval / logging)
        self.acc = {k: z(dt=np.float64) for k in ("track", "jerk", "guard", "rho", "paced_ticks", "paced_frames",
                                                    "starved", "acc_max", "vel_max", "ret", "jerk_sq")}
        self.gguard = GraspGuard(N, H, rho_hi=cfg.rho_max, event_rho=cfg.event_rho, confirm_rho=cfg.confirm_rho,
                                 carry_rho=cfg.carry_rho) if cfg.grasp_guard else None
        self.reset(np.arange(N))

    # ------------------------------------------------------------------ reset
    def reset(self, ids):
        ids = np.asarray(ids)
        if len(ids) == 0:
            return
        n, c, r = len(ids), self.c, self.rng
        self.ep[ids] = self.fixed[ids] if self.fixed is not None else r.integers(0, self.d.n, n)
        e = self.ep[ids]
        self.t[ids] = 0
        self.tau[ids] = 0.0
        q0 = self.d.S[e, 0]
        self.q[ids] = q0
        self.cmd[ids] = self.last_cmd[ids] = self.prev_cmd[ids] = np.clip(q0, self.lo, self.hi)
        self.cmd_buf[ids] = self.cmd[ids][:, None]
        self.gq[ids], self.gv[ids] = self.cmd[ids][:, ARM], 0.0
        # domain randomisation
        u = (lambda lohi, *s: r.uniform(lohi[0], lohi[1], (n, *s)).astype(np.float32)) if self.dr else \
            (lambda lohi, *s: np.ones((n, *s), np.float32))
        self.alpha[ids] = self.alpha0 * u(c.dr_alpha, D)
        self.bias[ids] = self.bias0 * u(c.dr_bias, D)
        self.delay[ids] = self.delay0 + (r.integers(0, 2, (n, D)) if self.dr else 0)
        self.g_alpha[ids] = np.minimum(self.g_alpha0 * u(c.dr_alpha, 2), 1.0)
        self.g_rate[ids] = self.g_rate0 * u(c.dr_grip_rate, 2)
        self.lat[ids] = r.uniform(*c.latency_ticks, n) if self.dr else np.mean(c.latency_ticks)
        # deploy layer: the first plan is ready before the arm starts
        self.chunk[ids] = smooth_chunks(self.d.P[e, 0].astype(np.float32), c.smooth_sigma)
        self.ptr[ids] = self.old_ptr[ids] = self.prog[ids] = 0.0
        self.blend_left[ids] = self.since[ids] = 0
        self.pending[ids] = False
        self.last_rho[ids] = self.cur_scale[ids] = self.gov_cap[ids] = 1.0
        if self.gguard is not None:
            self.gguard.reset(ids)
        self.n_hist[ids] = 0
        self.filt[ids] = self.prev_a[ids] = 0.0
        self.k_pose[ids] = self.k_grip[ids] = 0
        self.ev_err[ids] = 0.0
        self.ev_hit[ids] = False
        self.grip_seen[ids] = False
        for v in self.acc.values():
            v[ids] = 0.0

    # ------------------------------------------------------------------ helpers
    def _at(self, chunk, p):
        p = np.clip(p, 0, H - 1)
        lo = np.floor(p).astype(np.int64)
        hi = np.minimum(lo + 1, H - 1)
        w = (p - lo)[:, None].astype(np.float32)
        i = np.arange(len(p))
        return (1 - w) * chunk[i, lo] + w * chunk[i, hi]

    def base(self, off=0.0):
        return self._at(self.chunk, self.ptr + off)

    def demo_at(self, tau):
        e = self.ep
        lo = np.minimum(np.floor(tau).astype(np.int64), self.d.T[e] - 1)
        hi = np.minimum(lo + 1, self.d.T[e] - 1)
        w = (tau - lo)[:, None].astype(np.float32)
        return (1 - w) * self.d.S[e, lo] + w * self.d.S[e, hi]

    def obs_state(self):
        s = self.q.copy()
        if self.dr and self.c.obs_noise > 0:
            s[:, ARM] += self.rng.normal(0, self.c.obs_noise, (self.N, 14)).astype(np.float32)
        return s

    def free_motion(self):
        i0 = np.floor(self.ptr).astype(np.int64)
        idx = np.minimum(i0[:, None] + np.arange(13)[None], H - 1)
        win = self.chunk[np.arange(self.N)[:, None], idx][:, :, GRIP]
        return np.abs(win - win[:, :1]).max((1, 2)) <= GRIP_EVENT_M

    # ------------------------------------------------------------------ observations
    def actor_obs(self):
        d, c = self.d, self.c
        st = self.obs_state()
        s = (st - d.s_mean) / d.s_std
        looks = [(self.base(o) - d.a_mean) / d.a_std for o in c.lookahead]
        rel = [(self.base(o) - st) / d.a_std for o in c.lookahead[1:]]
        misc = np.stack([self.ptr / H, np.minimum(self.since, self.K) / self.K, (~self.free_motion()).astype(np.float32)], 1)
        return np.concatenate([s, *looks, *rel, misc, self.prev_a, self.filt], 1).astype(np.float32)

    def priv_obs(self):
        d = self.d
        e = self.ep
        tgt = self.demo_at(self.tau)
        k = np.minimum(self.k_pose, 15)
        nf = d.ev_f[e, k]
        to_ev = np.where(self.k_pose < d.n_ev[e], np.minimum(nf - self.tau, 300) / 100.0, 3.0)
        paced = d.robot_paced[e, np.minimum(self.tau.astype(np.int64), d.T[e] - 1)]
        return np.concatenate([(tgt - self.q) / d.a_std, (tgt - d.s_mean) / d.s_std,
                               np.stack([self.tau / d.T[e], to_ev, paced, self.k_pose / 8.0, self.lat / 10.0,
                                         self.last_rho], 1),
                               self.alpha[:, ARM] / np.maximum(self.alpha0[ARM], 1e-6) - 1.0], 1).astype(np.float32)

    # ------------------------------------------------------------------ deploy layer
    def _replan(self):
        c, d = self.c, self.d
        arrived = self.pending & (self.t >= self.p_arrive)
        if arrived.any():
            i = np.where(arrived)[0]
            new = smooth_chunks(d.P[self.ep[i], self.p_frame[i]].astype(np.float32), c.smooth_sigma)
            if self.blend > 0:
                self.old[i], self.old_ptr[i], self.blend_left[i] = self.chunk[i], self.ptr[i], self.blend
            self.chunk[i] = new
            self.ptr[i] = np.minimum(self.prog[i] - self.p_prog[i], H - 1)
            self.since[i] = self.t[i] - self.p_t[i]
            self.pending[i] = False
        lead = self.lat * np.maximum(self.last_rho, 1.0)
        need = ~self.pending & (self.ptr >= np.minimum(self.K, H - 1 - lead - 2))
        if need.any():
            i = np.where(need)[0]
            e = self.ep[i]
            self.p_frame[i] = np.minimum(np.round(self.tau[i] / d.stride).astype(np.int64), d.nF[e] - 1)
            self.p_prog[i], self.p_t[i] = self.prog[i], self.t[i]
            self.p_arrive[i] = self.t[i] + np.ceil(self.lat[i]).astype(np.int64)
            self.pending[i] = True

    def _govern(self, rho, state):
        N = self.N
        caps = np.full(N, (H - 3) / (2.0 * np.maximum(1.0, self.lat)))
        i0 = np.floor(self.ptr).astype(np.int64)
        idx = np.minimum(i0[:, None] + np.arange(5)[None], H - 1)
        w = self.chunk[np.arange(N)[:, None], idx][:, :, ARM]
        n_valid = np.minimum(H - i0, 5)
        v = np.abs(np.diff(w, axis=1)).max(1) * HZ
        caps = np.where(n_valid >= 2, np.minimum(caps, np.min(DEMO_VMAX / np.maximum(v, 1e-6), 1)), caps)
        acc = np.abs(np.diff(w, 2, axis=1)).max(1) * HZ ** 2
        caps = np.where(n_valid >= 3, np.minimum(caps, np.min(np.sqrt(DEMO_AMAX / np.maximum(acc, 1e-6)), 1)), caps)
        k0, k1 = TRACK_LAG_TICKS
        # cmd_hist[:, -k] = command sent k ticks ago
        errs = np.abs(self.cmd_hist[:, :, ARM] - state[:, None, ARM]).max(2)           # (N, hist_len)
        ks = np.arange(k0, k1 + 1)
        e_lag = np.full(N, np.inf)
        for k in ks:
            ok = self.n_hist >= k
            e_lag = np.where(ok, np.minimum(e_lag, errs[:, -k]), e_lag)
        e_last = np.where(self.n_hist > 0, errs[:, -1], 0.0)
        e = np.where(self.n_hist >= k0, e_lag, e_last)
        caps = np.minimum(caps, 1.0 + 9.0 * np.clip((0.10 - e) / 0.05, 0.0, 1.0))
        cap = np.maximum(1.0, caps)
        self.gov_cap = np.where(cap < self.gov_cap, cap, self.gov_cap + 0.15 * (cap - self.gov_cap))
        return np.minimum(rho, self.gov_cap)

    def speed(self, x):
        lo, hi = self.c.speed_range
        x = np.clip(x, -1, 1)
        return np.where(x > 0, 1 + x * (hi - 1), 1 + x * (1 - lo))

    # ------------------------------------------------------------------ step
    def step(self, a):
        c, d, N = self.c, self.d, self.N
        idx = np.arange(N)
        e = self.ep
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        self.filt += c.action_filter_beta * (a - self.filt)
        state = self.q.copy()
        self._replan()
        # ---- playback rate
        rho = self.speed(self.filt[:, D])
        if c.speed_scale != 1.0:
            target = np.where(self.free_motion(), c.speed_scale, 1.0) if c.speed_scale > 1.0 else np.full(N, c.speed_scale)
            self.cur_scale += 0.15 * (target - self.cur_scale)
            rho = rho * self.cur_scale
        rho = np.minimum(rho, c.rho_max)
        if self.gguard is not None:
            rho = np.minimum(rho, self.gguard.step(self.chunk, self.ptr, state))
        if c.speed_governor:
            rho = self._govern(rho, state)
        # ---- base command (crossfade) + residual
        b = self.base(0)
        m = self.blend_left > 0
        if m.any():
            s = 1.0 - self.blend_left[m] / (self.blend + 1)
            w = (0.5 - 0.5 * np.cos(np.pi * s))[:, None].astype(np.float32)
            b[m] = w * b[m] + (1 - w) * self._at(self.old[m], self.old_ptr[m])
            self.old_ptr[m] += rho[m]
            self.blend_left[m] -= 1
        starved = self.ptr >= H - 1 - 1e-6
        adv = np.minimum(rho, H - 1 - self.ptr)
        self.ptr += adv
        self.prog += adv
        self.since += 1
        self.last_rho = rho
        raw = b + self.filt[:, :D] * self.res_scale
        # ---- safety: rate limit + range clamp
        dlt = np.clip(raw - self.last_cmd, -self.max_delta, self.max_delta)
        cmd = np.clip(self.last_cmd + dlt, self.lo, self.hi)
        # ---- motor guard (arm joints)
        err = cmd[:, ARM] - self.gq
        v_brake = np.sqrt(2 * DEMO_AMAX * np.abs(err))
        vlim = np.minimum(DEMO_VMAX, v_brake)
        v_des = np.clip(err * HZ, -vlim, vlim)
        v = np.clip(v_des, self.gv - DEMO_AMAX / HZ, self.gv + DEMO_AMAX / HZ)
        guard_hit = np.any(np.abs(v - err * HZ) > 1e-6, 1)
        gq = self.gq + v / HZ
        gc = np.clip(gq, self.lo[ARM], self.hi[ARM])
        hit = gc != gq
        v = np.where(hit, 0.0, v)
        self.gq, self.gv = gc, v
        cmd[:, ARM] = gc
        self.prev_cmd = self.cmd.copy()
        jerk_vec = cmd[:, ARM] - 2 * self.cmd[:, ARM] + self.cmd_buf[:, -2, ARM]
        self.cmd = cmd
        self.last_cmd = cmd.copy()
        self.cmd_buf = np.concatenate([self.cmd_buf[:, 1:], cmd[:, None]], 1)
        self.cmd_hist = np.concatenate([self.cmd_hist[:, 1:], cmd[:, None]], 1)
        self.n_hist = np.minimum(self.n_hist + 1, self.hist_len)
        # ---- dynamics
        q = self.q
        dl = np.minimum(self.delay, 2)
        a_del = self.cmd_buf[idx[:, None], 2 - dl, np.arange(D)[None]]
        qn = q + self.alpha * (a_del - q) + self.bias
        gi = np.arange(2)
        g_err = a_del[:, GRIP] - q[:, GRIP]
        qn[:, GRIP] = np.clip(q[:, GRIP] + np.clip(self.g_alpha * g_err, -self.g_rate, self.g_rate), self.g_lo, self.g_hi)
        self.q = qn.astype(np.float32)
        r_task = self._task_step()               # hook: physical task (dkvla/sim_world.py); 0 in the replay world
        # ---- demo time
        T = d.T[e]
        paced = d.robot_paced[e, np.minimum(self.tau.astype(np.int64), T - 1)]
        tau_old = self.tau.copy()
        self.tau = self.tau + np.where(paced, adv, 1.0)
        self.t += 1
        # ---- rewards
        tgt = self.demo_at(self.tau)
        track = np.abs(self.q[:, ARM] - tgt[:, ARM]).mean(1) * DEG
        jerk = (jerk_vec ** 2).sum(1)
        if c.jerk_per_plan_step:
            jerk = jerk / np.maximum(rho, 1.0) ** 4
        r = -c.w_track * track * (self.tau - tau_old) - c.w_jerk * jerk - c.w_guard * guard_hit
        r -= c.w_residual * (self.filt[:, :D] ** 2).mean(1) + c.w_action_rate * ((a - self.prev_a) ** 2).mean(1)
        fm = self.free_motion()
        r += np.where(paced & fm, c.w_speed * (rho - 1.0), -c.w_speed * np.maximum(1.0 - rho, 0.0))
        r -= np.where(paced, c.w_time, 0.0)
        # events: pose check when tau crosses the event frame, gripper check within the window after it
        ev_bonus = np.zeros(N)
        for _ in range(2):                      # at most 2 crossings per tick
            k = self.k_pose
            has = k < d.n_ev[e]
            kk = np.minimum(k, 15)
            f = d.ev_f[e, kk]
            cross = has & (self.tau >= f)
            if not cross.any():
                break
            i = np.where(cross)[0]
            side = d.ev_side[e[i], kk[i]]
            j = np.where(side[:, None] == 0, R_ARM[None], L_ARM[None])
            tgt_ev = d.S[e[i], f[i]]
            er = np.abs(self.q[i[:, None], j] - tgt_ev[np.arange(len(i))[:, None], j]).max(1) * DEG
            self.ev_err[i, kk[i]] = er
            self.k_pose[i] += 1
        # gripper state seen in the window after the event
        for k_off in range(3):
            kk = np.minimum(self.k_grip + k_off, 15)
            valid = (self.k_grip + k_off < self.k_pose)
            f = d.ev_f[e, kk]
            side = d.ev_side[e, kk]
            g = np.where(side == 0, self.cmd[:, 7], self.cmd[:, 15])
            is_open = np.abs(g) < GRIP_OPEN_M
            in_win = self.tau <= f + c.event_grip_window
            ok = valid & in_win & (is_open == d.ev_open[e, kk])
            self.grip_seen[idx[ok], kk[ok]] = True
        while True:                              # finalise events whose window has passed
            k = self.k_grip
            kk = np.minimum(k, 15)
            fin = (k < self.k_pose) & (self.tau > d.ev_f[e, kk] + c.event_grip_window)
            if not fin.any():
                break
            i = np.where(fin)[0]
            hit = self.grip_seen[i, kk[i]] & (self.ev_err[i, kk[i]] <= c.event_tol_deg)
            self.ev_hit[i, kk[i]] = hit
            ev_bonus[i] += c.w_event_hit * hit - c.w_event_err * self.ev_err[i, kk[i]]
            self.k_grip[i] += 1
        r += ev_bonus + r_task
        # ---- bookkeeping
        A = self.acc
        A["track"] += track
        A["jerk"] += np.abs(jerk_vec).mean(1) * DEG
        A["jerk_sq"] += (jerk_vec ** 2).sum(1)
        self.last_jerk_sq = (jerk_vec ** 2).sum(1)
        A["guard"] += guard_hit
        A["rho"] += rho
        A["paced_ticks"] += paced
        A["paced_frames"] += np.where(paced, self.tau - tau_old, 0.0)
        A["starved"] += starved
        vel = np.abs(cmd[:, ARM] - self.prev_cmd[:, ARM]).max(1) * HZ
        A["vel_max"] = np.maximum(A["vel_max"], vel)
        A["acc_max"] = np.maximum(A["acc_max"], np.abs(jerk_vec).max(1) * HZ * HZ)
        A["ret"] += r
        self.prev_a = a
        done = (self.tau >= T - 2) | (self.t >= c.max_tick_factor * T)
        info = {}
        if done.any():
            i = np.where(done)[0]
            # events never reached (truncated) count as misses
            n_ev = d.n_ev[e[i]]
            hits = np.array([self.ev_hit[j, :n].sum() for j, n in zip(i, n_ev)])
            info = dict(ids=i, episode=np.array(d.ids)[e[i]], ticks=self.t[i].copy(), T=T[i].copy(),
                        n_events=n_ev, events_hit=hits, success=(hits == n_ev),
                        event_err=np.array([self.ev_err[j, :n].mean() if n else 0.0 for j, n in zip(i, n_ev)]),
                        **{k: (v[i] / np.maximum(self.t[i], 1) if k in ("track", "jerk", "guard", "rho", "starved", "jerk_sq")
                               else v[i].copy()) for k, v in A.items()})
            info.update(self._task_info(i))
        return r.astype(np.float32), done, info

    # hooks for a physical task layer (dkvla/sim_world.py)
    def _task_step(self):
        return 0.0

    def _task_info(self, ids):
        return {}
