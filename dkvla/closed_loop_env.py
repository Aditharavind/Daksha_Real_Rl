"""Piper-style closed-loop MuJoCo RL environment for Daksha.

Unlike ReplayWorld / SimWorld (which play back precomputed open-loop VLA plans from recorded videos),
ClosedLoopWorld renders the 3 calibrated MuJoCo cameras live from the simulated robot state whenever
an env needs a new plan, and queries the frozen co-finetuned SmolVLA in batches on the GPU.

Actor observations (actor_obs) and deploy-layer control (smoothing, crossfade, safety clamp, motor guard,
speed governor) match dkvla/replay_env.py and inference/infer_daksha.py bit-for-bit, so checkpoints
trained here pass tests/test_rl_parity.py and drop straight into infer_daksha.py.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from .data import ARM, CAMS, Dataset, GRIP
from .replay_env import (
    D,
    DATA_MAX,
    DATA_MIN,
    DEG,
    DEMO_AMAX,
    DEMO_VMAX,
    EnvCfg,
    GRIP_EVENT_M,
    H,
    HZ,
    MAX_DELTA_30HZ,
    TRACK_LAG_TICKS,
    smooth_chunks,
)
from .grasp_guard import GraspGuard

CAM_MAP = {
    "cam_global": "global_fit",
    "cam_gripper_left": "left_wrist_rgb",
    "cam_gripper_right": "right_wrist_rgb",
}
HELD_CODE = {"belt": 0, "left": 1, "right": 2, None: 3}
HELD_OUT = set(range(0, 268, 10))


def _worker(conn):
    os.environ["MUJOCO_GL"] = "egl"
    import mujoco
    from dkvla import sim as _sim
    from dkvla.sim import GRASP_ON, GRASP_TOL, GRASP_WINDOW, GRIP_OPEN, HOLD_STALL, SUBSTEPS, Scene, build_model

    class ClosedLoopScene(Scene):
        """Scene with off-white finger visuals (matching generate_sim_demos.py) and no left steal-back after handover."""

        def __init__(self, model):
            super().__init__(model)
            self.ever_handed = False

        def reset(self, S0, layout):
            super().reset(S0, layout)
            self.ever_handed = False

        def step(self, s16_next):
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
                # Prevent left arm from stealing the parcel back from the right arm after handover
                if side == "left" and (self.held == "right" or self.ever_handed):
                    continue
                if clos[side] >= GRASP_ON and self.t - self.last_open[side] <= GRASP_WINDOW:
                    self.tried.add(side)
                    dist = self.pad_to_parcel(side)
                    if dist <= GRASP_TOL:
                        self._attach(side)
                        self.grasp_err[side] = dist
                        if side == "right":
                            self.ever_handed = True
                    else:
                        self.missed[side] += 1
            if self.held in ("left", "right") and clos[self.held] < GRIP_OPEN:
                self.held, self.rel = None, None
                self.tentative = None
            if _sim.SLIP and self.held in ("left", "right"):
                self._slip(clos)                      # dkvla/sim.py slip model
            if self.held in ("left", "right"):
                self._follow()
            elif self.held == "belt":
                pass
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

        def phys_vec(self):
            p = self.parcel_pos()
            v = self.d.qvel[self.parcel_v:self.parcel_v + 3]
            pl = self.pad_center("left") - p
            pr = self.pad_center("right") - p
            bx, by = self.layout["bin_xy"]
            pb = np.array([bx, by, self.bin_floor + 0.08], np.float64) - p
            dl = float(np.linalg.norm(pl))
            dr = float(np.linalg.norm(pr))
            db = float(np.linalg.norm(pb[:2]))
            return np.concatenate([p, v, pl, pr, pb, [dl, dr, db, self.max_lift]]).astype(np.float32)

    model = build_model()
    for g in range(model.ngeom):
        if "finger_vis" in model.geom(g).name:
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [0.88, 0.87, 0.84, 1.0]
    ren = mujoco.Renderer(model, 480, 640)
    scenes: dict[int, ClosedLoopScene] = {}

    def render_one(sc):
        mujoco.mj_camlight(sc.m, sc.d)
        imgs = []
        for c in CAMS:
            ren.update_scene(sc.d, CAM_MAP[c])
            imgs.append(ren.render().copy())
        return imgs

    while True:
        msg = conn.recv()
        kind = msg[0]
        if kind == "reset":
            phys_out = {}
            imgs_out = {}
            for j, S0, lay, want_img in msg[1]:
                sc = scenes.get(j) or ClosedLoopScene(model)
                sc.reset(S0, lay)
                scenes[j] = sc
                phys_out[j] = sc.phys_vec()
                if want_img:
                    imgs_out[j] = render_one(sc)
            conn.send((phys_out, imgs_out))
        elif kind == "step":
            ids, q = msg[1], msg[2]
            out = np.zeros((len(ids), 7), np.float64)
            phys = np.zeros((len(ids), 19), np.float32)
            for k, j in enumerate(ids):
                sc = scenes[j]
                before = set(sc.grasp_err)
                clos = sc.step(q[k])
                new = set(sc.grasp_err) - before
                out[k] = [
                    clos["right"],
                    clos["left"],
                    HELD_CODE[sc.held],
                    "left" in new,
                    "right" in new,
                    sc.in_bin(),
                    sc.parcel_pos()[2],
                ]
                phys[k] = sc.phys_vec()
            conn.send((out, phys))
        elif kind == "render":
            imgs_out = {j: render_one(scenes[j]) for j in msg[1]}
            conn.send(imgs_out)
        elif kind == "close":
            return


class ClosedLoopScenes:
    """Episode initial states, MuJoCo layouts, tasks, and normalisation stats (no precomputed plans needed)."""

    def __init__(self, data_root: str | Path, episodes: list[int], norm_episodes: list[int] | None = None):
        from .sim import Scene
        from .sim_world import demo_task_frames

        ds = Dataset(data_root)
        sc = Scene()
        lag = 10
        self.ids, self.S0, self.T, self.tasks, self.layouts = [], [], [], [], []
        for e in episodes:
            ep = ds.episode(e)
            if ep.glitch().any():
                continue
            fr = demo_task_frames(ep.A)
            if fr is None:
                continue
            S = ep.S
            lay = sc.layout_from_demo(S, min(fr[0] + lag, len(S) - 1), min(fr[1] + lag, len(S) - 1), fr[2])
            self.ids.append(e)
            self.S0.append(S[0].astype(np.float32))
            self.T.append(len(S))
            self.tasks.append(ep.task)
            self.layouts.append(lay)
        self.n = len(self.ids)
        self.S0 = np.stack(self.S0)
        self.T = np.array(self.T, np.int64)
        # Normalisation stats matching dkvla.replay_env.Demos
        n_eps = norm_episodes if norm_episodes is not None else self.ids
        S_all, A_all = [], []
        for e in n_eps:
            ep = ds.episode(e)
            if ep.glitch().any():
                continue
            S_all.append(ep.S)
            A_all.append(ep.A)
        S_cat, A_cat = np.concatenate(S_all, 0), np.concatenate(A_all, 0)
        self.s_mean = S_cat.mean(0).astype(np.float32)
        self.s_std = np.maximum(S_cat.std(0), 1e-4).astype(np.float32)
        self.a_mean = A_cat.mean(0).astype(np.float32)
        self.a_std = np.maximum(A_cat.std(0), 1e-4).astype(np.float32)


class ClosedLoopWorld:
    """Vectorised closed-loop MuJoCo + FrozenSmolVLA environment with exact infer_daksha deploy-layer parity."""

    def __init__(
        self,
        scenes: ClosedLoopScenes,
        vla,
        n_envs: int,
        cfg: EnvCfg,
        sysid: dict,
        workers: int = 16,
        seed: int = 0,
        dr: bool = True,
        fixed_episodes: np.ndarray | None = None,
        max_steps: int = 1100,
        w_pick: float = 2.0,
        w_handover: float = 3.0,
        w_bin: float = 8.0,
        w_bin_speed: float = 4.0,
        w_drop: float = 2.0,
        w_shape: float = 0.5,
    ):
        self.sc_data, self.vla, self.N, self.c, self.dr = scenes, vla, n_envs, cfg, dr
        self.rng = np.random.default_rng(seed)
        self.fixed = fixed_episodes
        self.max_steps = max_steps
        self.rw = dict(
            pick=w_pick, handover=w_handover, bin=w_bin, bin_speed=w_bin_speed, drop=w_drop, shape=w_shape
        )

        # System ID parameters (same as ReplayWorld)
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

        # Spawn EGL MuJoCo workers
        self.n_workers = min(workers, n_envs)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(self.n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b,), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.slices = np.array_split(np.arange(n_envs), self.n_workers)
        self.owner = np.zeros(n_envs, np.int64)
        for w, sl in enumerate(self.slices):
            self.owner[sl] = w

        N = n_envs
        z = lambda *s, dt=np.float32: np.zeros((N, *s), dt)  # noqa: E731
        self.ep, self.t = z(dt=np.int64), z(dt=np.int64)
        self.q, self.cmd, self.last_cmd, self.prev_cmd = z(D), z(D), z(D), z(D)
        self.cmd_buf = z(5, D)
        self.gv, self.gq = z(14), z(14)
        self.chunk, self.old, self.p_chunk = z(H, D), z(H, D), z(H, D)
        self.ptr, self.old_ptr, self.prog = z(dt=np.float64), z(dt=np.float64), z(dt=np.float64)
        self.blend_left, self.since = z(dt=np.int64), z(dt=np.int64)
        self.pending, self.p_arrive = z(dt=bool), z(dt=np.int64)
        self.p_prog, self.p_t = z(dt=np.float64), z(dt=np.int64)
        self.lat, self.last_rho, self.cur_scale, self.gov_cap = z(), z(), z(), z()
        self.cmd_hist = z(self.hist_len, D)
        self.n_hist = z(dt=np.int64)
        self.alpha, self.bias, self.delay = z(D), z(D), z(D, dt=np.int64)
        self.g_alpha, self.g_rate = z(2), z(2)
        self.filt, self.prev_a = z(self.act_dim), z(self.act_dim)

        self.phys, self.prev_phys = z(19), z(19)
        self.picked, self.handed, self.binned, self.dropped = z(dt=bool), z(dt=bool), z(dt=bool), z(dt=bool)
        self.held, self.free_ticks = z(dt=np.int64), z(dt=np.int64)
        self.last_jerk_sq = z(dt=np.float64)
        self.vla_calls = 0
        self.acc = {k: z(dt=np.float64) for k in ("jerk", "jerk_sq", "guard", "rho", "starved", "acc_max", "vel_max", "ret")}
        self.gguard = GraspGuard(N, H, rho_hi=cfg.rho_max, event_rho=cfg.event_rho, confirm_rho=cfg.confirm_rho,
                                 carry_rho=cfg.carry_rho) if cfg.grasp_guard else None
        self.reset(np.arange(N))

    def close(self):
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def _query_vla(self, ids, imgs_by_id):
        ids = list(ids)
        if not ids:
            return None
        states = self.q[ids].astype(np.float32)
        imgs = {c: np.stack([imgs_by_id[int(i)][ci] for i in ids], 0) for ci, c in enumerate(CAMS)}
        tasks = [self.sc_data.tasks[int(self.ep[i])] for i in ids]
        self.vla_calls += len(ids)
        plans = self.vla(states, imgs, tasks).astype(np.float32)
        return smooth_chunks(plans, self.c.smooth_sigma)

    def reset(self, ids):
        ids = np.asarray(ids, np.int64)
        if len(ids) == 0:
            return
        n, c, r = len(ids), self.c, self.rng
        self.ep[ids] = self.fixed[ids] if self.fixed is not None else r.integers(0, self.sc_data.n, n)
        e = self.ep[ids]
        self.t[ids] = 0
        q0 = self.sc_data.S0[e]
        self.q[ids] = q0
        self.cmd[ids] = self.last_cmd[ids] = self.prev_cmd[ids] = np.clip(q0, self.lo, self.hi)
        self.cmd_buf[ids] = self.cmd[ids][:, None]
        self.gq[ids], self.gv[ids] = self.cmd[ids][:, ARM], 0.0

        # Domain randomisation
        u = (
            (lambda lohi, *s: r.uniform(lohi[0], lohi[1], (n, *s)).astype(np.float32))
            if self.dr
            else (lambda lohi, *s: np.ones((n, *s), np.float32))
        )
        self.alpha[ids] = self.alpha0 * u(c.dr_alpha, D)
        self.bias[ids] = self.bias0 * u(c.dr_bias, D)
        self.delay[ids] = self.delay0 + (r.integers(0, 2, (n, D)) if self.dr else 0)
        self.g_alpha[ids] = np.minimum(self.g_alpha0 * u(c.dr_alpha, 2), 1.0)
        self.g_rate[ids] = self.g_rate0 * u(c.dr_grip_rate, 2)
        self.lat[ids] = r.uniform(*c.latency_ticks, n) if self.dr else float(np.mean(c.latency_ticks))

        # Reset MuJoCo workers and render initial 3 cameras
        jobs = [[] for _ in range(self.n_workers)]
        for i in ids:
            jobs[self.owner[i]].append((int(i), self.q[i].astype(np.float64).copy(), self.sc_data.layouts[int(self.ep[i])], True))
        for w, job in enumerate(jobs):
            if job:
                self.conns[w].send(("reset", job))
        imgs_by_id = {}
        for w, job in enumerate(jobs):
            if job:
                phys_out, imgs_out = self.conns[w].recv()
                for j, pv in phys_out.items():
                    self.phys[j] = pv
                    self.prev_phys[j] = pv
                imgs_by_id.update(imgs_out)

        # First VLA plan is ready before the arm starts
        self.chunk[ids] = self._query_vla(ids, imgs_by_id)
        self.ptr[ids] = self.old_ptr[ids] = self.prog[ids] = 0.0
        self.blend_left[ids] = self.since[ids] = 0
        self.pending[ids] = False
        self.last_rho[ids] = self.cur_scale[ids] = self.gov_cap[ids] = 1.0
        if self.gguard is not None:
            self.gguard.reset(ids)
        self.n_hist[ids] = 0
        self.filt[ids] = self.prev_a[ids] = 0.0
        for v in (self.picked, self.handed, self.binned, self.dropped):
            v[ids] = False
        self.held[ids] = 0
        self.free_ticks[ids] = 0
        for v in self.acc.values():
            v[ids] = 0.0

    # ------------------------------------------------------------------ helpers (exact ReplayWorld parity)
    def _at(self, chunk, p):
        p = np.clip(p, 0, H - 1)
        lo = np.floor(p).astype(np.int64)
        hi = np.minimum(lo + 1, H - 1)
        w = (p - lo)[:, None].astype(np.float32)
        i = np.arange(len(p))
        return (1 - w) * chunk[i, lo] + w * chunk[i, hi]

    def base(self, off=0.0):
        return self._at(self.chunk, self.ptr + off)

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

    def speed(self, x):
        lo, hi = self.c.speed_range
        x = np.clip(x, -1, 1)
        return np.where(x > 0, 1 + x * (hi - 1), 1 + x * (1 - lo))

    # ------------------------------------------------------------------ observations
    def actor_obs(self):
        d, c = self.sc_data, self.c
        st = self.obs_state()
        s = (st - d.s_mean) / d.s_std
        looks = [(self.base(o) - d.a_mean) / d.a_std for o in c.lookahead]
        rel = [(self.base(o) - st) / d.a_std for o in c.lookahead[1:]]
        misc = np.stack([self.ptr / H, np.minimum(self.since, self.K) / self.K, (~self.free_motion()).astype(np.float32)], 1)
        return np.concatenate([s, *looks, *rel, misc, self.prev_a, self.filt], 1).astype(np.float32)

    def priv_obs(self):
        held_oh = np.eye(4, dtype=np.float32)[self.held]
        flags = np.stack(
            [
                self.picked.astype(np.float32),
                self.handed.astype(np.float32),
                self.t / float(self.max_steps),
                self.lat / 10.0,
                self.last_rho,
            ],
            1,
        )
        alpha_rel = self.alpha[:, ARM] / np.maximum(self.alpha0[ARM], 1e-6) - 1.0
        return np.concatenate([self.phys, held_oh, flags, alpha_rel], 1).astype(np.float32)

    # ------------------------------------------------------------------ deploy layer
    def _replan(self):
        arrived = self.pending & (self.t >= self.p_arrive)
        if arrived.any():
            i = np.where(arrived)[0]
            if self.blend > 0:
                self.old[i], self.old_ptr[i], self.blend_left[i] = self.chunk[i], self.ptr[i], self.blend
            self.chunk[i] = self.p_chunk[i]
            self.ptr[i] = np.minimum(self.prog[i] - self.p_prog[i], H - 1)
            self.since[i] = self.t[i] - self.p_t[i]
            self.pending[i] = False
        lead = self.lat * np.maximum(self.last_rho, 1.0)
        need = ~self.pending & (self.ptr >= np.minimum(self.K, H - 1 - lead - 2))
        if need.any():
            ids = np.where(need)[0]
            jobs = [[] for _ in range(self.n_workers)]
            for i in ids:
                jobs[self.owner[i]].append(int(i))
            for w, job in enumerate(jobs):
                if job:
                    self.conns[w].send(("render", job))
            imgs_by_id = {}
            for w, job in enumerate(jobs):
                if job:
                    imgs_by_id.update(self.conns[w].recv())
            self.p_chunk[ids] = self._query_vla(ids, imgs_by_id)
            self.p_prog[ids], self.p_t[ids] = self.prog[ids], self.t[ids]
            self.p_arrive[ids] = self.t[ids] + np.ceil(self.lat[ids]).astype(np.int64)
            self.pending[ids] = True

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
        errs = np.abs(self.cmd_hist[:, :, ARM] - state[:, None, ARM]).max(2)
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

    # ------------------------------------------------------------------ step
    def step(self, a):
        c, N = self.c, self.N
        idx = np.arange(N)
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        self.filt += c.action_filter_beta * (a - self.filt)
        state = self.q.copy()
        self._replan()

        # Playback rate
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

        # Base command (crossfade) + residual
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

        # Safety + motor guard
        dlt = np.clip(raw - self.last_cmd, -self.max_delta, self.max_delta)
        cmd = np.clip(self.last_cmd + dlt, self.lo, self.hi)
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

        # Identified robot dynamics
        q = self.q
        dl = np.minimum(self.delay, 4)
        a_del = self.cmd_buf[idx[:, None], 4 - dl, np.arange(D)[None]]
        qn = q + self.alpha * (a_del - q) + self.bias
        g_err = a_del[:, GRIP] - q[:, GRIP]
        qn[:, GRIP] = np.clip(q[:, GRIP] + np.clip(self.g_alpha * g_err, -self.g_rate, self.g_rate), self.g_lo, self.g_hi)
        self.q = qn.astype(np.float32)

        # Step MuJoCo scenes
        self.prev_phys = self.phys.copy()
        q64 = self.q.astype(np.float64)
        for w, sl in enumerate(self.slices):
            self.conns[w].send(("step", sl, q64[sl]))
        out = np.zeros((N, 7), np.float64)
        for w, sl in enumerate(self.slices):
            o_sl, p_sl = self.conns[w].recv()
            out[sl] = o_sl
            self.phys[sl] = p_sl

        # Gripper stall on bag while holding
        self.q[:, 7] = out[:, 0]
        self.q[:, 15] = -out[:, 1]
        self.held = out[:, 2].astype(np.int64)
        new_pick = (out[:, 3] > 0) & ~self.picked
        new_hand = (out[:, 4] > 0) & self.picked & ~self.handed
        self.picked |= new_pick
        self.handed |= new_hand

        free = self.held == 3
        self.free_ticks = np.where(free, self.free_ticks + 1, 0)
        settled = free & (self.free_ticks >= 20)
        new_bin = settled & (out[:, 5] > 0) & ~self.binned & ~self.dropped
        new_drop = settled & (out[:, 5] == 0) & ~self.binned & ~self.dropped
        self.binned |= new_bin
        self.dropped |= new_drop
        self.t += 1

        # Rewards (Piper-style task shaping + milestones + speed + smoothness)
        rw = self.rw
        # phys indices: 15=dL, 16=dR, 17=dBin_xy, 18=max_lift
        dL_delta = np.clip(self.prev_phys[:, 15] - self.phys[:, 15], -0.05, 0.05)
        dR_delta = np.clip(self.prev_phys[:, 16] - self.phys[:, 16], -0.05, 0.05)
        dB_delta = np.clip(self.prev_phys[:, 17] - self.phys[:, 17], -0.05, 0.05)
        lift_delta = np.clip(self.phys[:, 18] - self.prev_phys[:, 18], 0.0, 0.05)
        r_shape = np.where(~self.picked, dL_delta, np.where(~self.handed, dR_delta + 0.5 * lift_delta, 1.5 * dB_delta))
        T_demo = self.sc_data.T[self.ep]
        speed_bonus = np.maximum(0.0, 1.0 - self.t / np.maximum(T_demo, 1.0))
        r_task = (
            rw["shape"] * r_shape
            + rw["pick"] * new_pick
            + rw["handover"] * new_hand
            + (rw["bin"] + rw["bin_speed"] * speed_bonus) * new_bin
            - rw["drop"] * new_drop
        )

        jerk = (jerk_vec ** 2).sum(1)
        if c.jerk_per_plan_step:
            jerk = jerk / np.maximum(rho, 1.0) ** 2
        fm = self.free_motion()
        r = (
            r_task
            - c.w_jerk * jerk
            - c.w_guard * guard_hit
            - c.w_residual * (self.filt[:, :D] ** 2).mean(1)
            - c.w_action_rate * ((a - self.prev_a) ** 2).mean(1)
            + np.where(fm, c.w_speed * (rho - 1.0), -c.w_speed * np.maximum(1.0 - rho, 0.0))
            - c.w_time
        )

        # Bookkeeping
        A = self.acc
        A["jerk"] += np.abs(jerk_vec).mean(1) * DEG
        A["jerk_sq"] += (jerk_vec ** 2).sum(1)
        self.last_jerk_sq = (jerk_vec ** 2).sum(1)
        A["guard"] += guard_hit
        A["rho"] += rho
        A["starved"] += starved
        vel = np.abs(cmd[:, ARM] - self.prev_cmd[:, ARM]).max(1) * HZ
        A["vel_max"] = np.maximum(A["vel_max"], vel)
        A["acc_max"] = np.maximum(A["acc_max"], np.abs(jerk_vec).max(1) * HZ * HZ)
        A["ret"] += r
        self.prev_a = a

        t_lim = np.minimum(self.max_steps, (1.2 * T_demo).astype(np.int64))
        done = new_bin | new_drop | (self.t >= t_lim)
        info = {}
        if done.any():
            i = np.where(done)[0]
            info = dict(
                ids=i,
                episode=np.array(self.sc_data.ids)[self.ep[i]],
                ticks=self.t[i].copy(),
                T=T_demo[i].copy(),
                picked=self.picked[i].copy(),
                handed=self.handed[i].copy(),
                in_bin=self.binned[i].copy(),
                dropped=self.dropped[i].copy(),
                max_lift=self.phys[i, 18].copy(),
                **{
                    k: (v[i] / np.maximum(self.t[i], 1) if k in ("jerk", "guard", "rho", "starved", "jerk_sq") else v[i].copy())
                    for k, v in A.items()
                },
            )
        return r.astype(np.float32), done, info
