"""Replay world + MuJoCo task physics (dkvla/sim.py): the RL environment with a physical success signal.

Everything of the replay world stays (VLA plans from the recorded images, deploy layer, arm/gripper response
identified on the real robot, conveyor/robot pacing, jerk/speed/tracking terms). On top, every env has a MuJoCo
scene: the robot follows the env's joint state, the parcel is picked / handed over / carried / dropped by the grasp
rule and physics, and the episode succeeds when the parcel ends in the bin.

Scenes run in worker processes (MuJoCo is single-threaded per world): each worker owns a slice of the envs.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from .replay_env import ReplayWorld

HELD_CODE = {"belt": 0, "left": 1, "right": 2, None: 3}


def _worker(conn):
    from .sim import Scene, build_model
    model = build_model()
    scenes = {}
    while True:
        msg = conn.recv()
        kind = msg[0]
        if kind == "reset":
            for j, S0, lay in msg[1]:
                sc = scenes.get(j) or Scene(model)
                sc.reset(S0, lay)
                scenes[j] = sc
            conn.send(None)
        elif kind == "step":
            ids, q = msg[1], msg[2]
            out = np.zeros((len(ids), 7), np.float64)
            for k, j in enumerate(ids):
                sc = scenes[j]
                before = set(sc.grasp_err)
                clos = sc.step(q[k])
                new = set(sc.grasp_err) - before
                out[k] = [clos["right"], clos["left"], HELD_CODE[sc.held], "left" in new, "right" in new,
                          sc.in_bin(), sc.parcel_pos()[2]]
            conn.send(out)
        elif kind == "close":
            return


class SimWorld(ReplayWorld):
    def __init__(self, demos, n_envs, cfg, sysid, layouts, workers=16, seed=0, dr=True, fixed_episodes=None,
                 w_pick=2.0, w_handover=2.0, w_bin=6.0, w_drop=3.0):
        self.layouts = layouts                    # demo index -> layout (dkvla.sim.Scene.layout_from_demo)
        self.w = dict(pick=w_pick, handover=w_handover, bin=w_bin, drop=w_drop)
        self.n_workers = min(workers, n_envs)
        ctx = mp.get_context("fork")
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
        z = lambda dt=np.float64: np.zeros(n_envs, dt)          # noqa: E731
        self.picked, self.handed, self.binned, self.dropped = z(bool), z(bool), z(bool), z(bool)
        self.held, self.free_ticks = z(np.int64), z(np.int64)
        super().__init__(demos, n_envs, cfg, sysid, seed=seed, dr=dr, fixed_episodes=fixed_episodes)

    def close(self):
        for c in self.conns:
            c.send(("close",))
        for p in self.procs:
            p.join(timeout=5)

    def reset(self, ids):
        super().reset(ids)
        ids = np.asarray(ids)
        if len(ids) == 0:
            return
        jobs = [[] for _ in range(self.n_workers)]
        for i in ids:
            e = self.ep[i]
            jobs[self.owner[i]].append((int(i), self.q[i].astype(np.float64).copy(), self.layouts[e]))
        for w, job in enumerate(jobs):
            if job:
                self.conns[w].send(("reset", job))
        for w, job in enumerate(jobs):
            if job:
                self.conns[w].recv()
        for v in (self.picked, self.handed, self.binned, self.dropped):
            v[ids] = False
        self.held[ids] = 0
        self.free_ticks[ids] = 0

    def _task_step(self):
        q = self.q.astype(np.float64)
        for w, sl in enumerate(self.slices):
            self.conns[w].send(("step", sl, q[sl]))
        out = np.zeros((self.N, 7))
        for w, sl in enumerate(self.slices):
            out[sl] = self.conns[w].recv()
        # the gripper reading stalls on the bag while holding (as measured on the real robot)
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
        w = self.w
        return w["pick"] * new_pick + w["handover"] * new_hand + w["bin"] * new_bin - w["drop"] * new_drop

    def _task_info(self, ids):
        return dict(picked=self.picked[ids].copy(), handed=self.handed[ids].copy(), in_bin=self.binned[ids].copy(),
                    dropped=self.dropped[ids].copy())


def demo_task_frames(A):
    """(left grasp, right grasp at the handover, right release) frames of a demo, or None if the demo does not
    complete the cycle (e.g. the recording ends while the right hand still holds the parcel)"""
    from .replay_env import debounced_events
    L, R = debounced_events(A[:, 15]), debounced_events(A[:, 7])
    try:
        f_pick = next(f for f, is_open in L if not is_open)
        f_rc = next(f for f, is_open in R if not is_open and f > f_pick)
        f_rel = next(f for f, is_open in R if is_open and f > f_rc)
    except StopIteration:
        return None
    return f_pick, f_rc, f_rel


def sim_demos(data_root, plans_dir, episodes):
    """Demos restricted to complete task cycles + their scene layouts -> (Demos, layouts, skipped episode ids)"""
    from .replay_env import Demos
    from .sim import Scene
    d0 = Demos(data_root, plans_dir, episodes)
    ok = [d0.ids[i] for i in range(d0.n) if demo_task_frames(d0.A[i, :d0.T[i]]) is not None]
    skipped = sorted(set(d0.ids) - set(ok))
    d = Demos(data_root, plans_dir, ok)
    sc, lays, lag = Scene(), [], 10
    for i in range(d.n):
        S, A = d.S[i, :d.T[i]], d.A[i, :d.T[i]]
        f_pick, f_rc, f_rel = demo_task_frames(A)
        lays.append(sc.layout_from_demo(S, min(f_pick + lag, len(S) - 1), min(f_rc + lag, len(S) - 1), f_rel))
    return d, lays, skipped
