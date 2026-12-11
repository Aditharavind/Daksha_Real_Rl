"""Evaluate a policy (or the VLA alone) in the replay world on fixed episodes, no domain randomisation."""
from __future__ import annotations

import numpy as np

from .replay_env import ReplayWorld

KEYS = ("success", "event_hit", "event_err", "track", "speedup", "ticks_frac", "jerk", "guard", "rho", "starved",
        "vel_max", "acc_max", "ret")


def run_eval(demos, cfg, sysid, policy=None, seed=123, dr=False, repeats=1, make_world=None):
    """policy: obs (N, obs_dim) np.float32 -> action (N, 17) in [-1, 1]; None = the VLA alone (zero action).
    Returns (summary dict, per-episode list)."""
    fixed = np.tile(np.arange(demos.n), repeats)
    if make_world is None:
        env = ReplayWorld(demos, len(fixed), cfg, sysid, seed=seed, dr=dr, fixed_episodes=fixed)
    else:
        env = make_world(len(fixed), seed=seed, dr=dr, fixed_episodes=fixed)
    alive = np.ones(env.N, bool)
    rows = [None] * env.N
    while alive.any():
        obs = env.actor_obs()
        a = np.zeros((env.N, env.act_dim), np.float32) if policy is None else policy(obs)
        _, done, info = env.step(a)
        if info:
            for k, i in enumerate(info["ids"]):
                if alive[i]:
                    rows[i] = {kk: (v[k].item() if hasattr(v[k], "item") else v[k]) for kk, v in info.items() if kk != "ids"}
                    alive[i] = False
            env.reset(info["ids"])            # keeps stepping harmlessly; finished rows are frozen
    ev_n = sum(r["n_events"] for r in rows)
    summ = {
        "episodes": len(rows),
        "success": float(np.mean([r["success"] for r in rows])),
        "event_hit": sum(r["events_hit"] for r in rows) / max(ev_n, 1),
        "event_err": float(np.mean([r["event_err"] for r in rows])),
        "track": float(np.mean([r["track"] for r in rows])),
        "speedup": sum(r["paced_frames"] for r in rows) / max(sum(r["paced_ticks"] for r in rows), 1),
        "ticks_frac": float(np.mean([r["ticks"] / r["T"] for r in rows])),
        "cycle_s": float(np.mean([r["paced_ticks"] for r in rows]) / 30.0),
        "demo_cycle_s": float(np.mean([r["paced_frames"] for r in rows]) / 30.0),
    }
    for k in ("jerk", "jerk_sq", "guard", "rho", "starved", "ret"):
        summ[k] = float(np.mean([r[k] for r in rows]))
    for k in ("vel_max", "acc_max"):
        summ[k] = float(np.max([r[k] for r in rows]))
    for k in ("picked", "handed", "in_bin", "dropped"):           # physical task (sim world only)
        if k in rows[0]:
            summ[k] = float(np.mean([r[k] for r in rows]))
    if hasattr(env, "close"):
        env.close()
    return summ, rows


def fmt(name, s):
    task = (f"IN BIN {100 * s['in_bin']:5.1f}% (picked {100 * s['picked']:.0f}%, handed over {100 * s['handed']:.0f}%, "
            f"dropped {100 * s['dropped']:.0f}%)  " if "in_bin" in s else "")
    return (task + f"{name:28s} events hit {100 * s['event_hit']:5.1f}%  err {s['event_err']:.2f}°  all-hit {100 * s['success']:5.1f}%  "
            f"track {s['track']:.2f}°  speed-up {s['speedup']:.2f}x  robot-paced {s['cycle_s']:.1f}s (demo {s['demo_cycle_s']:.1f}s)  "
            f"jerk {s['jerk']:.4f}°  guard {100 * s['guard']:.1f}%  rho {s['rho']:.2f}  acc max {s['acc_max']:.1f}  ret {s['ret']:.1f}")
