"""Piper-style closed-loop PPO residual + speed RL for Daksha in MuJoCo.

The frozen co-finetuned SmolVLA sees LIVE rendered MuJoCo camera images (cam_global, cam_gripper_left,
cam_gripper_right) from the simulated robot state whenever an env replans. A small MLP (System 0)
learns a bounded 16-dim residual + playback speed rho via asymmetric PPO.

Checkpoints match daksha/scripts/train_rl.py and daksha/inference/infer_daksha.py bit-for-bit,
so best.pt / last.pt pass daksha/tests/test_rl_parity.py and deploy directly on the robot.

    python daksha/scripts/train_closed_loop_rl.py --name CL_cft_piper --envs 32 --workers 16 --steps 2000000
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]

from dkvla.closed_loop_env import ClosedLoopScenes, ClosedLoopWorld, HELD_OUT  # noqa: E402
from dkvla.replay_env import EnvCfg                                            # noqa: E402
from rlvla.config import VLACfg                                                # noqa: E402
from rlvla.rl.agent import ActorCritic                                         # noqa: E402
from rlvla.vla import FrozenSmolVLA                                            # noqa: E402


def make_policy(ac, dev):
    def pol(obs):
        with torch.no_grad():
            return ac.act(torch.as_tensor(obs, device=dev), deterministic=True).clamp(-1, 1).cpu().numpy()
    return pol


def eval_closed_loop(ev_scenes, vla, cfg, sysid, policy, workers=8, max_steps=1100):
    n = ev_scenes.n
    env = ClosedLoopWorld(
        ev_scenes, vla, n, cfg, sysid, workers=min(workers, n), seed=123, dr=False,
        fixed_episodes=np.arange(n), max_steps=max_steps,
    )
    done_mask = np.zeros(n, bool)
    results = {}
    try:
        while not done_mask.all():
            act = np.zeros((n, env.act_dim), np.float32) if policy is None else policy(env.actor_obs())
            _, done, info = env.step(act)
            if info:
                for k, idx in enumerate(info["ids"]):
                    if not done_mask[idx]:
                        done_mask[idx] = True
                        results[int(idx)] = {key: float(val[k]) for key, val in info.items() if key != "ids"}
                env.reset(info["ids"])
    finally:
        env.close()
    vals = list(results.values())
    m = lambda k: float(np.mean([r[k] for r in vals]))  # noqa: E731
    ok_ticks = [r["ticks"] for r in vals if r["in_bin"] > 0.5]
    return dict(
        episodes=len(vals),
        picked=m("picked"),
        handed=m("handed"),
        in_bin=m("in_bin"),
        dropped=m("dropped"),
        ticks=m("ticks"),
        ok_ticks=float(np.mean(ok_ticks)) if ok_ticks else float("nan"),
        jerk=m("jerk"),
        jerk_sq=m("jerk_sq"),
        guard=m("guard"),
        rho=m("rho"),
        starved=m("starved"),
        ret=m("ret"),
        vel_max=float(np.max([r["vel_max"] for r in vals])),
        acc_max=float(np.max([r["acc_max"] for r in vals])),
    )


def fmt_eval(tag, s):
    ok_s = f"{s['ok_ticks'] / 30:.1f}s" if np.isfinite(s["ok_ticks"]) else "--"
    return (
        f"{tag:22s} | in_bin {100*s['in_bin']:5.1f}% (pick {100*s['picked']:4.0f}% hand {100*s['handed']:4.0f}% "
        f"drop {100*s['dropped']:4.0f}%) | ticks {s['ticks']:5.0f} (ok {ok_s}) | "
        f"rho {s['rho']:.2f} jerk {s['jerk']:.4f}° guard {100*s['guard']:4.1f}% ret {s['ret']:6.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="CL_cft_piper")
    ap.add_argument("--model", default=str(ROOT / "daksha/models/daksha_cofinetuned/final"))
    ap.add_argument("--data", default=str(ROOT / "daksha/data/daksha_conveyor_dataset"))
    ap.add_argument("--sysid", default=str(ROOT / "daksha/runs/sysid.json"))
    ap.add_argument("--denoise-steps", type=int, default=6)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=10, help="critic-only iterations")
    ap.add_argument("--init-log-std", type=float, default=-1.0, help="speed output")
    ap.add_argument("--init-log-std-res", type=float, default=-1.6, help="residual outputs")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=1100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eligible-jerk", type=float, default=1.35, help="max jerk ratio vs VLA alone for best.pt")
    ap.add_argument("--w-pick", type=float, default=4.0)
    ap.add_argument("--w-handover", type=float, default=6.0)
    ap.add_argument("--w-bin", type=float, default=15.0)
    ap.add_argument("--w-bin-speed", type=float, default=10.0)
    ap.add_argument("--w-drop", type=float, default=6.0)
    ap.add_argument("--w-shape", type=float, default=1.0)
    ap.add_argument("--min-base-pick", type=float, default=0.0, help="Skip CL training if baseline VLA pick rate is below this")
    ap.add_argument("--set", nargs="*", default=[], help="EnvCfg overrides, e.g. w_speed=0.08 jerk_per_plan_step=true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = ROOT / "daksha/runs/rl" / a.name
    out.mkdir(parents=True, exist_ok=True)

    cfg = EnvCfg()
    # Closed-loop defaults: allow path-normalised jerk and moderate speed reward
    cfg.jerk_per_plan_step = True
    cfg.w_jerk = 200.0
    cfg.w_speed = 0.06
    cfg.w_time = 0.005
    cfg.w_guard = 0.05
    cfg.w_residual = 0.05
    cfg.w_action_rate = 0.02
    for kv in a.set:
        k, v = kv.split("=", 1)
        t = type(getattr(cfg, k))
        setattr(cfg, k, tuple(float(x) for x in v.split(",")) if t is tuple else (v.lower() == "true" if t is bool else t(v)))

    sysid = json.loads(Path(a.sysid).read_text())
    train_ids = [e for e in range(268) if e not in HELD_OUT]
    eval_ids = sorted(HELD_OUT)

    t0 = time.time()
    print(f"Loading scenes (train={len(train_ids)}, eval={len(eval_ids)})...", flush=True)
    tr_scenes = ClosedLoopScenes(a.data, train_ids)
    ev_scenes = ClosedLoopScenes(a.data, eval_ids, norm_episodes=tr_scenes.ids)
    print(f"Scenes ready: {tr_scenes.n} train, {ev_scenes.n} eval ({time.time() - t0:.1f}s)", flush=True)

    vla_cfg = VLACfg()
    vla_cfg.path = a.model
    vla_cfg.num_denoise_steps = a.denoise_steps
    vla = FrozenSmolVLA(vla_cfg)
    print(f"Loaded FrozenSmolVLA: {a.model} (steps={a.denoise_steps})", flush=True)

    # Baseline closed-loop eval (VLA alone)
    base = eval_closed_loop(ev_scenes, vla, cfg, sysid, None, workers=a.eval_workers, max_steps=a.max_steps)
    print(fmt_eval("VLA alone (closed-loop)", base), flush=True)
    if a.min_base_pick > 0 and base["picked"] < a.min_base_pick:
        print(f"SKIPPED CL training: baseline pick {100*base['picked']:.1f}% < {100*a.min_base_pick:.1f}% (0%-sim VLA visual gap in MuJoCo).", flush=True)
        (out / "skipped_baseline.json").write_text(json.dumps(base, indent=2) + "\n")
        return

    env = ClosedLoopWorld(
        tr_scenes, vla, a.envs, cfg, sysid, workers=a.workers, seed=a.seed, dr=True, max_steps=a.max_steps,
        w_pick=a.w_pick, w_handover=a.w_handover, w_bin=a.w_bin, w_bin_speed=a.w_bin_speed, w_drop=a.w_drop, w_shape=a.w_shape
    )
    obs_dim = env.actor_obs().shape[1]
    priv_dim = env.priv_obs().shape[1]
    act_dim = env.act_dim
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ac = ActorCritic(obs_dim, priv_dim, act_dim, init_log_std=a.init_log_std).to(dev)
    with torch.no_grad():
        ac.log_std[:act_dim - 1] = a.init_log_std_res
    opt_a = torch.optim.Adam(list(ac.actor.parameters()) + [ac.log_std], lr=a.lr)
    opt_c = torch.optim.Adam(ac.critic.parameters(), lr=a.critic_lr)

    norm = {
        "s_mean": tr_scenes.s_mean.tolist(),
        "s_std": tr_scenes.s_std.tolist(),
        "a_mean": tr_scenes.a_mean.tolist(),
        "a_std": tr_scenes.a_std.tolist(),
    }
    (out / "config.json").write_text(
        json.dumps(dict(args=vars(a), env_cfg=dc.asdict(cfg), base=base, obs_dim=obs_dim, priv_dim=priv_dim, act_dim=act_dim), indent=2)
    )

    def save(path, extra):
        torch.save(
            dict(
                ac=ac.state_dict(),
                obs_dim=obs_dim,
                priv_dim=priv_dim,
                act_dim=act_dim,
                env_cfg=dc.asdict(cfg),
                norm=norm,
                model=a.model,
                closed_loop=True,
                **extra,
            ),
            path,
        )

    N, T = a.envs, a.rollout
    iters = max(1, int(a.steps // (N * T)))
    B = {
        "obs": torch.zeros(T, N, obs_dim, device=dev),
        "priv": torch.zeros(T, N, priv_dim, device=dev),
        "act": torch.zeros(T, N, act_dim, device=dev),
        "logp": torch.zeros(T, N, device=dev),
        "val": torch.zeros(T, N, device=dev),
        "rew": torch.zeros(T, N, device=dev),
        "done": torch.zeros(T, N, device=dev),
    }

    best = -1.0
    gstep = 0
    log_f = (out / "metrics.jsonl").open("a")
    try:
        for it in range(1, iters + 1):
            t_it = time.time()
            vla_before = env.vla_calls
            hist = defaultdict(list)
            raw_obs_l, raw_priv_l = [], []
            for t in range(T):
                o_np, p_np = env.actor_obs(), env.priv_obs()
                raw_obs_l.append(o_np)
                raw_priv_l.append(p_np)
                o = torch.as_tensor(o_np, device=dev)
                p = torch.as_tensor(p_np, device=dev)
                with torch.no_grad():
                    dist = ac.dist(o)
                    act = dist.sample()
                    logp = dist.log_prob(act).sum(-1)
                    val = ac.value(o, p)
                a_np = act.clamp(-1, 1).cpu().numpy()
                rew, done, info = env.step(a_np)
                B["obs"][t], B["priv"][t], B["act"][t] = o, p, act
                B["logp"][t], B["val"][t] = logp, val
                B["rew"][t] = torch.as_tensor(rew, device=dev)
                B["done"][t] = torch.as_tensor(done.astype(np.float32), device=dev)
                hist["rho"].append(float(env.last_rho.mean()))
                hist["res"].append(float(np.abs(env.filt[:, :act_dim - 1]).mean()))
                if info:
                    hist["in_bin"] += list(info["in_bin"].astype(float))
                    hist["picked"] += list(info["picked"].astype(float))
                    hist["handed"] += list(info["handed"].astype(float))
                    hist["dropped"] += list(info["dropped"].astype(float))
                    hist["ticks"] += list(info["ticks"].astype(float))
                    hist["jerk"] += list(info["jerk"].astype(float))
                    hist["return"] += list(info["ret"].astype(float))
                    env.reset(info["ids"])
                gstep += N

            # GAE
            with torch.no_grad():
                last_v = ac.value(torch.as_tensor(env.actor_obs(), device=dev), torch.as_tensor(env.priv_obs(), device=dev))
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else B["val"][t + 1]
                nt = 1.0 - B["done"][t]
                delta = B["rew"][t] + a.gamma * nv * nt - B["val"][t]
                gae = delta + a.gamma * a.lam * nt * gae
                adv[t] = gae
            ret = adv + B["val"]

            n = T * N
            f_obs, f_priv = B["obs"].reshape(n, -1), B["priv"].reshape(n, -1)
            f_act, f_logp = B["act"].reshape(n, -1), B["logp"].reshape(n)
            f_adv, f_ret = adv.reshape(n), ret.reshape(n)
            mb = max(1, n // a.minibatches)
            warm = it <= a.warmup
            stats = defaultdict(list)
            for _ in range(a.epochs):
                perm = torch.randperm(n, device=dev)
                stop = False
                for s in range(0, n, mb):
                    idx = perm[s:s + mb]
                    v = ac.value(f_obs[idx], f_priv[idx])
                    v_loss = 0.5 * ((v - f_ret[idx]) ** 2).mean()
                    opt_c.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                    opt_c.step()
                    stats["v_loss"].append(v_loss.item())
                    if warm:
                        continue
                    d = ac.dist(f_obs[idx])
                    logp = d.log_prob(f_act[idx]).sum(-1)
                    ratio = (logp - f_logp[idx]).exp()
                    ad = f_adv[idx]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                    opt_a.zero_grad()
                    pg.backward()
                    torch.nn.utils.clip_grad_norm_(list(ac.actor.parameters()) + [ac.log_std], 1.0)
                    opt_a.step()
                    with torch.no_grad():
                        kl = ((ratio - 1) - (logp - f_logp[idx])).mean().item()
                    stats["kl"].append(kl)
                    if kl > 1.5 * a.target_kl:
                        stop = True
                        break
                if stop:
                    break

            lr_frac = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * min(1.0, it / max(1, iters))))
            for pg_ in opt_a.param_groups: pg_['lr'] = a.lr * lr_frac
            ac.obs_norm.update(torch.as_tensor(np.concatenate(raw_obs_l, 0), device=dev))
            ac.priv_norm.update(torch.as_tensor(np.concatenate(raw_priv_l, 0), device=dev))

            dt = time.time() - t_it
            vla_q = env.vla_calls - vla_before
            L = {k: float(np.mean(v)) for k, v in hist.items() if len(v)}
            L.update({f"loss_{k}": float(np.mean(v)) for k, v in stats.items()})
            L.update(fps=N * T / dt, vla_q=vla_q, std=ac.log_std.exp().mean().item())
            rec = {"iter": it, "step": gstep, **L}
            print(
                f"it {it:4d}/{iters} step {gstep/1e6:5.2f}M | ret {L.get('return', float('nan')):6.2f} "
                f"bin {100*L.get('in_bin', float('nan')):5.1f}% pick {100*L.get('picked', float('nan')):4.0f}% "
                f"hand {100*L.get('handed', float('nan')):4.0f}% rho {L['rho']:.2f} |res| {L['res']:.3f} "
                f"std {L['std']:.3f} v {L.get('loss_v_loss', 0):.3f} kl {L.get('loss_kl', 0):.4f} "
                f"| {L['fps']:.0f} fps ({vla_q} vla){' [warmup]' if warm else ''}",
                flush=True,
            )

            if it % a.eval_every == 0 or it == iters:
                ac.eval()
                s = eval_closed_loop(ev_scenes, vla, cfg, sysid, make_policy(ac, dev), workers=a.eval_workers, max_steps=a.max_steps)
                ac.train()
                rec["eval"] = s
                print(fmt_eval(f"  eval it {it}", s), flush=True)
                save(out / "last.pt", {"iter": it, "step": gstep, "eval": s})
                ok = s["jerk"] <= a.eligible_jerk * max(base["jerk"], 1e-4)
                score = (s["in_bin"] + 0.15 * s["handed"] + 0.10 * (s["rho"] - 1.0) + 1.0) if ok else -1.0
                if score > best:
                    best = score
                    save(out / "best.pt", {"iter": it, "step": gstep, "eval": s})
                    print(f"  new best (in_bin {100*s['in_bin']:.1f}%, rho {s['rho']:.2f}) -> {out / 'best.pt'}", flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
    finally:
        env.close()
        log_f.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
