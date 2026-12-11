"""PPO for Daksha in the replay world: residual (16) + playback speed (1) on top of the frozen SmolVLA.

The actor sees no image: robot state, the VLA plan ahead (0/5/10 steps), plan phase, previous action. The critic also
sees privileged replay-world state (demo pose at tau, distance to the next gripper event, dynamics randomisation).
Same agent (rlvla.rl.agent.ActorCritic) and PPO update as the Piper training (scripts/train.py).

Jerk is a constraint, not a fixed weight: the jerk weight is a Lagrange multiplier, adapted every iteration so that
the arm's per-tick jerk stays at `--jerk-target` x the VLA-alone level; within that budget, faster is better.
The constraint is measured on a side-run of the DETERMINISTIC policy (64 randomised envs, continuing across iterations),
i.e. what goes on the robot -- not on the exploration rollouts, whose jerk is mostly exploration noise.

Held out from the RL: every 10th episode (0, 10, ..., 260). Episode 241 (encoder glitch) is skipped.

    python daksha/scripts/train_rl.py --name s1 --steps 30000000
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]

from dkvla.evaluate import fmt, run_eval                 # noqa: E402
from dkvla.replay_env import Demos, EnvCfg, ReplayWorld  # noqa: E402
from rlvla.rl.agent import ActorCritic                   # noqa: E402

HELD_OUT = list(range(0, 268, 10))


def make_policy(ac, dev):
    def pol(obs):
        with torch.no_grad():
            return ac.act(torch.as_tensor(obs, device=dev), deterministic=True).clamp(-1, 1).cpu().numpy()
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="s1")
    ap.add_argument("--data", default=str(ROOT / "daksha/data/daksha_conveyor_dataset"))
    ap.add_argument("--plans", default=str(ROOT / "daksha/runs/plans"))
    ap.add_argument("--sysid", default=str(ROOT / "daksha/runs/sysid.json"))
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=20, help="critic-only iterations")
    ap.add_argument("--init-log-std", type=float, default=-1.0, help="speed output")
    ap.add_argument("--init-log-std-res", type=float, default=-1.6, help="residual outputs")
    ap.add_argument("--probe-envs", type=int, default=64)
    ap.add_argument("--world", choices=["replay", "sim"], default="replay",
                    help="sim = replay world + MuJoCo task physics (parcel, handover, bin): success = parcel in the bin")
    ap.add_argument("--sim-workers", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jerk-target", type=float, default=0.9, help="x the VLA-alone per-tick jerk (0 = fixed w_jerk)")
    ap.add_argument("--lambda-lr", type=float, default=0.1)
    ap.add_argument("--eligible-jerk", type=float, default=None,
                    help="best checkpoint: jerk (both measures) <= this x VLA alone; default max(1, --jerk-target)")
    ap.add_argument("--set", nargs="*", default=[], help="EnvCfg overrides, e.g. w_speed=0.02 rho_max=1.8")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    out = ROOT / "daksha/runs/rl" / a.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvCfg()
    for kv in a.set:
        k, v = kv.split("=", 1)
        t = type(getattr(cfg, k))
        setattr(cfg, k, tuple(float(x) for x in v.split(",")) if t is tuple else (v.lower() == "true" if t is bool else t(v)))
    sysid = json.loads(Path(a.sysid).read_text())
    train_ids = [e for e in range(268) if e not in HELD_OUT]
    t0 = time.time()
    if a.world == "sim":
        from dkvla.sim_world import SimWorld, sim_demos
        tr, lay_tr, sk_tr = sim_demos(a.data, a.plans, train_ids)
        ev, lay_ev, sk_ev = sim_demos(a.data, a.plans, HELD_OUT)
        print(f"sim world: skipped demos without a complete cycle: train {sk_tr}, eval {sk_ev}", flush=True)
    else:
        tr = Demos(a.data, a.plans, train_ids)
        ev = Demos(a.data, a.plans, HELD_OUT)
    ev.s_mean, ev.s_std, ev.a_mean, ev.a_std = tr.s_mean, tr.s_std, tr.a_mean, tr.a_std   # one normalisation
    print(f"train {tr.n} episodes, eval {ev.n} held-out episodes, loaded in {time.time() - t0:.0f} s", flush=True)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "env": dc.asdict(cfg), "train_episodes": tr.ids,
                                                  "eval_episodes": ev.ids}, indent=1))

    def world(demos, n, workers, **kw):
        if a.world == "sim":
            lays = lay_tr if demos is tr else lay_ev
            return SimWorld(demos, n, cfg, sysid, lays, workers=workers, **kw)
        return ReplayWorld(demos, n, cfg, sysid, **kw)

    mk_ev = (lambda n, **kw: world(ev, n, min(n, 27), **kw)) if a.world == "sim" else None
    mk_tr = (lambda n, **kw: world(tr, n, min(n, 32), **kw)) if a.world == "sim" else None
    env = world(tr, a.envs, a.sim_workers, seed=a.seed, dr=True)
    obs_dim, priv_dim, act_dim = env.actor_obs().shape[1], env.priv_obs().shape[1], env.act_dim
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ac = ActorCritic(obs_dim, priv_dim, act_dim, init_log_std=a.init_log_std).to(dev)
    with torch.no_grad():
        ac.log_std[:16] = a.init_log_std_res
    probe = world(tr, a.probe_envs, 8, seed=a.seed + 1, dr=True)
    opt_a = torch.optim.Adam(list(ac.actor.parameters()) + [ac.log_std], lr=a.lr)
    opt_c = torch.optim.Adam(ac.critic.parameters(), lr=a.critic_lr)
    norm = dict(s_mean=tr.s_mean.tolist(), s_std=tr.s_std.tolist(), a_mean=tr.a_mean.tolist(), a_std=tr.a_std.tolist())

    def save(path, extra=None):
        torch.save({"ac": ac.state_dict(), "obs_dim": obs_dim, "priv_dim": priv_dim, "act_dim": act_dim,
                    "env_cfg": dc.asdict(cfg), "norm": norm, "jerk_target": jerk_target, **(extra or {})}, path)

    base, _ = run_eval(ev, cfg, sysid, None, make_world=mk_ev)
    print(fmt("VLA alone (held-out)", base), flush=True)
    jerk_target = None
    if a.jerk_target > 0:
        tb, _ = run_eval(tr, cfg, sysid, None, dr=True, make_world=mk_tr)
        jerk_target = a.jerk_target * tb["jerk_sq"]
        print(f"jerk constraint: per-tick sum of squares <= {jerk_target:.3g} ({a.jerk_target} x VLA alone on the "
              f"training demos, {tb['jerk']:.4f}° mean); initial weight {cfg.w_jerk:.0f}", flush=True)
    log_f = open(out / "metrics.jsonl", "a")
    log_f.write(json.dumps({"iter": 0, "eval_vla": base}) + "\n")

    N, T = a.envs, a.rollout
    iters = int(a.steps // (N * T))
    best = 0.0                                   # only eligible checkpoints (score = speed-up) become best.pt
    ep_ret = np.zeros(N)
    gstep = 0
    for it in range(1, iters + 1):
        t_it = time.time()
        buf = {k: [] for k in ("obs", "priv", "act", "logp", "val", "rew", "done")}
        hist = defaultdict(list)
        for t in range(T):
            o, p = env.actor_obs(), env.priv_obs()
            ot, pt = torch.as_tensor(o, device=dev), torch.as_tensor(p, device=dev)
            with torch.no_grad():
                on, pn = ac.obs_norm(ot), ac.priv_norm(pt)
                d = ac.dist(on)
                act = d.sample()
                logp = d.log_prob(act).sum(-1)
                v = ac.value(on, pn)
            r, done, info = env.step(act.cpu().numpy())
            ep_ret += r
            for k, x in (("obs", ot), ("priv", pt), ("act", act), ("logp", logp), ("val", v)):
                buf[k].append(x)
            buf["rew"].append(torch.as_tensor(r, device=dev))
            buf["done"].append(torch.as_tensor(done, device=dev, dtype=torch.float32))
            hist["rho"].append(float(env.last_rho.mean()))
            hist["jerk_sq"].append(float(env.last_jerk_sq.mean()))
            hist["res"].append(float(np.abs(env.filt[:, :16]).mean()))
            if info:
                ids = info["ids"]
                hist["event_hit"] += list(info["events_hit"] / np.maximum(info["n_events"], 1))
                if "in_bin" in info:
                    hist["in_bin"] += list(info["in_bin"].astype(float))
                hist["event_err"] += list(info["event_err"])
                hist["track"] += list(info["track"])
                hist["speedup"] += list(info["paced_frames"] / np.maximum(info["paced_ticks"], 1))
                hist["return"] += list(ep_ret[ids])
                ep_ret[ids] = 0
                env.reset(ids)
            gstep += N
        with torch.no_grad():
            o, p = torch.as_tensor(env.actor_obs(), device=dev), torch.as_tensor(env.priv_obs(), device=dev)
            last_v = ac.value(ac.obs_norm(o), ac.priv_norm(p))
        B = {k: torch.stack(v) for k, v in buf.items()}
        raw_obs, raw_priv = B["obs"], B["priv"]
        with torch.no_grad():
            obs_n, priv_n = ac.obs_norm(raw_obs), ac.priv_norm(raw_priv)
        adv = torch.zeros_like(B["rew"])
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else B["val"][t + 1]
            nonterm = 1.0 - B["done"][t]
            delta = B["rew"][t] + a.gamma * nv * nonterm - B["val"][t]
            gae = delta + a.gamma * a.lam * nonterm * gae
            adv[t] = gae
        ret = adv + B["val"]
        n = T * N
        f_obs, f_priv = obs_n.reshape(n, -1), priv_n.reshape(n, -1)
        f_act, f_logp = B["act"].reshape(n, -1), B["logp"].reshape(n)
        f_adv, f_ret = adv.reshape(n), ret.reshape(n)
        mb = n // a.minibatches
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
        ac.obs_norm.update(raw_obs)
        ac.priv_norm.update(raw_priv)

        dt = time.time() - t_it
        L = {k: float(np.mean(v)) for k, v in hist.items() if len(v)}
        L.update({f"loss_{k}": float(np.mean(v)) for k, v in stats.items()})
        L.update(fps=N * T / dt, std=ac.log_std.exp().mean().item(), w_jerk=cfg.w_jerk)
        if jerk_target is not None and not warm:          # Lagrange multiplier on the jerk constraint
            ac.eval()
            pol, js = make_policy(ac, dev), []
            for _ in range(64):
                _, pd, pinfo = probe.step(pol(probe.actor_obs()))
                js.append(float(probe.last_jerk_sq.mean()))
                if pinfo:
                    probe.reset(pinfo["ids"])
            ac.train()
            L["jerk_det"] = float(np.mean(js))
            cfg.w_jerk = float(np.clip(cfg.w_jerk * np.exp(a.lambda_lr * (L["jerk_det"] / jerk_target - 1.0)), 30.0, 30000.0))
        rec = {"iter": it, "step": gstep, **L}
        print(f"it {it:4d}/{iters} step {gstep / 1e6:6.1f}M | ret {L.get('return', float('nan')):7.2f} "
              f"bin {100 * L.get('in_bin', float('nan')):5.1f}% hit {100 * L.get('event_hit', float('nan')):5.1f}% err {L.get('event_err', float('nan')):.2f}° "
              f"track {L.get('track', float('nan')):.2f}° speed-up {L.get('speedup', float('nan')):.2f} rho {L['rho']:.2f} "
              f"jerk(det) {L.get('jerk_det', 0) / (jerk_target or 1):.2f}xT w {L['w_jerk']:.0f} |res| {L['res']:.3f} std {L['std']:.3f} v {L.get('loss_v_loss', 0):.3f} kl {L.get('loss_kl', 0):.4f} "
              f"| {L['fps']:.0f} fps{' [critic warm-up]' if warm else ''}", flush=True)
        if it % a.eval_every == 0 or it == iters:
            ac.eval()
            s, _ = run_eval(ev, cfg, sysid, make_policy(ac, dev), make_world=mk_ev)
            ac.train()
            rec["eval"] = s
            print(fmt(f"  eval it {it}", s), flush=True)
            save(out / "last.pt", {"iter": it, "eval": s})
            # best = fastest checkpoint that is no jerkier than the VLA alone and keeps its precision (held-out)
            ej = a.eligible_jerk or max(1.0, a.jerk_target)
            ok = s["jerk_sq"] <= ej * base["jerk_sq"] and s["jerk"] <= ej * base["jerk"]
            if "in_bin" not in s:
                ok = ok and s["event_hit"] >= base["event_hit"] - 0.03
            if "in_bin" in s:      # sim world: parcels in the bin first, speed second (same jerk limit)
                ok = ok and s["in_bin"] >= base["in_bin"] - 0.03
                score = (s["in_bin"] + 0.25 * (s["speedup"] - 1.0) + 1.0) if ok else -1.0
            else:
                score = s["speedup"] if ok else -1.0
            print(f"  jerk {s['jerk']:.4f}° vs VLA {base['jerk']:.4f}°, events hit {100 * s['event_hit']:.1f}% vs "
                  f"{100 * base['event_hit']:.1f}% -> {'eligible' if ok else 'not eligible'}", flush=True)
            if score > best:
                best = score
                save(out / "best.pt", {"iter": it, "eval": s})
                print(f"  new best (speed-up {s['speedup']:.2f}x) -> {out / 'best.pt'}", flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
