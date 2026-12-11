"""Precompute the frozen VLA's plans on every recorded episode, for the replay-world RL (daksha/dkvla/replay_env.py).

For every `--stride`-th frame of every episode the model sees the recorded 3 camera frames + recorded state and returns
its 40-step plan (deploy settings: 6 denoising steps). Fixed noise per (episode, frame), so the table is reproducible.
Output per episode: daksha/runs/plans/ep{i:03d}.npz with
    frames (F,) int   - frame index of each query
    plans  (F,40,16)  float16, absolute actions (the model's units = the robot's joint readings)

    python daksha/scripts/precompute_plans.py --stride 2 --batch 16
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]

from dkvla.data import CAMS, Dataset          # noqa: E402
from rlvla.config import VLACfg              # noqa: E402
from rlvla.vla import FrozenSmolVLA          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "daksha/models/daksha_base"))
    ap.add_argument("--data", default=str(ROOT / "daksha/data/daksha_conveyor_dataset"))
    ap.add_argument("--out", default=str(ROOT / "daksha/runs/plans"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset(a.data)
    cfg = VLACfg()
    cfg.path = a.model
    cfg.num_denoise_steps = a.steps
    vla = FrozenSmolVLA(cfg)
    eps = a.episodes if a.episodes else list(range(ds.n_episodes))
    t_start = time.time()
    for n_done, e in enumerate(eps):
        f = out / f"ep{e:03d}.npz"
        if f.exists():
            continue
        ep = ds.episode(e)
        frames = np.arange(0, len(ep), a.stride)
        imgs = {c: ep.frames_at(c, frames) for c in CAMS}
        plans = []
        for i in range(0, len(frames), a.batch):
            fr = frames[i:i + a.batch]
            g = torch.Generator().manual_seed(int(e) * 100003 + int(fr[0]))
            noise = torch.randn(len(fr), vla.chunk_size, vla.max_action_dim, generator=g)
            p = vla(ep.S[fr], {c: np.stack([imgs[c][k] for k in fr]) for c in CAMS}, [ep.task] * len(fr), noise=noise)
            plans.append(p.astype(np.float16))
        np.savez_compressed(f.with_suffix(".tmp.npz"), frames=frames, plans=np.concatenate(plans))
        f.with_suffix(".tmp.npz").rename(f)
        el = time.time() - t_start
        print(f"ep {e}: {len(frames)} plans | {n_done + 1}/{len(eps)} episodes, {el / 60:.1f} min, "
              f"eta {el / (n_done + 1) * (len(eps) - n_done - 1) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
