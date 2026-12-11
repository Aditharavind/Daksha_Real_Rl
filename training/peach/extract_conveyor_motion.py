#!/usr/bin/env python3
"""Extract 15 Hz downsampled cam_global workspace crops (64x80x3 uint8) and smoothed
2D conveyor/parcel foreground motion supervision (u, v, du/dt, dv/dt, energy) across all
298 real episodes of daksha_dataset_merged for PEACH Option 1 & Option 2.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]
from dkvla.data import Dataset  # noqa: E402


def _process_ep(args):
    data_root, e, stride, out_h, out_w = args
    ds = Dataset(data_root)
    ep = ds.episode(e)
    vid = ep.video("cam_global")
    frames = []
    with av.open(str(vid)) as c:
        for k, fr in enumerate(c.decode(video=0)):
            if k % stride == 0:
                img = fr.to_ndarray(format="rgb24")
                # Crop lower workspace (y in [80, 480], full x) where conveyor + handover live
                crop = img[80:480, :, :]
                # Fast area downsample to (out_h, out_w)
                t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float()
                small = F.interpolate(t, size=(out_h, out_w), mode="area")[0].permute(1, 2, 0).byte().numpy()
                frames.append(small)
    arr = np.stack(frames, axis=0)  # (M, H, W, 3) uint8

    # Temporal median background subtraction -> foreground motion centroid (u, v) + velocity (du, dv)
    f = arr.astype(np.float32) / 255.0
    bg = np.median(f, axis=0, keepdims=True)
    diff = np.abs(f - bg).mean(axis=-1)  # (M, H, W)
    # Focus weight on moving foreground above noise floor
    w = np.clip(diff - 0.08, 0.0, None) ** 2
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, out_h), np.linspace(-1.0, 1.0, out_w), indexing="ij")
    w_sum = w.sum(axis=(1, 2)) + 1e-6
    u = (w * xx[None]).sum(axis=(1, 2)) / w_sum
    v = (w * yy[None]).sum(axis=(1, 2)) / w_sum
    energy = np.clip(diff.mean(axis=(1, 2)) * 5.0, 0.0, 2.0)

    # Smooth (u, v) with 5-tap kernel and compute velocity (du/dt, dv/dt) at 15 Hz
    ker = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    def _sm(x):
        if len(x) < 5:
            return x.astype(np.float32)
        p = np.pad(x, 2, mode="edge")
        return np.convolve(p, ker, mode="valid").astype(np.float32)

    u_s, v_s = _sm(u), _sm(v)
    dt = stride / 30.0
    du = np.gradient(u_s, dt).astype(np.float32)
    dv = np.gradient(v_s, dt).astype(np.float32)
    pv = np.stack([u_s, v_s, np.clip(du, -3.0, 3.0), np.clip(dv, -3.0, 3.0), energy.astype(np.float32)], axis=-1)
    return e, arr, pv, len(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="daksha/data/daksha_dataset_merged")
    ap.add_argument("--out", default="daksha/runs/peach_motion_cache.pt")
    ap.add_argument("--stride", type=int, default=2, help="2 = 15 Hz from 30 Hz videos")
    ap.add_argument("--h", type=int, default=64)
    ap.add_argument("--w", type=int, default=80)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    ds = Dataset(args.data)
    n_eps = int(ds.info["total_episodes"])
    t0 = time.time()
    print(f"[PEACH motion] Extracting {n_eps} eps @ stride={args.stride} ({args.h}x{args.w}) with {args.workers} workers...", flush=True)

    jobs = [(args.data, e, args.stride, args.h, args.w) for e in range(n_eps)]
    frames_by_ep = [None] * n_eps
    pv_by_ep = [None] * n_eps
    lens = [0] * n_eps

    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (e, arr, pv, L) in enumerate(ex.map(_process_ep, jobs, chunksize=4), 1):
            frames_by_ep[e] = torch.from_numpy(arr)
            pv_by_ep[e] = torch.from_numpy(pv)
            lens[e] = L
            if i % 60 == 0 or i == n_eps:
                print(f"  done {i}/{n_eps} eps ({time.time()-t0:.1f}s)", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(stride=args.stride, h=args.h, w=args.w, lens=lens, frames=frames_by_ep, pv=pv_by_ep), str(out_p))
    mb = out_p.stat().st_size / 1e6
    print(f"[PEACH motion] Saved {out_p} ({mb:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
