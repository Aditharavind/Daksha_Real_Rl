"""System identification of the real Daksha arms from the recorded demos (state vs commanded action at 30 Hz).

Arm joint j (14):  q[t+1] = q[t] + alpha_j * (a[t - d_j] - q[t]) + b_j          (least squares, grid over delay d)
Gripper g (2):     q[t+1] = q[t] + clip(alpha_g * (a[t - d_g] - q[t]), -r_g, r_g), clamped to the recorded stroke
                   (grid search over d, alpha, r; open-loop simulation error)

Writes daksha/runs/sysid.json, used by the replay world (dkvla/replay_env.py).

    python daksha/scripts/sysid.py --episodes 80
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]

from dkvla.data import ARM, GRIP, NAMES, Dataset   # noqa: E402

DEG = 180 / np.pi


def open_loop_arm(S, A, d, al, b):
    q = S[0].copy()
    out = np.empty_like(S)
    for t in range(len(S)):
        out[t] = q
        a = A[max(t - d, 0)]
        q = q + al * (a - q) + b
    return out


def open_loop_grip(s0, a, d, al, r, lo, hi):
    """vectorised over a parameter grid: d, al, r are (P,) arrays; a is (T,) -> (P, T)"""
    T = len(a)
    q = np.full(len(al), s0, np.float64)
    out = np.empty((len(al), T))
    idx = np.arange(T)
    for t in range(T):
        out[:, t] = q
        at = a[np.maximum(t - d, 0)]
        q = np.clip(q + np.clip(al * (at - q), -r, r), lo, hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "daksha/data/daksha_conveyor_dataset"))
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--out", default=str(ROOT / "daksha/runs/sysid.json"))
    a = ap.parse_args()
    ds = Dataset(a.data)
    eps = [ds.episode(int(i)) for i in np.linspace(0, ds.n_episodes - 1, a.episodes).astype(int)]
    eps = [e for e in eps if not e.glitch().any()]
    print(f"{len(eps)} episodes")

    res = {"names": NAMES, "arm": {}, "grip": {}}
    # ---------------- arm joints: least squares per delay
    for j in ARM:
        best = None
        for d in range(0, 10):
            X, Y = [], []
            for e in eps:
                S, A = e.S[:, j].astype(np.float64), e.A[:, j].astype(np.float64)
                t = np.arange(d, len(S) - 1)
                X.append(np.stack([A[t - d] - S[t], np.ones(len(t))], 1))
                Y.append(S[t + 1] - S[t])
            X, Y = np.concatenate(X), np.concatenate(Y)
            (al, b), *_ = np.linalg.lstsq(X, Y, rcond=None)
            rmse = float(np.sqrt(np.mean((X @ np.array([al, b]) - Y) ** 2)))
            if best is None or rmse < best[3]:
                best = (d, float(al), float(b), rmse)
        d, al, b, rmse = best
        ol = []
        for e in eps[:20]:
            S, A = e.S[:, j].astype(np.float64), e.A[:, j].astype(np.float64)
            q = open_loop_arm(S[:, None], A[:, None], d, al, b)[:, 0]
            ol.append(np.abs(q - S).mean())
        res["arm"][NAMES[j]] = dict(delay=d, alpha=al, bias=b, one_step_rmse=rmse, open_loop_err_deg=float(np.mean(ol) * DEG))
        print(f"{NAMES[j]:>3}: delay {d}  alpha {al:.3f}  bias {b * 1e3:+.2f} mrad/tick  open-loop {np.mean(ol) * DEG:.2f} deg")

    # ---------------- grippers: grid search on open-loop simulation
    D, AL, R = np.meshgrid(np.arange(0, 9), np.linspace(0.1, 0.8, 15), np.linspace(0.002, 0.012, 11), indexing="ij")
    D, AL, R = D.ravel(), AL.ravel(), R.ravel()
    for g in GRIP:
        lo = float(min(e.S[:, g].min() for e in eps))
        hi = float(max(e.S[:, g].max() for e in eps))
        err = np.zeros(len(D))
        for e in eps[:30]:
            s, act = e.S[:, g].astype(np.float64), e.A[:, g].astype(np.float64)
            err += np.abs(open_loop_grip(s[0], act, D, AL, R, lo, hi) - s[None]).mean(1)
        err /= len(eps[:30])
        k = int(np.argmin(err))
        res["grip"][NAMES[g]] = dict(delay=int(D[k]), alpha=float(AL[k]), rate=float(R[k]), lo=lo, hi=hi,
                                     open_loop_err_mm=float(err[k] * 1e3))
        print(f"{NAMES[g]:>3}: delay {D[k]}  alpha {AL[k]:.2f}  rate {R[k] * 1e3:.1f} mm/tick  stroke [{lo * 1e3:.1f}, "
              f"{hi * 1e3:.1f}] mm  open-loop {err[k] * 1e3:.2f} mm")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
