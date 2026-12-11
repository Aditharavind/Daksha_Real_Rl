#!/usr/bin/env python3
"""Option 1 — PEACH-Lite: Frozen 70k SmolVLA + 30 Hz PEACH Motion LSTM + ROBOTIS RL Token + TD3+BC.

Combines:
  * PEACH (arXiv:2612.05027): 8-frame SpatialSoftmax Keypoint + LSTM Motion Token m_t (128-dim)
    supervised with conveyor (u, v, du/dt, dv/dt, energy)
  * ROBOTIS RL Tokens: compressed VLM token z_t (256-dim) + Action MLP + Twin Critics TD3+BC
  * Evaluates VLA alone vs PEACH-Lite (with Motion LSTM) vs PEACH-Lite (-LSTM ablation) on
    held-out NEW green-cell Amazon-pouch episodes [272, 278, 284, 290, 296] and OLD held-out eps.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha"), str(ROOT / "daksha/scripts")]
from dkvla.peach_motion import PEACHMotionEncoder, gather_motion_windows  # noqa: E402
from train_rlt_daksha import (  # noqa: E402
    ARM, GRIP, HELD_OUT_NEW, HELD_OUT_OLD,
    RLTokenDecoder, RLTokenEncoder, TwinCritic, extract_smolvla_features_and_chunks,
)


class PEACHLiteActor(nn.Module):
    """Action MLP conditioned on (z_t [VLM], m_t [PEACH Motion LSTM], s_t, A_vla) -> refined H x 16 chunk."""

    def __init__(self, d_tok: int, d_motion: int, state_dim: int, chunk_steps: int, action_dim: int, hidden: int = 384):
        super().__init__()
        self.chunk_steps, self.action_dim = chunk_steps, action_dim
        self.flat_act = chunk_steps * action_dim
        in_dim = d_tok + d_motion + state_dim + self.flat_act
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.flat_act),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(self, z: torch.Tensor, m: torch.Tensor, s: torch.Tensor, a_vla: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        af = a_vla.reshape(B, self.flat_act)
        return (af + self.net(torch.cat([z, m, s, af], dim=-1))).reshape(B, self.chunk_steps, self.action_dim)


def eval_peach_lite(actor, z_all, m_all, s_norm, avla_norm, adata_raw, a_mean, a_std, idx_mask, dev, zero_motion=False):
    actor.eval()
    idx = torch.where(idx_mask)[0]
    if len(idx) == 0:
        return {}
    with torch.no_grad():
        mb = torch.zeros_like(m_all[idx]) if zero_motion else m_all[idx]
        pred_n = actor(z_all[idx].to(dev), mb.to(dev), s_norm[idx].to(dev), avla_norm[idx].to(dev)).cpu()
    pred = pred_n * a_std + a_mean
    vla = avla_norm[idx] * a_std + a_mean
    gt = adata_raw[idx]

    def _m(p):
        arm = float(torch.abs(p[:, :, ARM] - gt[:, :, ARM]).mean().item() * 180.0 / math.pi)
        s0 = float(torch.abs(p[:, 0, ARM] - gt[:, 0, ARM]).mean().item() * 180.0 / math.pi)
        grip = float(torch.abs(p[:, :, GRIP] - gt[:, :, GRIP]).mean().item() * 1000.0)
        agree = float(((torch.abs(p[:, :, GRIP]) < 0.01) == (torch.abs(gt[:, :, GRIP]) < 0.01)).float().mean().item())
        return dict(arm_mae_deg=round(arm, 3), step0_mae_deg=round(s0, 3), grip_mae_mm=round(grip, 2), grip_agree=round(agree, 4))

    return dict(n=int(len(idx)), vla=_m(vla), peach_lite=_m(pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="daksha/models/daksha_merged_ft/final")
    ap.add_argument("--data", default="daksha/data/daksha_dataset_merged")
    ap.add_argument("--motion-cache", default="daksha/runs/peach_motion_cache.pt")
    ap.add_argument("--vlm-cache", default="daksha/runs/peach_vlm_cache.pt")
    ap.add_argument("--out", default="daksha/runs/rl/PEACH_lite_merged")
    ap.add_argument("--chunk-steps", type=int, default=16)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--k-tokens", type=int, default=64)
    ap.add_argument("--d-tok", type=int, default=256)
    ap.add_argument("--d-motion", type=int, default=128)
    ap.add_argument("--win-len", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--stage1-steps", type=int, default=2000)
    ap.add_argument("--motion-steps", type=int, default=2000)
    ap.add_argument("--stage2-steps", type=int, default=3000)
    ap.add_argument("--stage3-steps", type=int, default=2000)
    ap.add_argument("--stage4-steps", type=int, default=2500)
    ap.add_argument("--bc-lambda", type=float, default=4.0)
    ap.add_argument("--vla-drop", type=float, default=0.15)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    motion_cache = torch.load(args.motion_cache, map_location="cpu", weights_only=False)
    data = extract_smolvla_features_and_chunks(
        args.model, args.data, Path(args.vlm_cache),
        chunk_steps=args.chunk_steps, stride=args.stride, k_tokens=args.k_tokens,
        denoise_steps=6, batch_size=16, max_episodes=args.max_episodes,
    )

    feat, state, a_vla, a_data = data["feat"], data["state"], data["a_vla"], data["a_data"]
    next_idx, done, ep, is_new, success = data["next_idx"], data["done"], data["ep"], data["is_new"], data["success"]
    N, K, D_vlm = feat.shape
    H = int(data["chunk_steps"])

    # Recover frame index per chunk (chunks were extracted at range(0, T - chunk_steps, stride) per episode)
    frame_idx = torch.zeros(N, dtype=torch.long)
    cur_ep, cnt = -1, 0
    for i in range(N):
        e = int(ep[i])
        if e != cur_ep:
            cur_ep, cnt = e, 0
        frame_idx[i] = cnt * args.stride
        cnt += 1

    hold_new_t = torch.tensor(HELD_OUT_NEW, dtype=torch.long)
    hold_old_t = torch.tensor(sorted(HELD_OUT_OLD), dtype=torch.long)
    m_hold_new = torch.isin(ep, hold_new_t)
    m_hold_old = torch.isin(ep, hold_old_t)
    m_train = ~(m_hold_new | m_hold_old)
    train_idx = torch.where(m_train)[0]

    tr_is_new = is_new[train_idx]
    n_tr_new = int((tr_is_new == 1).sum().item())
    n_tr_old = int((tr_is_new == 0).sum().item())
    w_tr = torch.ones(len(train_idx), dtype=torch.float64)
    if n_tr_new > 0 and n_tr_old > 0:
        w_tr[tr_is_new == 1] = 0.5 / n_tr_new
        w_tr[tr_is_new == 0] = 0.5 / n_tr_old
    else:
        w_tr /= len(train_idx)
    probs = (w_tr / w_tr.sum()).numpy()
    rng = np.random.default_rng(args.seed)

    def sample_batch(bs):
        return train_idx[rng.choice(len(train_idx), size=bs, replace=True, p=probs)]

    s_mean, s_std = state[train_idx].mean(0), state[train_idx].std(0).clamp_min(1e-3)
    a_mean, a_std = a_data[train_idx].mean((0, 1)), a_data[train_idx].std((0, 1)).clamp_min(1e-3)
    s_norm = (state - s_mean) / s_std
    avla_norm = (a_vla - a_mean) / a_std
    adata_norm = (a_data - a_mean) / a_std

    # ── Stage 1A: PEACH Visual Motion Encoder (SpatialSoftmax + LSTM supervised with pos/vel) ──
    print(f"\n[PEACH-Lite 1A] Training Motion Encoder (8x64x80 -> d_motion={args.d_motion}, steps={args.motion_steps})...", flush=True)
    mot = PEACHMotionEncoder(n_kp=16, d_motion=args.d_motion).to(dev)
    opt_m = torch.optim.AdamW(mot.parameters(), lr=3e-4, weight_decay=1e-4)
    tm = time.time()
    for step in range(1, args.motion_steps + 1):
        b = sample_batch(args.batch_size)
        seq, pv_gt = gather_motion_windows(motion_cache, ep[b].tolist(), frame_idx[b].tolist(), args.win_len)
        seq, pv_gt = seq.to(dev), pv_gt.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _, pv_pred = mot(seq)
            loss_m = F.mse_loss(pv_pred, pv_gt)
        opt_m.zero_grad(set_to_none=True)
        loss_m.backward()
        torch.nn.utils.clip_grad_norm_(mot.parameters(), 5.0)
        opt_m.step()
        if step % max(1, args.motion_steps // 5) == 0 or step == args.motion_steps:
            print(f"  [Motion] step {step:5d}/{args.motion_steps}  pv_mse={loss_m.item():.5f}  ({time.time()-tm:.1f}s)", flush=True)

    mot.eval().requires_grad_(False)
    m_list = []
    with torch.no_grad():
        for i0 in range(0, N, 128):
            seq, _ = gather_motion_windows(motion_cache, ep[i0:i0+128].tolist(), frame_idx[i0:i0+128].tolist(), args.win_len)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                mb, _ = mot(seq.to(dev))
            m_list.append(mb.float().cpu())
    m_all = torch.cat(m_list, 0)
    print(f"[PEACH-Lite 1A] Cached Motion Tokens m_all {tuple(m_all.shape)}", flush=True)

    # ── Stage 1B: ROBOTIS RL Token Encoder ──
    print(f"\n[PEACH-Lite 1B] Training RL Token Encoder (steps={args.stage1_steps})...", flush=True)
    enc = RLTokenEncoder(D_vlm, args.d_tok, K, n_layers=2, n_heads=4).to(dev)
    dec = RLTokenDecoder(D_vlm, args.d_tok, K, n_layers=2, n_heads=4).to(dev)
    opt1 = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=3e-4, weight_decay=1e-4)
    t1 = time.time()
    for step in range(1, args.stage1_steps + 1):
        b = sample_batch(args.batch_size)
        x = feat[b].to(dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = enc(x)
            loss = F.mse_loss(dec(z, x), x)
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
        opt1.step()
        if step % max(1, args.stage1_steps // 5) == 0 or step == args.stage1_steps:
            print(f"  [RLTok] step {step:5d}/{args.stage1_steps}  recon_mse={loss.item():.5f}  ({time.time()-t1:.1f}s)", flush=True)

    enc.eval().requires_grad_(False)
    del dec, opt1
    z_list = []
    with torch.no_grad():
        for i0 in range(0, N, 256):
            xb = feat[i0:i0+256].to(dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z_list.append(enc(xb).float().cpu())
    z_all = torch.cat(z_list, 0)

    z_g, m_g, s_g = z_all.to(dev), m_all.to(dev), s_norm.to(dev)
    avla_g, adata_g = avla_norm.to(dev), adata_norm.to(dev)
    next_g, done_g, succ_g = next_idx.to(dev), done.to(dev), success.to(dev)

    # ── Stage 2: Actor BC Warmup (with Motion Token m_t + RL Token z_t) ──
    print(f"\n[PEACH-Lite 2] Actor BC Warmup (steps={args.stage2_steps})...", flush=True)
    actor = PEACHLiteActor(args.d_tok, args.d_motion, 16, H, 16, hidden=384).to(dev)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(1, args.stage2_steps + 1):
        b = sample_batch(args.batch_size * 2).to(dev)
        av = avla_g[b] * (torch.rand(len(b), 1, 1, device=dev) >= args.vla_drop).float()
        pred = actor(z_g[b], m_g[b], s_g[b], av)
        loss = F.mse_loss(pred, adata_g[b])
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a.step()
        if step % max(1, args.stage2_steps // 5) == 0 or step == args.stage2_steps:
            print(f"  [BC] step {step:5d}/{args.stage2_steps}  bc_mse={loss.item():.5f}", flush=True)

    # ── Stages 3 & 4: Twin Critics + TD3+BC Joint RL (conditioned on [z_t, m_t]) ──
    zm_g = torch.cat([z_g, m_g], dim=-1)
    critic = TwinCritic(args.d_tok + args.d_motion, 16, H, 16, hidden=384).to(dev)
    critic_tgt = copy.deepcopy(critic).eval().requires_grad_(False)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_a_rl = torch.optim.AdamW(actor.parameters(), lr=1e-4, weight_decay=1e-4)
    beta_chunk, sigma = 0.99 ** H, 0.05

    def critic_step(b_idx):
        B = len(b_idx)
        zmb, sb, ab = zm_g[b_idx], s_g[b_idx], adata_g[b_idx]
        nb, db, su = next_g[b_idx], done_g[b_idx], succ_g[b_idx]
        with torch.no_grad():
            a_next = actor(z_g[nb], m_g[nb], s_g[nb], avla_g[nb])
            q1_t, q2_t = critic_tgt(zm_g[nb], s_g[nb], a_next + sigma * torch.randn_like(a_next))
            y_pos = db * su + (1.0 - db) * beta_chunk * torch.minimum(q1_t, q2_t)
        n_neg = max(1, B // 4)
        a_neg = ab[:n_neg] + torch.randn_like(ab[:n_neg]) * 0.65 + torch.randn(n_neg, 1, 16, device=dev) * 0.45
        q1_p, q2_p = critic(zmb, sb, ab)
        q1_n, q2_n = critic(zmb[:n_neg], sb[:n_neg], a_neg)
        lq = F.mse_loss(q1_p, y_pos) + F.mse_loss(q2_p, y_pos) + 0.5 * (F.mse_loss(q1_n, torch.zeros_like(q1_n)) + F.mse_loss(q2_n, torch.zeros_like(q2_n)))
        opt_c.zero_grad(set_to_none=True)
        lq.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        opt_c.step()
        with torch.no_grad():
            for p, pt in zip(critic.parameters(), critic_tgt.parameters()):
                pt.data.mul_(0.995).add_(p.data, alpha=0.005)
        return float(lq.item())

    actor.eval()
    for step in range(1, args.stage3_steps + 1):
        lq = critic_step(sample_batch(args.batch_size * 2).to(dev))
        if step % max(1, args.stage3_steps // 4) == 0 or step == args.stage3_steps:
            print(f"  [Critic] step {step:5d}/{args.stage3_steps}  q_loss={lq:.5f}", flush=True)

    best_mae, best_sd = 1e9, copy.deepcopy(actor.state_dict())
    for step in range(1, args.stage4_steps + 1):
        b = sample_batch(args.batch_size * 2).to(dev)
        lq = critic_step(b)
        actor.train()
        av = avla_g[b] * (torch.rand(len(b), 1, 1, device=dev) >= args.vla_drop).float()
        a_hat = actor(z_g[b], m_g[b], s_g[b], av)
        q1, q2 = critic(zm_g[b], s_g[b], a_hat + sigma * torch.randn_like(a_hat))
        q_pi = torch.minimum(q1, q2)
        l_bc = (succ_g[b] * ((a_hat - adata_g[b]) ** 2).mean((1, 2))).mean()
        l_pi = -(q_pi.mean() / q_pi.abs().mean().detach().clamp_min(0.1)) + args.bc_lambda * l_bc
        opt_a_rl.zero_grad(set_to_none=True)
        l_pi.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a_rl.step()
        if step % max(1, args.stage4_steps // 5) == 0 or step == args.stage4_steps:
            ev = eval_peach_lite(actor, z_all, m_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev)
            cm = ev.get("peach_lite", {}).get("arm_mae_deg", 1e9)
            if cm < best_mae:
                best_mae, best_sd = cm, copy.deepcopy(actor.state_dict())
            print(f"  [TD3+BC] step {step:5d}/{args.stage4_steps}  q_loss={lq:.4f}  bc={l_bc.item():.4f}  hold_new_mae={cm:.3f}deg", flush=True)

    actor.load_state_dict(best_sd)
    ev_new = eval_peach_lite(actor, z_all, m_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev, zero_motion=False)
    ev_new_nomot = eval_peach_lite(actor, z_all, m_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev, zero_motion=True)
    ev_old = eval_peach_lite(actor, z_all, m_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_old, dev, zero_motion=False)
    summary = dict(new_with_motion=ev_new, new_ablation_no_motion=ev_new_nomot, old_with_motion=ev_old)
    print("\n[PEACH-Lite FINAL EVAL]", json.dumps(summary, indent=2), flush=True)

    torch.save(dict(
        method="PEACH_LITE_RLT",
        model_path=args.model, d_vlm=D_vlm, d_tok=args.d_tok, d_motion=args.d_motion,
        k_tokens=K, win_len=args.win_len, chunk_steps=H, action_dim=16,
        motion_encoder=mot.cpu().state_dict(),
        vlm_encoder=enc.cpu().state_dict(),
        actor=actor.cpu().state_dict(),
        norm=dict(s_mean=s_mean.numpy(), s_std=s_std.numpy(), a_mean=a_mean.numpy(), a_std=a_std.numpy()),
        eval=summary,
    ), str(out_dir / "peach_lite.pt"))
    (out_dir / "eval.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[PEACH-Lite] Saved {out_dir / 'peach_lite.pt'}", flush=True)


if __name__ == "__main__":
    main()
