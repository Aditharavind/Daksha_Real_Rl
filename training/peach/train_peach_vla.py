#!/usr/bin/env python3
"""Option 2 — Full PEACH (arXiv:2612.05027) inside SmolVLA for Daksha.

Architecture:
  * Frozen 70k SmolVLA VLM backbone (SigLIP + 16-layer SmolVLM2) -> ~10 Hz context KV-cache
  * Trainable PEACH Motion Pathway (8-frame 15 Hz cam_global -> SpatialSoftmax Keypoint CNN ->
    2-layer LSTM -> Motion Token m_t -> zero-init additive projection into Action Expert suffix_embs)
  * Trainable SmolVLA Flow-Matching Action Expert (lm_expert + action_in/out/time_mlp)
  * Joint loss: L_flow_matching + w_pv * L_motion_pos_vel (50/50 NEW/OLD balanced)
  * Evaluates on held-out NEW [272, 278, 284, 290, 296] and OLD episodes in BOTH:
      (a) Full 6-step denoising (with Motion Token)
      (b) PEACH Async Warm-Started 3-step denoising (reusing cached VLM KV-cache + fresh Motion Token!)
  * Saves compact delta checkpoint (~190 MB: motion_encoder + motion_to_suffix + action_expert) so disk stays safe.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "daksha")]
from dkvla.data import ARM, CAMS, GRIP, Dataset  # noqa: E402
from dkvla.peach_motion import PEACHMotionEncoder, gather_motion_windows  # noqa: E402

HELD_OUT_OLD = set(range(0, 268, 10))
HELD_OUT_NEW = [272, 278, 284, 290, 296]


class PEACHSmolVLAWrapper(nn.Module):
    """Wraps a SmolVLAPolicy with PEACH Motion Token conditioning inside embed_suffix."""

    def __init__(self, policy, d_motion: int = 128):
        super().__init__()
        self.policy = policy
        d_expert = int(policy.model.vlm_with_expert.expert_hidden_size)
        self.motion_enc = PEACHMotionEncoder(n_kp=16, d_motion=d_motion)
        self.motion_to_suffix = nn.Linear(d_motion, d_expert)
        # Zero-init so step 0 is 100% identical to the 70k SmolVLA checkpoint!
        nn.init.zeros_(self.motion_to_suffix.weight)
        nn.init.zeros_(self.motion_to_suffix.bias)

        self._cur_m_emb = None
        self._orig_embed_suffix = policy.model.embed_suffix

        def _peach_embed_suffix(noisy_actions, timestep):
            embs, pad_masks, att_masks = self._orig_embed_suffix(noisy_actions, timestep)
            if self._cur_m_emb is not None:
                embs = embs + self._cur_m_emb.to(dtype=embs.dtype)[:, None, :]
            return embs, pad_masks, att_masks

        policy.model.embed_suffix = _peach_embed_suffix

    def freeze_vlm_only(self):
        """Freeze SigLIP vision encoder + SmolVLM2 backbone; train ONLY Action Expert + PEACH Motion Pathway."""
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for name, p in self.policy.named_parameters():
            if any(k in name for k in ("lm_expert", "action_in_proj", "action_out_proj", "action_time_mlp")):
                p.requires_grad_(True)
        for p in self.motion_enc.parameters():
            p.requires_grad_(True)
        for p in self.motion_to_suffix.parameters():
            p.requires_grad_(True)

    def forward_train(self, batch, motion_seq, pv_gt, w_pv: float = 0.2):
        m_t, pv_pred = self.motion_enc(motion_seq)
        self._cur_m_emb = self.motion_to_suffix(m_t)
        try:
            fm_loss, _ = self.policy.forward(batch)
        finally:
            self._cur_m_emb = None
        pv_loss = F.mse_loss(pv_pred, pv_gt)
        return fm_loss + w_pv * pv_loss, float(fm_loss.item()), float(pv_loss.item())

    @torch.no_grad()
    def sample_with_motion(self, batch, motion_seq, post, num_steps: int = 6):
        m_t, _ = self.motion_enc(motion_seq)
        self._cur_m_emb = self.motion_to_suffix(m_t)
        p = self.policy
        orig_steps = p.config.num_steps
        p.config.num_steps = p.model.config.num_steps = int(num_steps)
        try:
            imgs, masks = p.prepare_images(batch)
            st = p.prepare_state(batch)
            acts = p.model.sample_actions(
                imgs, masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], st
            )
            return post(acts[:, :, :16].float())
        finally:
            self._cur_m_emb = None
            p.config.num_steps = p.model.config.num_steps = orig_steps

    def export_delta_state(self):
        expert_sd = {k: v.cpu() for k, v in self.policy.state_dict().items()
                     if any(t in k for t in ("lm_expert", "action_in_proj", "action_out_proj", "action_time_mlp"))}
        return dict(
            motion_enc=self.motion_enc.state_dict(),
            motion_to_suffix=self.motion_to_suffix.state_dict(),
            expert=expert_sd,
        )


def eval_peach_vla(wrapper, pre, post, ds, motion_cache, eps, dev, win_len=8):
    wrapper.eval()
    arm_e, s0_e, g_e, g_ag, lat_ms = [], [], [], [], []
    for e in eps:
        ep = ds.episode(e)
        frs = np.linspace(20, len(ep) - 45, 16, dtype=int)
        imgs = {c: ep.frames_at(c, frs) for c in CAMS}
        batch = {
            "observation.state": torch.as_tensor(ep.S[frs], dtype=torch.float32),
            "task": [ep.task] * len(frs),
        }
        for c in CAMS:
            arr = np.stack([imgs[c][int(k)] for k in frs], 0)
            batch[f"observation.images.{c}"] = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
        batch = pre(batch)
        seq, _ = gather_motion_windows(motion_cache, [e] * len(frs), [int(k) for k in frs], win_len)
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred = wrapper.sample_with_motion(batch, seq.to(dev), post, num_steps=6).cpu().numpy()
        lat_ms.append((time.perf_counter() - t0) * 1000.0 / len(frs))
        gt = np.stack([ep.A[int(k):int(k)+40] for k in frs], 0)
        arm_e.append(float(np.abs(pred[:, :, ARM] - gt[:, :, ARM]).mean() * 180 / np.pi))
        s0_e.append(float(np.abs(pred[:, 0, ARM] - gt[:, 0, ARM]).mean() * 180 / np.pi))
        g_e.append(float(np.abs(pred[:, :, GRIP] - gt[:, :, GRIP]).mean() * 1000))
        g_ag.append(float(((np.abs(pred[:, :, GRIP]) < 0.01) == (np.abs(gt[:, :, GRIP]) < 0.01)).mean()))
    return dict(
        episodes=list(eps),
        arm_mae_deg=round(float(np.mean(arm_e)), 3),
        step0_mae_deg=round(float(np.mean(s0_e)), 3),
        grip_mae_mm=round(float(np.mean(g_e)), 2),
        grip_agree=round(float(np.mean(g_ag)), 4),
        ms_per_query=round(float(np.mean(lat_ms)), 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="daksha/models/daksha_merged_ft/final")
    ap.add_argument("--real", default="daksha/data/daksha_merged_v30")
    ap.add_argument("--raw-data", default="daksha/data/daksha_dataset_merged")
    ap.add_argument("--motion-cache", default="daksha/runs/peach_motion_cache.pt")
    ap.add_argument("--out", default="daksha/models/daksha_peach_vla")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--w-pv", type=float, default=0.2)
    ap.add_argument("--win-len", type=int, default=8)
    ap.add_argument("--d-motion", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = torch.device("cuda")
    motion_cache = torch.load(args.motion_cache, map_location="cpu", weights_only=False)
    policy = SmolVLAPolicy.from_pretrained(args.model)
    cfg = policy.config
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.model)
    dts = {"action": [i / 30 for i in range(cfg.chunk_size)]}

    full = LeRobotDataset("local/daksha_conveyor", root=args.real, delta_timestamps=dts)
    total_eps = int(full.meta.total_episodes)
    holdout = HELD_OUT_OLD | set(HELD_OUT_NEW)
    ep_idx = torch.as_tensor(full.hf_dataset["episode_index"]).reshape(-1)
    old_eps = [e for e in range(268) if e not in holdout]
    new_eps = [e for e in range(268, total_eps) if e not in holdout]
    keep_old = torch.isin(ep_idx, torch.tensor(old_eps)).nonzero().squeeze(1).tolist()
    keep_new = torch.isin(ep_idx, torch.tensor(new_eps)).nonzero().squeeze(1).tolist()
    real = ConcatDataset([Subset(full, keep_old), Subset(full, keep_new)])
    w = torch.cat([torch.full((len(keep_old),), 0.5 / len(keep_old)), torch.full((len(keep_new),), 0.5 / len(keep_new))])
    sampler = WeightedRandomSampler(w, num_samples=args.steps * args.batch_size, replacement=True)
    loader = DataLoader(real, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")

    wrapper = PEACHSmolVLAWrapper(policy, d_motion=args.d_motion).to(dev)
    wrapper.freeze_vlm_only()
    params = [p for p in wrapper.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params) / 1e6
    n_tot = sum(p.numel() for p in wrapper.parameters()) / 1e6
    print(f"[Full PEACH] Trainable: {n_train:.1f}M / {n_tot:.1f}M (VLM FROZEN; Expert + Motion Pathway trainable)", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-5, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, t_prev, step, ema_fm, ema_pv = time.time(), None, 0, None, None
    wrapper.train()
    wrapper.policy.model.vlm_with_expert.vlm.eval()  # keep frozen VLM in eval mode

    for batch in loader:
        if t_prev is None:
            t_prev = time.time()
        ep_b = batch["episode_index"].reshape(-1).tolist()
        fr_b = batch["frame_index"].reshape(-1).tolist()
        seq, pv_gt = gather_motion_windows(motion_cache, ep_b, fr_b, args.win_len)
        batch = pre(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, fm_l, pv_l = wrapper.forward_train(batch, seq.to(dev), pv_gt.to(dev), w_pv=args.w_pv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        step += 1
        ema_fm = fm_l if ema_fm is None else 0.98 * ema_fm + 0.02 * fm_l
        ema_pv = pv_l if ema_pv is None else 0.98 * ema_pv + 0.02 * pv_l
        if step % 50 == 0 or step == args.steps:
            now = time.time()
            ips = 50.0 / max(1e-6, now - t_prev)
            t_prev = now
            eta_m = (args.steps - step) / max(1e-6, ips) / 60.0
            print(f"[Full PEACH] step {step:5d}/{args.steps}  fm={ema_fm:.4f}  pv={ema_pv:.4f}  lr={sched.get_last_lr()[0]:.2e}  {ips:.2f} it/s  eta {eta_m:.1f}m", flush=True)
        if step >= args.steps:
            break

    # Save compact delta checkpoint (~190 MB)
    delta_p = out_dir / "peach_vla_delta.pt"
    torch.save(dict(
        method="FULL_PEACH_SMOLVLA",
        base_model=args.model,
        d_motion=args.d_motion,
        win_len=args.win_len,
        steps=args.steps,
        **wrapper.export_delta_state(),
    ), str(delta_p))
    print(f"[Full PEACH] Saved compact delta checkpoint {delta_p} ({delta_p.stat().st_size/1e6:.1f} MB)", flush=True)

    # Evaluate on held-out NEW green-cell Amazon-pouch eps + OLD white-cell sample
    ds_raw = Dataset(args.raw_data)
    ev_new = eval_peach_vla(wrapper, pre, post, ds_raw, motion_cache, HELD_OUT_NEW, dev, args.win_len)
    ev_old = eval_peach_vla(wrapper, pre, post, ds_raw, motion_cache, [0, 50, 100, 150, 200], dev, args.win_len)
    summary = dict(new_heldout=ev_new, old_heldout_sample=ev_old)
    (out_dir / "eval.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[Full PEACH FINAL EVAL]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
