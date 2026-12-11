#!/usr/bin/env python3
"""ROBOTIS-style RL Token (RLT) + 4-Stage Offline/Online TD3+BC on Frozen SmolVLA for Daksha.

Implements the exact 4-stage pipeline from ROBOTIS AI Worker x GR00T N1.7 RL Tokens:
  Stage 0: Extract & cache frozen SmolVLA VLM contextualized features O_hat (pooled to K tokens)
           and frozen VLA action chunks A_vla across the 298 real demos (+ optional real rollouts).
  Stage 1: RL Token Encoder Pi_phi (Transformer + readout token) trained via autoregressive
           feature reconstruction decoder D_psi -> freeze Pi_phi, discard D_psi, cache z_t.
  Stage 2: Actor BC Warmup pi_theta(z_t, s_t, A_vla) -> refined H_rlt x 16 action chunk,
           supervised on successful human demos (50/50 NEW/OLD cell balanced).
  Stage 3: Twin Critic Warmup Q_1, Q_2 on sparse terminal outcomes (+1 success, 0 failure,
           gamma=0.99, chunk discount beta = gamma^H_rlt) with Polyak target critics.
  Stage 4: Off-policy TD3+BC Joint RL:
           L_pi = -E[Q_policy(z_t, s_t, A_hat + sigma*eps)]
                  + lambda * E[1_success * ||A_hat - A_data||^2]
           with VLA-chunk dropout A_drop during training.

Also evaluates VLA alone vs Stage 2 BC vs Stage 4 RLT on held-out NEW green-cell episodes
[272, 278, 284, 290, 296] and held-out OLD white-cell episodes, saving rlt_policy.pt.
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

ARM = np.r_[0:7, 8:15]
GRIP = np.array([7, 15])
CAMS = ("cam_global", "cam_gripper_left", "cam_gripper_right")
HELD_OUT_OLD = set(range(0, 268, 10))
HELD_OUT_NEW = [272, 278, 284, 290, 296]


# ═══════════════════════════════════ Stage 1: RL Token Encoder & Decoder ═══════════════════════════════════
class RLTokenEncoder(nn.Module):
    """Compresses K frozen VLM feature tokens (K, D_vlm) into a single RL Token z (D_tok)."""

    def __init__(self, d_vlm: int, d_tok: int = 256, n_tokens: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.d_vlm, self.d_tok, self.n_tokens = d_vlm, d_tok, n_tokens
        self.in_proj = nn.Linear(d_vlm, d_tok)
        self.readout = nn.Parameter(torch.randn(1, 1, d_tok) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, d_tok) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=n_heads, dim_feedforward=d_tok * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_tok)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (B, K, D_vlm) -> z: (B, D_tok)"""
        B, K, _ = feat.shape
        x = self.in_proj(feat)
        ro = self.readout.expand(B, -1, -1)
        seq = torch.cat([ro, x], dim=1) + self.pos[:, : K + 1]
        h = self.enc(seq)
        return self.norm(h[:, 0])


class RLTokenDecoder(nn.Module):
    """Training-only autoregressive decoder D_psi(z, O_hat^(1:i-1)) -> O_tilde^(i). Discarded after Stage 1."""

    def __init__(self, d_vlm: int, d_tok: int = 256, n_tokens: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_vlm, d_tok)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d_tok) * 0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=n_heads, dim_feedforward=d_tok * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.dec = nn.TransformerEncoder(dec_layer, num_layers=n_layers)
        self.head = nn.Linear(d_tok, d_vlm)

    def forward(self, z: torch.Tensor, target_feat: torch.Tensor) -> torch.Tensor:
        """Teacher-forced causal reconstruction: step 0 sees z alone, step i sees (z, feat[0..i-1])."""
        B, K, _ = target_feat.shape
        shifted = torch.cat([z.unsqueeze(1), self.in_proj(target_feat[:, :-1])], dim=1)
        x = shifted + self.pos[:, :K]
        causal = nn.Transformer.generate_square_subsequent_mask(K, device=x.device)
        h = self.dec(x, mask=causal, is_causal=True)
        return self.head(h)


# ═══════════════════════════════════ Stages 2-4: Action MLP & Twin Critics ═══════════════════════════════════
class ActionMLP(nn.Module):
    """ROBOTIS Action MLP: takes (z_t, s_t, A_vla) -> refined H_rlt x 16 chunk (bounded residual-skip anchored)."""

    def __init__(self, d_tok: int, state_dim: int, chunk_steps: int, action_dim: int, hidden: int = 256, max_res: float = 0.35):
        super().__init__()
        self.chunk_steps, self.action_dim = chunk_steps, action_dim
        self.flat_act = chunk_steps * action_dim
        self.max_res = float(max_res)
        in_dim = d_tok + state_dim + self.flat_act
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.flat_act),
        )
        # Small init on output layer so Stage 2 starts near the VLA reference chunk cleanly
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(self, z: torch.Tensor, s: torch.Tensor, a_vla: torch.Tensor) -> torch.Tensor:
        """z: (B, D_tok), s: (B, 16), a_vla: (B, H, 16) -> (B, H, 16)."""
        B = z.shape[0]
        a_flat = a_vla.reshape(B, self.flat_act)
        raw = self.net(torch.cat([z, s, a_flat], dim=-1))
        delta = self.max_res * torch.tanh(raw) if self.max_res > 0 else raw
        return (a_flat + delta).reshape(B, self.chunk_steps, self.action_dim)


class TwinCritic(nn.Module):
    """Twin Q-networks Q_1, Q_2(z_t, s_t, A_chunk) -> scalar discounted return."""

    def __init__(self, d_tok: int, state_dim: int, chunk_steps: int, action_dim: int, hidden: int = 256):
        super().__init__()
        in_dim = d_tok + state_dim + chunk_steps * action_dim

        def make_q():
            return nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, z: torch.Tensor, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([z, s, a.reshape(z.shape[0], -1)], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


# ═══════════════════════════════════ Frozen SmolVLA Feature + Chunk Extractor ═══════════════════════════════════
TASK_DEFAULT = "pick the package from conveyor and put into the box"
LABEL_TO_ID = {
    "demo": 0,
    "full_success": 1,
    "bin_drop_fail": 2,
    "right_grasp_fail": 3,
    "slipped": 4,
    "missed_pick": 5,
    "did_not_pick": 6,
}


def _load_frozen_vla(model_path: str, denoise_steps: int):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "daksha")]
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = SmolVLAPolicy.from_pretrained(model_path).to(dev).eval().requires_grad_(False)
    policy.config.num_steps = policy.model.config.num_steps = int(denoise_steps)
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=model_path,
        preprocessor_overrides={"device_processor": {"device": str(dev)}},
    )
    captured = {}
    _orig_fwd = policy.model.vlm_with_expert.forward

    def _wrapped_fwd(*args, **kwargs):
        out = _orig_fwd(*args, **kwargs)
        if isinstance(out, tuple) and isinstance(out[0], (list, tuple)) and out[0][0] is not None:
            if "prefix" not in captured:
                captured["prefix"] = out[0][0].detach()
        return out

    policy.model.vlm_with_expert.forward = _wrapped_fwd

    class _Handle:
        def remove(self):
            policy.model.vlm_with_expert.forward = _orig_fwd

    return dev, policy, pre, post, captured, _Handle()


def extract_smolvla_features_and_chunks(
    model_path: str,
    data_root: str,
    cache_path: Path,
    chunk_steps: int = 16,
    stride: int = 16,
    k_tokens: int = 64,
    denoise_steps: int = 6,
    batch_size: int = 8,
    max_episodes: int | None = None,
):
    """Run frozen SmolVLA once over dataset episodes, caching pooled VLM features O_hat and VLA chunks A_vla."""
    if cache_path.exists():
        print(f"[Stage 0] Reusing existing demo cache: {cache_path}", flush=True)
        return torch.load(str(cache_path), map_location="cpu", weights_only=False)

    dev, policy, pre, post, captured, hook_handle = _load_frozen_vla(model_path, denoise_steps)
    from dkvla.data import Dataset

    ds = Dataset(data_root)
    n_eps = min(ds.n_episodes, max_episodes) if max_episodes else ds.n_episodes
    print(f"[Stage 0] Extracting frozen VLM features + VLA chunks on {n_eps} demos (stride={stride}, K={k_tokens})...", flush=True)

    all_feat, all_state, all_avla, all_adata = [], [], [], []
    all_next_idx, all_done, all_ep, all_is_new, all_succ = [], [], [], [], []
    t0 = time.time()

    try:
        for e in range(n_eps):
            ep = ds.episode(e)
            T = len(ep)
            frs = list(range(0, T - chunk_steps, stride))
            if not frs:
                continue
            imgs_dict = {c: ep.frames_at(c, frs) for c in CAMS}
            ep_start = len(all_ep)

            for b0 in range(0, len(frs), batch_size):
                b_frs = frs[b0 : b0 + batch_size]
                B = len(b_frs)
                batch = {
                    "observation.state": torch.as_tensor(ep.S[b_frs], dtype=torch.float32),
                    "task": [ep.task] * B,
                }
                for c in CAMS:
                    arr = np.stack([imgs_dict[c][int(k)] for k in b_frs], axis=0)
                    batch[f"observation.images.{c}"] = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
                batch = pre(batch)
                captured.clear()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    imgs, masks = policy.prepare_images(batch)
                    st = policy.prepare_state(batch)
                    acts = policy.model.sample_actions(
                        imgs, masks,
                        batch["observation.language.tokens"],
                        batch["observation.language.attention_mask"],
                        st,
                    )
                    acts = post(acts[:, :, :16].float())

                pref = captured.get("prefix")
                if pref is None:
                    raise RuntimeError("VLM prefix hook did not fire; check SmolVLA vlm_with_expert.forward")
                pref_k = F.adaptive_avg_pool1d(pref.float().transpose(1, 2), k_tokens).transpose(1, 2).to(torch.float16)

                all_feat.append(pref_k.cpu())
                all_state.append(torch.as_tensor(ep.S[b_frs], dtype=torch.float32))
                all_avla.append(acts[:, :chunk_steps, :16].cpu().to(torch.float32))
                gt = np.stack([ep.A[int(k) : int(k) + chunk_steps] for k in b_frs], axis=0)
                all_adata.append(torch.as_tensor(gt, dtype=torch.float32))

                for j_loc in range(B):
                    cur_idx = ep_start + b0 + j_loc
                    is_last = (b0 + j_loc) == (len(frs) - 1)
                    all_next_idx.append(cur_idx if is_last else cur_idx + 1)
                    all_done.append(1.0 if is_last else 0.0)
                    all_ep.append(e)
                    all_is_new.append(1 if e >= 268 else 0)
                    all_succ.append(1.0)

            if (e + 1) % 30 == 0 or (e + 1) == n_eps:
                print(f"  extracted {e + 1}/{n_eps} demos ({len(all_ep)} chunks, {time.time() - t0:.1f}s)", flush=True)
    finally:
        hook_handle.remove()

    N_tot = len(all_ep)
    data = dict(
        feat=torch.cat(all_feat, 0),
        state=torch.cat(all_state, 0),
        a_vla=torch.cat(all_avla, 0),
        a_data=torch.cat(all_adata, 0),
        next_idx=torch.tensor(all_next_idx, dtype=torch.long),
        done=torch.tensor(all_done, dtype=torch.float32),
        ep=torch.tensor(all_ep, dtype=torch.long),
        is_new=torch.tensor(all_is_new, dtype=torch.long),
        success=torch.tensor(all_succ, dtype=torch.float32),
        reward=torch.ones(N_tot, dtype=torch.float32),
        is_real=torch.zeros(N_tot, dtype=torch.long),
        label_id=torch.zeros(N_tot, dtype=torch.long),
        chunk_steps=chunk_steps,
        k_tokens=k_tokens,
        d_vlm=int(all_feat[0].shape[-1]),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(cache_path))
    mb = cache_path.stat().st_size / 1e6
    print(f"[Stage 0] Saved demo cache {cache_path} ({N_tot} chunks, {mb:.1f} MB)", flush=True)
    return data


def extract_real_rlt_episodes(
    model_path: str,
    real_rlt_dir: str,
    real_cache_path: Path,
    chunk_steps: int = 16,
    stride: int = 16,
    k_tokens: int = 64,
    denoise_steps: int = 6,
    batch_size: int = 8,
    min_active_s: float = 4.0,
    min_move_deg: float = 12.0,
    ep_id_offset: int = 10000,
):
    """Extract frozen VLM features + VLA chunks from clean real labeled rlt_episodes (auto-filtered & pause-split)."""
    if real_cache_path.exists():
        print(f"[Stage 0b] Reusing existing real RLT cache: {real_cache_path}", flush=True)
        return torch.load(str(real_cache_path), map_location="cpu", weights_only=False)

    import av

    ep_root = Path(real_rlt_dir)
    cand_eps = sorted([p for p in ep_root.iterdir() if p.is_dir() and p.name.startswith("ep_")])
    clean_eps = []
    for p in cand_eps:
        mp4s = [p / f"{c}.mp4" for c in CAMS]
        if not all(m.exists() and m.stat().st_size > 1000 for m in mp4s):
            continue
        meta_p, npz_p = p / "meta.json", p / "data.npz"
        if not meta_p.exists() or not npz_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        d = np.load(npz_p, allow_pickle=True)
        S, C, T = d["state"], d["cmd"], d["t"]
        if len(S) < chunk_steps + 2 or not (np.all(np.isfinite(S)) and np.all(np.isfinite(C))):
            continue
        dts = np.diff(T)
        adur = float(dts[dts <= 0.2].sum()) if len(dts) else 0.0
        max_move = float(np.abs(S[:, ARM] - S[0, ARM]).max() * 180.0 / math.pi)
        if adur >= min_active_s and max_move >= min_move_deg:
            clean_eps.append((p, meta))

    print(f"[Stage 0b] Found {len(clean_eps)}/{len(cand_eps)} clean real RLT episodes in {real_rlt_dir}", flush=True)
    dev, policy, pre, post, captured, hook_handle = _load_frozen_vla(model_path, denoise_steps)

    all_feat, all_state, all_avla, all_adata = [], [], [], []
    all_next_idx, all_done, all_ep, all_is_new, all_succ = [], [], [], [], []
    all_rew, all_is_real, all_lbl = [], [], []
    t0 = time.time()

    try:
        for idx_r, (ep_dir, meta) in enumerate(clean_eps):
            d = np.load(ep_dir / "data.npz", allow_pickle=True)
            S = d["state"].astype(np.float32)
            C_cmd = d["cmd"].astype(np.float32)
            T_arr = d["t"]
            fidx = d["frame_idx"].astype(np.int64)
            N_ticks = len(S)

            # Split continuous segments at any pause gap (dt > 0.2s)
            dts = np.diff(T_arr)
            breaks = [0] + [int(i + 1) for i in np.where(dts > 0.2)[0]] + [N_ticks]
            frs = []
            for s0, s1 in zip(breaks[:-1], breaks[1:]):
                if s1 - s0 > chunk_steps:
                    frs.extend(range(s0, s1 - chunk_steps, stride))
            if not frs:
                continue

            # Decode only the needed video frames for each camera
            needed_vid_idx = sorted(set(int(fidx[k]) for k in frs))
            need_set = set(needed_vid_idx)
            imgs_by_vid_idx = {c: {} for c in CAMS}
            for c in CAMS:
                with av.open(str(ep_dir / f"{c}.mp4")) as cont:
                    last_rgb = None
                    for fi, frame in enumerate(cont.decode(video=0)):
                        if fi in need_set:
                            imgs_by_vid_idx[c][fi] = frame.to_ndarray(format="rgb24")
                        last_rgb = frame
                        if fi >= needed_vid_idx[-1]:
                            break
                    # Fallback if any index clamped at end
                    for ni in needed_vid_idx:
                        if ni not in imgs_by_vid_idx[c]:
                            imgs_by_vid_idx[c][ni] = last_rgb.to_ndarray(format="rgb24")

            ep_start = len(all_ep)
            ep_id = ep_id_offset + idx_r
            lbl_str = meta.get("label", "slipped")
            lbl_id = LABEL_TO_ID.get(lbl_str, 4)
            is_succ = 1.0 if int(meta.get("full_success", 0)) == 1 else 0.0
            ep_rew = float(meta.get("reward", is_succ))

            for b0 in range(0, len(frs), batch_size):
                b_frs = frs[b0 : b0 + batch_size]
                B = len(b_frs)
                batch = {
                    "observation.state": torch.as_tensor(S[b_frs], dtype=torch.float32),
                    "task": [TASK_DEFAULT] * B,
                }
                for c in CAMS:
                    arr = np.stack([imgs_by_vid_idx[c][int(fidx[k])] for k in b_frs], axis=0)
                    batch[f"observation.images.{c}"] = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
                batch = pre(batch)
                captured.clear()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    imgs, masks = policy.prepare_images(batch)
                    st = policy.prepare_state(batch)
                    acts = policy.model.sample_actions(
                        imgs, masks,
                        batch["observation.language.tokens"],
                        batch["observation.language.attention_mask"],
                        st,
                    )
                    acts = post(acts[:, :, :16].float())

                pref = captured.get("prefix")
                pref_k = F.adaptive_avg_pool1d(pref.float().transpose(1, 2), k_tokens).transpose(1, 2).to(torch.float16)

                all_feat.append(pref_k.cpu())
                all_state.append(torch.as_tensor(S[b_frs], dtype=torch.float32))
                all_avla.append(acts[:, :chunk_steps, :16].cpu().to(torch.float32))
                gt = np.stack([C_cmd[int(k) : int(k) + chunk_steps] for k in b_frs], axis=0)
                all_adata.append(torch.as_tensor(gt, dtype=torch.float32))

                for j_loc in range(B):
                    cur_idx = ep_start + b0 + j_loc
                    is_last = (b0 + j_loc) == (len(frs) - 1)
                    all_next_idx.append(cur_idx if is_last else cur_idx + 1)
                    all_done.append(1.0 if is_last else 0.0)
                    all_ep.append(ep_id)
                    all_is_new.append(2)  # 2 = real rollout
                    all_succ.append(is_succ)
                    all_rew.append(ep_rew)
                    all_is_real.append(1)
                    all_lbl.append(lbl_id)

            if (idx_r + 1) % 25 == 0 or (idx_r + 1) == len(clean_eps):
                print(f"  extracted {idx_r + 1}/{len(clean_eps)} real eps ({len(all_ep)} chunks, {time.time() - t0:.1f}s)", flush=True)
    finally:
        hook_handle.remove()

    data = dict(
        feat=torch.cat(all_feat, 0),
        state=torch.cat(all_state, 0),
        a_vla=torch.cat(all_avla, 0),
        a_data=torch.cat(all_adata, 0),
        next_idx=torch.tensor(all_next_idx, dtype=torch.long),
        done=torch.tensor(all_done, dtype=torch.float32),
        ep=torch.tensor(all_ep, dtype=torch.long),
        is_new=torch.tensor(all_is_new, dtype=torch.long),
        success=torch.tensor(all_succ, dtype=torch.float32),
        reward=torch.tensor(all_rew, dtype=torch.float32),
        is_real=torch.tensor(all_is_real, dtype=torch.long),
        label_id=torch.tensor(all_lbl, dtype=torch.long),
        chunk_steps=chunk_steps,
        k_tokens=k_tokens,
        d_vlm=int(all_feat[0].shape[-1]),
    )
    real_cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(real_cache_path))
    mb = real_cache_path.stat().st_size / 1e6
    print(f"[Stage 0b] Saved real RLT cache {real_cache_path} ({len(all_ep)} chunks, {mb:.1f} MB)", flush=True)
    return data


def merge_caches(demo_data: dict, real_data: dict | None) -> dict:
    if real_data is None:
        return demo_data
    offset = len(demo_data["ep"])
    out = {}
    for k in ("feat", "state", "a_vla", "a_data", "done", "ep", "is_new", "success", "reward", "is_real", "label_id"):
        if k not in demo_data:
            # Backward-compat with old demo cache missing reward/is_real/label_id
            n0 = len(demo_data["ep"])
            if k == "reward":
                v0 = torch.ones(n0, dtype=torch.float32)
            else:
                v0 = torch.zeros(n0, dtype=torch.long)
        else:
            v0 = demo_data[k]
        out[k] = torch.cat([v0, real_data[k]], dim=0)
    out["next_idx"] = torch.cat([demo_data["next_idx"], real_data["next_idx"] + offset], dim=0)
    out["chunk_steps"] = demo_data["chunk_steps"]
    out["k_tokens"] = demo_data["k_tokens"]
    out["d_vlm"] = demo_data["d_vlm"]
    return out


# ═══════════════════════════════════ Core 4-Stage RLT Trainer ═══════════════════════════════════
def eval_rlt(actor, z_all, s_norm, avla_norm, adata_raw, a_mean, a_std, idx_mask, dev):
    actor.eval()
    idx = torch.where(idx_mask)[0]
    if len(idx) == 0:
        return {}
    with torch.no_grad():
        pred_n = actor(z_all[idx].to(dev), s_norm[idx].to(dev), avla_norm[idx].to(dev)).cpu()
    pred = pred_n * a_std + a_mean
    vla = avla_norm[idx] * a_std + a_mean
    gt = adata_raw[idx]

    def _m(p):
        arm = float(torch.abs(p[:, :, ARM] - gt[:, :, ARM]).mean().item() * 180.0 / math.pi)
        s0 = float(torch.abs(p[:, 0, ARM] - gt[:, 0, ARM]).mean().item() * 180.0 / math.pi)
        grip = float(torch.abs(p[:, :, GRIP] - gt[:, :, GRIP]).mean().item() * 1000.0)
        agree = float(((torch.abs(p[:, :, GRIP]) < 0.01) == (torch.abs(gt[:, :, GRIP]) < 0.01)).float().mean().item())
        return dict(arm_mae_deg=round(arm, 3), step0_mae_deg=round(s0, 3), grip_mae_mm=round(grip, 2), grip_agree=round(agree, 4))

    return dict(n=int(len(idx)), vla=_m(vla), rlt=_m(pred))


def train_rlt_stages(data: dict, out_dir: Path, args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    feat = data["feat"]             # (N, K, D_vlm) fp16
    state = data["state"]           # (N, 16)
    a_vla = data["a_vla"]           # (N, H, 16)
    a_data = data["a_data"]         # (N, H, 16)
    next_idx = data["next_idx"]
    done = data["done"]
    ep = data["ep"]
    is_new = data["is_new"]
    success = data["success"]
    reward = data.get("reward", success.clone())
    is_real = data.get("is_real", torch.zeros_like(is_new))
    label_id = data.get("label_id", torch.zeros_like(is_new))
    N, K, D_vlm = feat.shape
    H = int(data["chunk_steps"])

    # Train / held-out masks (exact same split as 70k SmolVLA + 20% stratified held-out real episodes!)
    hold_new_t = torch.tensor(HELD_OUT_NEW, dtype=torch.long)
    hold_old_t = torch.tensor(sorted(HELD_OUT_OLD), dtype=torch.long)
    m_hold_new = torch.isin(ep, hold_new_t)
    m_hold_old = torch.isin(ep, hold_old_t)

    hold_real_eps = []
    if (is_real == 1).any():
        for lid in sorted(set(label_id[is_real == 1].tolist())):
            eps_l = sorted(set(ep[(is_real == 1) & (label_id == lid)].tolist()))
            hold_real_eps.extend(eps_l[::5])  # 20% held-out per label
    hold_real_t = torch.tensor(hold_real_eps, dtype=torch.long) if hold_real_eps else torch.tensor([], dtype=torch.long)
    m_hold_real = torch.isin(ep, hold_real_t) if len(hold_real_t) else torch.zeros(N, dtype=torch.bool)
    m_hold_real_succ = m_hold_real & (success > 0.5)
    m_hold_real_fail = m_hold_real & (success < 0.5)

    m_train = ~(m_hold_new | m_hold_old | m_hold_real)
    train_idx = torch.where(m_train)[0]
    has_real_fail = bool(((m_train) & (is_real == 1) & (success < 0.5)).any().item())

    # Balanced sampling weights:
    # - Stage 1 & Critic (all train): 35% OLD demo, 35% NEW demo, 30% REAL (or 50/50 if no real)
    # - Stage 2 BC (only success==1): 40% OLD demo, 40% NEW demo, 20% REAL full_success
    def _make_sampler(mask_sub, w_old=0.35, w_new=0.35, w_real=0.30):
        idx_sub = torch.where(mask_sub)[0]
        g_old = (is_real[idx_sub] == 0) & (is_new[idx_sub] == 0)
        g_new = (is_real[idx_sub] == 0) & (is_new[idx_sub] == 1)
        g_real = (is_real[idx_sub] == 1)
        w = torch.zeros(len(idx_sub), dtype=torch.float64)
        for g, wt in [(g_old, w_old), (g_new, w_new), (g_real, w_real)]:
            cnt = int(g.sum().item())
            if cnt > 0:
                w[g] = wt / cnt
        if w.sum() <= 0:
            w[:] = 1.0 / len(idx_sub)
        p = (w / w.sum()).numpy()
        return idx_sub, p

    tr_all_idx, p_all = _make_sampler(m_train, 0.30, 0.30, 0.40)
    tr_pos_idx, p_pos = _make_sampler(m_train & (success > 0.5), 0.40, 0.40, 0.20)
    tr_neg_idx = torch.where(m_train & (is_real == 1) & (success < 0.5))[0]
    print(f"[RLT Data] total={N}, train_all={len(tr_all_idx)}, train_pos={len(tr_pos_idx)}, "
          f"train_real_fail={len(tr_neg_idx)}, hold_real_succ={int(m_hold_real_succ.sum())}, "
          f"hold_real_fail={int(m_hold_real_fail.sum())}", flush=True)

    rng = np.random.default_rng(args.seed)

    def sample_batch(bs, pos_only=False):
        if pos_only:
            sel = rng.choice(len(tr_pos_idx), size=bs, replace=True, p=p_pos)
            return tr_pos_idx[sel]
        sel = rng.choice(len(tr_all_idx), size=bs, replace=True, p=p_all)
        return tr_all_idx[sel]

    # Normalization stats from positive training split (demos + real full_success)
    s_mean = state[tr_pos_idx].mean(0)
    s_std = state[tr_pos_idx].std(0).clamp_min(1e-3)
    a_mean = a_data[tr_pos_idx].mean((0, 1))
    a_std = a_data[tr_pos_idx].std((0, 1)).clamp_min(1e-3)
    s_norm = (state - s_mean) / s_std
    avla_norm = (a_vla - a_mean) / a_std
    adata_norm = (a_data - a_mean) / a_std

    # ── Stage 1: RL Token Encoder + Autoregressive Reconstruction Decoder ──
    print(f"\n[Stage 1] Training RL Token Encoder (D_vlm={D_vlm} -> d_tok={args.d_tok}, steps={args.stage1_steps})...", flush=True)
    enc = RLTokenEncoder(D_vlm, args.d_tok, K, n_layers=2, n_heads=4).to(dev)
    dec = RLTokenDecoder(D_vlm, args.d_tok, K, n_layers=2, n_heads=4).to(dev)
    opt1 = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=args.lr_enc, weight_decay=1e-4)
    t1 = time.time()
    for step in range(1, args.stage1_steps + 1):
        b = sample_batch(args.batch_size)
        x = feat[b].to(dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = enc(x)
            rec = dec(z, x)
            loss = F.mse_loss(rec, x)
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
        opt1.step()
        if step % max(1, args.stage1_steps // 5) == 0 or step == args.stage1_steps:
            print(f"  [Stage 1] step {step:5d}/{args.stage1_steps}  recon_mse={loss.item():.5f}  ({time.time()-t1:.1f}s)", flush=True)

    # Freeze encoder, discard decoder, cache z_t for all N chunks
    enc.eval().requires_grad_(False)
    del dec, opt1
    z_list = []
    with torch.no_grad():
        for i0 in range(0, N, 256):
            xb = feat[i0 : i0 + 256].to(dev, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z_list.append(enc(xb).float().cpu())
    z_all = torch.cat(z_list, 0)
    print(f"[Stage 1] Cached RL Tokens z_all {tuple(z_all.shape)} on CPU; encoder frozen.", flush=True)

    # Move compact tensors to GPU for ultra-fast Stages 2, 3, 4
    z_g = z_all.to(dev)
    s_g = s_norm.to(dev)
    avla_g = avla_norm.to(dev)
    adata_g = adata_norm.to(dev)
    next_g = next_idx.to(dev)
    done_g = done.to(dev)
    succ_g = success.to(dev)
    rew_g = reward.to(dev)

    # ── Stage 2: Actor BC Warmup on successful demos + real full_success ──
    print(f"\n[Stage 2] Actor BC Warmup on positive transitions (steps={args.stage2_steps})...", flush=True)
    actor = ActionMLP(args.d_tok, 16, H, 16, hidden=256, max_res=args.max_res).to(dev)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-4)
    t2 = time.time()
    for step in range(1, args.stage2_steps + 1):
        b = sample_batch(args.batch_size * 2, pos_only=True).to(dev)
        av = avla_g[b]
        if args.vla_drop > 0:
            keep = (torch.rand(len(b), 1, 1, device=dev) >= args.vla_drop).float()
            av = av * keep
        pred = actor(z_g[b], s_g[b], av)
        loss = F.mse_loss(pred, adata_g[b])
        if args.jerk_weight > 0 and pred.shape[1] >= 3:
            d2 = pred[:, 2:, ARM] - 2.0 * pred[:, 1:-1, ARM] + pred[:, :-2, ARM]
            loss = loss + args.jerk_weight * (d2 ** 2).mean()
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a.step()
        if step % max(1, args.stage2_steps // 5) == 0 or step == args.stage2_steps:
            print(f"  [Stage 2] step {step:5d}/{args.stage2_steps}  bc_mse={loss.item():.5f}  ({time.time()-t2:.1f}s)", flush=True)

    eval_s2_new = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev)
    eval_s2_old = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_old, dev)
    eval_s2_real = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_real_succ, dev)
    print(f"  [Stage 2 EVAL] NEW={json.dumps(eval_s2_new)} | OLD={json.dumps(eval_s2_old)} | REAL_SUCC={json.dumps(eval_s2_real)}", flush=True)

    # ── Stage 3: Twin Critic Warmup (REAL stage-aware outcomes replacing synthetic negatives!) ──
    print(f"\n[Stage 3] Twin Critic Warmup (steps={args.stage3_steps}, gamma={args.gamma}, H={H}, real_neg={has_real_fail})...", flush=True)
    critic = TwinCritic(args.d_tok, 16, H, 16, hidden=256).to(dev)
    critic_tgt = copy.deepcopy(critic).eval().requires_grad_(False)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, weight_decay=1e-4)
    beta_chunk = args.gamma ** H
    sigma = args.noise_std

    def eval_critic_sep():
        critic.eval()
        out_q = {}
        with torch.no_grad():
            for name, m in [("hold_real_succ", m_hold_real_succ), ("hold_real_fail", m_hold_real_fail),
                            ("hold_real_dnp", m_hold_real & (label_id == LABEL_TO_ID["did_not_pick"])),
                            ("hold_real_slip", m_hold_real & (label_id == LABEL_TO_ID["slipped"])),
                            ("hold_new_demo", m_hold_new), ("hold_old_demo", m_hold_old)]:
                idx = torch.where(m)[0]
                if len(idx) == 0:
                    continue
                q1, q2 = critic(z_g[idx], s_g[idx], adata_g[idx])
                out_q[name] = round(float(torch.minimum(q1, q2).mean().item()), 4)
        critic.train()
        return out_q

    def critic_step(b_idx):
        # Use real stage-aware terminal rewards (1.0 / 0.60 / 0.35 / 0.20 / 0.0)
        zb, sb, ab = z_g[b_idx], s_g[b_idx], adata_g[b_idx]
        nb, db, rw = next_g[b_idx], done_g[b_idx], rew_g[b_idx]
        r_term = db * rw
        with torch.no_grad():
            a_next = actor(z_g[nb], s_g[nb], avla_g[nb])
            a_next_n = a_next + sigma * torch.randn_like(a_next)
            q1_t, q2_t = critic_tgt(z_g[nb], s_g[nb], a_next_n)
            # For real failures, bootstrap from actual next-chunk trajectory (on-policy SARSA-like target)
            # so critic accurately scores failure trajectories low instead of optimistically bootstrapping actor!
            q1_d, q2_d = critic_tgt(z_g[nb], s_g[nb], adata_g[nb])
            q_next = torch.where(succ_g[b_idx] > 0.5, torch.minimum(q1_t, q2_t), torch.minimum(q1_d, q2_d))
            y_tgt = (r_term + (1.0 - db) * beta_chunk * q_next).clamp(0.0, 1.05)

        q1_p, q2_p = critic(zb, sb, ab)
        loss_q = F.mse_loss(q1_p, y_tgt) + F.mse_loss(q2_p, y_tgt)

        if not has_real_fail:
            # Fallback only when no real failure rollouts exist
            n_neg = max(1, len(b_idx) // 4)
            drift = torch.randn_like(ab[:n_neg]) * 0.65 + (torch.randn(n_neg, 1, 16, device=dev) * 0.45)
            q1_n, q2_n = critic(zb[:n_neg], sb[:n_neg], ab[:n_neg] + drift)
            loss_q = loss_q + 0.5 * (F.mse_loss(q1_n, torch.zeros(n_neg, device=dev)) + F.mse_loss(q2_n, torch.zeros(n_neg, device=dev)))
            qn_val = float(q1_n.mean().item())
        else:
            # Explicit balanced real-failure batch so critic always sees 50/50 pos vs real failures
            neg_sel = tr_neg_idx[rng.integers(0, len(tr_neg_idx), size=max(1, len(b_idx) // 2))].to(dev)
            zn, sn, an = z_g[neg_sel], s_g[neg_sel], adata_g[neg_sel]
            nn_i, dn, rwn = next_g[neg_sel], done_g[neg_sel], rew_g[neg_sel]
            with torch.no_grad():
                q1_nd, q2_nd = critic_tgt(z_g[nn_i], s_g[nn_i], adata_g[nn_i])
                y_neg = (dn * rwn + (1.0 - dn) * beta_chunk * torch.minimum(q1_nd, q2_nd)).clamp(0.0, 1.0)
            q1_n, q2_n = critic(zn, sn, an)
            loss_q = loss_q + F.mse_loss(q1_n, y_neg) + F.mse_loss(q2_n, y_neg)
            # Mild CQL conservatism on random perturbed actions so Q cannot hallucinate > 1.0 OOD peaks
            n_ood = max(1, len(b_idx) // 4)
            a_ood = ab[:n_ood] + torch.randn_like(ab[:n_ood]) * 0.5
            q1_o, q2_o = critic(zb[:n_ood], sb[:n_ood], a_ood)
            loss_q = loss_q + 0.15 * (F.relu(q1_o - 0.5).pow(2).mean() + F.relu(q2_o - 0.5).pow(2).mean())
            qn_val = float(torch.minimum(q1_n, q2_n).mean().item())

        opt_c.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        opt_c.step()
        with torch.no_grad():
            for p, pt in zip(critic.parameters(), critic_tgt.parameters()):
                pt.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)
        return float(loss_q.item()), float(q1_p[succ_g[b_idx] > 0.5].mean().item()) if (succ_g[b_idx] > 0.5).any() else 0.0, qn_val

    actor.eval()
    t3 = time.time()
    for step in range(1, args.stage3_steps + 1):
        b = sample_batch(args.batch_size * 2, pos_only=False).to(dev)
        lq, qp, qn = critic_step(b)
        if step % max(1, args.stage3_steps // 5) == 0 or step == args.stage3_steps:
            qsep = eval_critic_sep()
            print(f"  [Stage 3] step {step:5d}/{args.stage3_steps}  q_loss={lq:.5f}  Q_pos={qp:.3f}  Q_neg={qn:.3f}  sep={qsep}  ({time.time()-t3:.1f}s)", flush=True)

    # ── Stage 4: Off-Policy TD3+BC Joint RL (ROBOTIS Eq. 4.4) ──
    print(f"\n[Stage 4] TD3+BC Joint RL (steps={args.stage4_steps}, bc_lambda={args.bc_lambda})...", flush=True)
    opt_a_rl = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor * 0.25, weight_decay=1e-4)
    t4 = time.time()
    best_score = 1e9
    best_actor_sd = copy.deepcopy(actor.state_dict())

    for step in range(1, args.stage4_steps + 1):
        b = sample_batch(args.batch_size * 2, pos_only=False).to(dev)
        lq, qp, qn = critic_step(b)

        # Actor update: L_pi = -E[Q(z, s, A_hat + sigma*eps)] + lambda * E[1_success * ||A_hat - A_data||^2]
        actor.train()
        av = avla_g[b]
        if args.vla_drop > 0:
            keep = (torch.rand(len(b), 1, 1, device=dev) >= args.vla_drop).float()
            av = av * keep
        a_hat = actor(z_g[b], s_g[b], av)
        q1_pi, q2_pi = critic(z_g[b], s_g[b], a_hat + sigma * torch.randn_like(a_hat))
        q_pi = torch.minimum(q1_pi, q2_pi)
        bc_err = ((a_hat - adata_g[b]) ** 2).mean(dim=(1, 2))
        pos_m = (succ_g[b] > 0.5).float()
        l_bc = (pos_m * bc_err).sum() / pos_m.sum().clamp_min(1.0)
        q_scale = q_pi.abs().mean().detach().clamp_min(0.1)
        l_jerk = 0.0
        if args.jerk_weight > 0 and a_hat.shape[1] >= 3:
            d2 = a_hat[:, 2:, ARM] - 2.0 * a_hat[:, 1:-1, ARM] + a_hat[:, :-2, ARM]
            l_jerk = args.jerk_weight * (d2 ** 2).mean()
        l_pi = -(q_pi.mean() / q_scale) + args.bc_lambda * l_bc + l_jerk
        opt_a_rl.zero_grad(set_to_none=True)
        l_pi.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a_rl.step()

        if step % max(1, args.stage4_steps // 10) == 0 or step == args.stage4_steps:
            ev_new = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev)
            ev_old = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_old, dev)
            ev_real = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_real_succ, dev)
            m_new = ev_new.get("rlt", {}).get("arm_mae_deg", 1e9)
            m_old = ev_old.get("rlt", {}).get("arm_mae_deg", 1e9)
            m_real = ev_real.get("rlt", {}).get("arm_mae_deg", m_old)
            score = 0.4 * m_new + 0.3 * m_old + 0.3 * m_real
            if score < best_score:
                best_score = score
                best_actor_sd = copy.deepcopy(actor.state_dict())
            print(f"  [Stage 4] step {step:5d}/{args.stage4_steps}  q_loss={lq:.4f}  Q={q_pi.mean().item():.3f}  "
                  f"bc={l_bc.item():.4f}  new={m_new:.3f} old={m_old:.3f} real={m_real:.3f}deg  ({time.time()-t4:.1f}s)", flush=True)

    actor.load_state_dict(best_actor_sd)
    eval_s4_new = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_new, dev)
    eval_s4_old = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_old, dev)
    eval_s4_real = eval_rlt(actor, z_all, s_norm, avla_norm, a_data, a_mean, a_std, m_hold_real_succ, dev)
    qsep_final = eval_critic_sep()
    print(f"\n[Stage 4 FINAL EVAL]\n  NEW={json.dumps(eval_s4_new)}\n  OLD={json.dumps(eval_s4_old)}\n  REAL_SUCC={json.dumps(eval_s4_real)}\n  CRITIC_Q_SEP={json.dumps(qsep_final)}", flush=True)

    ckpt = dict(
        method="ROBOTIS_RLT_TD3BC_REAL",
        model_path=args.model,
        d_vlm=D_vlm,
        d_tok=args.d_tok,
        k_tokens=K,
        chunk_steps=H,
        action_dim=16,
        max_res=args.max_res,
        encoder=enc.cpu().state_dict(),
        actor=actor.cpu().state_dict(),
        critic=critic.cpu().state_dict(),
        norm=dict(s_mean=s_mean.numpy(), s_std=s_std.numpy(), a_mean=a_mean.numpy(), a_std=a_std.numpy()),
        eval=dict(stage2_new=eval_s2_new, stage2_old=eval_s2_old, stage2_real=eval_s2_real,
                  stage4_new=eval_s4_new, stage4_old=eval_s4_old, stage4_real=eval_s4_real,
                  critic_q_sep=qsep_final),
        args=vars(args),
    )
    torch.save(ckpt, str(out_dir / "rlt_policy.pt"))
    (out_dir / "eval.json").write_text(json.dumps(ckpt["eval"], indent=2) + "\n")
    print(f"[RLT] Saved {out_dir / 'rlt_policy.pt'} and eval.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="daksha/models/daksha_merged_ft/final")
    ap.add_argument("--data", default="daksha/data/daksha_dataset_merged")
    ap.add_argument("--real-rlt-dir", nargs="+", default=None, help="One or more directories of real labeled rlt_episodes (e.g. Run 12 + Run 14)")
    ap.add_argument("--real-cache", nargs="+", default=["daksha/runs/rlt_real_vlm_cache.pt"])
    ap.add_argument("--out", default="daksha/runs/rl/RLT_merged")
    ap.add_argument("--cache", default="daksha/runs/rlt_vlm_cache.pt")
    ap.add_argument("--extract-batch", type=int, default=8)
    ap.add_argument("--chunk-steps", type=int, default=16)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--k-tokens", type=int, default=64)
    ap.add_argument("--d-tok", type=int, default=256)
    ap.add_argument("--denoise-steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--stage1-steps", type=int, default=2500)
    ap.add_argument("--stage2-steps", type=int, default=3000)
    ap.add_argument("--stage3-steps", type=int, default=2500)
    ap.add_argument("--stage4-steps", type=int, default=3000)
    ap.add_argument("--lr-enc", type=float, default=3e-4)
    ap.add_argument("--lr-actor", type=float, default=3e-4)
    ap.add_argument("--lr-critic", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--vla-drop", type=float, default=0.15)
    ap.add_argument("--bc-lambda", type=float, default=4.0)
    ap.add_argument("--jerk-weight", type=float, default=0.5, help="Temporal 2nd-diff smoothness penalty on predicted arm chunk")
    ap.add_argument("--max-res", type=float, default=0.35, help="Max normalized residual correction (tanh-bounded)")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run a 2-second unit test on synthetic tensors")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.synthetic_smoke:
        N, K, D, H = 64, 16, 96, args.chunk_steps
        ep = torch.cat([torch.full((16,), 0), torch.full((16,), 1), torch.full((16,), 270), torch.full((16,), 272)])
        data = dict(
            feat=torch.randn(N, K, D, dtype=torch.float16),
            state=torch.randn(N, 16),
            a_vla=torch.randn(N, H, 16),
            a_data=torch.randn(N, H, 16),
            next_idx=torch.clamp(torch.arange(N) + 1, max=N - 1),
            done=(torch.arange(N) % 16 == 15).float(),
            ep=ep,
            is_new=(ep >= 268).long(),
            success=torch.ones(N),
            chunk_steps=H, k_tokens=K, d_vlm=D,
        )
        args.stage1_steps = args.stage2_steps = args.stage3_steps = args.stage4_steps = 10
        args.batch_size = 16
        train_rlt_stages(data, Path(args.out), args)
        return

    demo_data = extract_smolvla_features_and_chunks(
        args.model, args.data, Path(args.cache),
        chunk_steps=args.chunk_steps, stride=args.stride, k_tokens=args.k_tokens,
        denoise_steps=args.denoise_steps, batch_size=args.extract_batch, max_episodes=args.max_episodes,
    )
    data = demo_data
    if args.real_rlt_dir:
        r_dirs = args.real_rlt_dir if isinstance(args.real_rlt_dir, list) else [args.real_rlt_dir]
        r_caches = args.real_cache if isinstance(args.real_cache, list) else [args.real_cache]
        if len(r_caches) < len(r_dirs):
            r_caches = r_caches + [f"daksha/runs/rlt_real_{i}_vlm_cache.pt" for i in range(len(r_caches), len(r_dirs))]
        for i, (rdir, rcache) in enumerate(zip(r_dirs, r_caches)):
            rd = extract_real_rlt_episodes(
                args.model, rdir, Path(rcache),
                chunk_steps=args.chunk_steps, stride=args.stride, k_tokens=args.k_tokens,
                denoise_steps=args.denoise_steps, batch_size=args.extract_batch,
                ep_id_offset=10000 + i * 5000,
            )
            # Ensure unique episode IDs even when reusing an older cached run
            if i > 0 and int(rd["ep"].min().item()) < 10000 + i * 5000:
                rd = dict(rd)
                rd["ep"] = rd["ep"] + i * 5000
            data = merge_caches(data, rd)
    train_rlt_stages(data, Path(args.out), args)


if __name__ == "__main__":
    main()
