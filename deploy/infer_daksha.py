#!/usr/bin/env python3
"""Daksha (two 7-DOF arms + 2 grippers, 16-dim) - SmolVLA inference with the deploy layer from the Piper project.

Deploy layer (same logic as RL-VLA/inference/infer_vla_rl.py, generalised from 7 to 16 dims):
  * fewer denoising steps (latency), real-time chunking (each plan continues the executing one),
  * Gaussian plan smoothing (arm joints only, no lag), crossfade at plan switches,
  * safety filter (finite, rate limit, demo range), motor guard (velocity + acceleration limits with braking),
  * speed layer (--speed-scale in free motion, back to 1x around gripper events) + speed governor (latency,
    motor limits, tracking).
  * optional RL policy (--rl, no image): residual on the 16 commands + plan playback rate, trained in the replay
    world built from the 268 demos (daksha/scripts/train_rl.py).

Modes
  replay : open loop on recorded episodes (state + 3 camera frames from the recording), compare configurations
           against the human demo's recorded actions.
  fake   : the robot code path in real time (asynchronous VLA thread) driven by a recorded episode: latency, plan
           starvation, motor-guard activity. The arm does not exist; the state comes from the recording.

    python daksha/inference/infer_daksha.py replay --episodes 3 40 120 --configs raw deploy
    python daksha/inference/infer_daksha.py fake --episode 40 --speed-scale 1.3 --rl rl_policy.pt

  robot  : the real Daksha over ROS 2 (topics in mode_robot, all configurable). Dry run unless --real. Always logs.

    python daksha/inference/infer_daksha.py robot --minutes 1                       # dry run: check topics + plans
    python daksha/inference/infer_daksha.py robot --real --minutes 2                 # VLA + deploy layer
    python daksha/inference/infer_daksha.py robot --real --minutes 2 --rl rl_policy.pt     # speed cap from the policy
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                     # daksha/
DEFAULT_MODEL = ROOT / "models/daksha_base"                    # converted from aiengineer56/conveyor_207_deksha
for _d in ("model", "base_model"):          # layout of the Hugging Face release: model/ = the selected VLA
    if (Path(__file__).resolve().parent / _d / "config.json").exists():
        DEFAULT_MODEL = Path(__file__).resolve().parent / _d
        break
DEFAULT_DATA = ROOT / "data/daksha_conveyor_dataset"
TASK = "pick the package from conveyor and put into the box"
DATA_HZ = 30.0
DEG = 180.0 / math.pi
CAMS = ("cam_global", "cam_gripper_left", "cam_gripper_right")

# ── 16-dim layout: right arm j1..j7, right gripper, left arm j1..j7, left gripper (dataset / real-robot convention) ──
ARM = np.r_[0:7, 8:15]
GRIP = np.array([7, 15])
NAMES = [f"R{i}" for i in range(1, 8)] + ["Rg"] + [f"L{i}" for i in range(1, 8)] + ["Lg"]
# Range seen in the 268 demos (state and action, one glitch tick removed). NOTE: these are the real robot's joint
# readings; they do NOT match the v1 URDF's limits/zero (e.g. R4 is 0.30..1.65 here, -2.09..0 in the URDF), so the
# URDF limits cannot be used as hardware limits until the real joint offsets/signs are known.
DATA_MIN = np.array([-0.518, -1.052, -1.221, 0.297, 0.011, -0.471, -1.212, -0.002,
                     -0.945, -0.716, -0.703, 0.215, -2.002, -1.539, -0.756, -0.044], np.float32)
DATA_MAX = np.array([1.028, 0.117, 1.100, 1.649, 1.914, 1.503, 0.610, 0.044,
                     0.707, 0.161, 0.859, 1.987, -0.020, 0.578, 1.279, 0.002], np.float32)
GRIP_LO = np.array([0.0, -0.044], np.float32)                  # right 0..0.044 m, left mirrored -0.044..0
GRIP_HI = np.array([0.044, 0.0], np.float32)
# max change per 1/30 s: 1.5x the demos' 99.9th percentile of the per-tick action change
MAX_DELTA_30HZ = np.array([0.071, 0.083, 0.110, 0.106, 0.117, 0.106, 0.117, 0.016,
                           0.081, 0.048, 0.083, 0.108, 0.087, 0.108, 0.134, 0.016], np.float32)
# motor guard: 99.9th percentile of the MEASURED joint speed / acceleration in the demos (arm joints, ARM order)
DEMO_VMAX = np.array([0.79, 0.90, 1.11, 1.22, 1.27, 1.17, 1.31, 0.85, 0.63, 0.96, 1.18, 1.16, 1.24, 1.37], np.float32)
DEMO_AMAX = np.array([15.7, 17.6, 21.7, 23.9, 25.0, 23.3, 25.7, 16.7, 12.6, 18.9, 23.0, 22.7, 24.3, 26.7], np.float32)
START_POSE = np.array([-0.0364, -0.0782, 0.0572, 1.6106, 1.2984, 0.1265, 0.0320, 0.0399,
                       0.2253, -0.0652, -0.0658, 1.7857, -1.3983, -0.2140, -0.0290, -0.0370], np.float32)
GRIP_EVENT_M = 0.0035          # speed layer: a gripper moving more than this within ~0.4 s = grasp/release/handover
TRACK_LAG_TICKS = (2, 8)       # the arm follows commands ~6 ticks (0.2 s) late in the demos (at 30 Hz)

# configurations for replay / fake: (denoising steps, real-time chunking, smoothing sigma, motor guard)
CONFIGS = {
    "raw": dict(steps=12, rtc=False, sigma=0.0, guard=False),        # how the base model runs today
    "smooth": dict(steps=12, rtc=False, sigma=2.5, guard=True),
    "deploy": dict(steps=6, rtc=True, sigma=2.5, guard=True),        # Piper v2 deploy settings
}


# ═══════════════════════════════════ System 1: frozen SmolVLA (+ real-time chunking) ═══════════════════════════════════
def make_rtc_processor(max_guidance_weight):
    """Closed form of LeRobot 0.7.1's guided RTC (copy of RL-VLA rlvla/rtc.py, parity-tested on Piper):
    v <- v - g(t) * W * (Y - (x_t - t v)), W = 1 for i < d, (h - i)/(h - d + 1) for d <= i < h, else 0."""
    import torch
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.rtc.modeling_rtc import RTCProcessor

    class BatchRTC(RTCProcessor):
        def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                         execution_horizon=None):
            v = original_denoise_step_partial(x_t)
            if prev_chunk_left_over is None:
                return v
            B, T, A = x_t.shape
            dev = x_t.device
            y = torch.zeros(B, T, A, device=dev)
            n = min(T, prev_chunk_left_over.shape[1])
            y[:, :n, : prev_chunk_left_over.shape[2]] = prev_chunk_left_over[:, :n].to(dev, torch.float32)
            h = torch.as_tensor(execution_horizon, device=dev).float().expand(B)[:, None]
            d = torch.minimum(torch.as_tensor(inference_delay, device=dev).float().expand(B)[:, None], h)
            i = torch.arange(T, device=dev).float()[None]
            w = torch.where(i < d, 1.0, torch.where(i < h, (h - i) / (h - d + 1), 0.0))[..., None]
            tau, wmax = 1.0 - float(time), float(self.rtc_config.max_guidance_weight)
            g = wmax if tau <= 0 else min((1 - tau) / tau * ((1 - tau) ** 2 + tau ** 2) / (1 - tau) ** 2, wmax)
            return v - g * (y - (x_t - time * v)) * w

    rc = RTCConfig(enabled=True, execution_horizon=15, max_guidance_weight=max_guidance_weight)
    return rc, BatchRTC(rc)


def plan_prefix(chunk: np.ndarray, ptr: float):
    """(H,D) executed plan, fractional play-head -> (H,D) plan at ptr + k (k = 0 is the query tick), valid steps."""
    H = len(chunk)
    p = np.clip(ptr + np.arange(H), 0, H - 1)
    lo = np.floor(p).astype(int)
    hi = np.minimum(lo + 1, H - 1)
    w = (p - lo)[:, None]
    return ((1 - w) * chunk[lo] + w * chunk[hi]).astype(np.float32), int(np.floor(H - 1 - ptr)) + 1


class SmolVLA:
    """The model's own pre-processor -> prepare_images/state -> sample_actions -> post-processor: one fresh (H, D)
    plan per call. num_steps and rtc can be changed between calls (replay compares configurations).
    Optionally loads a PEACH Option 2 delta checkpoint (peach_vla_delta.pt) for 8-frame conveyor motion conditioning."""

    def __init__(self, path: Path, device="cuda", dtype="bfloat16", rtc_tail=3, rtc_max_guidance=10.0,
                 peach_delta: str | None = None, rlt_ckpt: str | None = None):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_file

        self.torch = torch
        self.F = F
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.policy = SmolVLAPolicy.from_pretrained(str(path))
        self.policy.to(self.device).eval().requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}})
        self.amp = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype) if self.device.type == "cuda" else None
        self.chunk_size = int(self.policy.config.chunk_size)
        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.rtc_tail = int(rtc_tail)
        rc, proc = make_rtc_processor(float(rtc_max_guidance))
        self.policy.config.rtc_config = rc
        self.policy.model.rtc_processor = proc
        self.policy.rtc_processor = proc
        st = load_file(sorted(glob.glob(str(Path(path) / "policy_postprocessor_step_*_unnormalizer_processor.safetensors")))[0])
        self.a_mean, self.a_std = st["action.mean"].float().to(self.device), st["action.std"].float().to(self.device)
        self.rtc = False
        self.set(steps=int(self.policy.config.num_steps), rtc=False)

        # Optional PEACH Option 2 (arXiv:2612.05027) Motion Pathway + Action Expert delta
        self.peach_enabled = False
        self._peach_buf = []
        self._peach_lock = threading.Lock()
        self._peach_tick = 0
        self._cur_m_emb = None
        if peach_delta:
            ck = torch.load(str(peach_delta), map_location="cpu", weights_only=False)
            self.policy.load_state_dict(ck["expert"], strict=False)
            d_motion = int(ck.get("d_motion", 128))
            self._peach_win = int(ck.get("win_len", 8))
            d_expert = int(self.policy.model.vlm_with_expert.expert_hidden_size)

            class _KP(nn.Module):
                def __init__(self, n_kp=16):
                    super().__init__()
                    self.conv = nn.Sequential(
                        nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
                        nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
                        nn.Conv2d(48, n_kp, 3, stride=2, padding=1),
                    )
                def forward(self, x):
                    feat = self.conv(x)
                    N, K, h, w = feat.shape
                    pr = F.softmax(feat.reshape(N, K, h * w), dim=-1).reshape(N, K, h, w)
                    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=pr.dtype)
                    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=pr.dtype)
                    return torch.cat([(pr.sum(2) * xs[None, None, :]).sum(-1), (pr.sum(3) * ys[None, None, :]).sum(-1)], -1)

            class _MotEnc(nn.Module):
                def __init__(self, n_kp=16, dm=128):
                    super().__init__()
                    self.kp_cnn = _KP(n_kp)
                    self.lstm = nn.LSTM(4 * n_kp, dm, num_layers=2, batch_first=True)
                    self.norm = nn.LayerNorm(dm)
                    self.pv_head = nn.Sequential(nn.Linear(dm, 64), nn.SiLU(), nn.Linear(64, 5))
                def forward(self, seq):
                    B, T, C, H, W = seq.shape
                    kps = self.kp_cnn(seq.reshape(B * T, C, H, W)).reshape(B, T, -1)
                    dkps = torch.zeros_like(kps); dkps[:, 1:] = kps[:, 1:] - kps[:, :-1]
                    out, _ = self.lstm(torch.cat([kps, dkps], -1))
                    return self.norm(out[:, -1])

            self.motion_enc = _MotEnc(16, d_motion).to(self.device).eval().requires_grad_(False)
            self.motion_enc.load_state_dict(ck["motion_enc"])
            self.motion_to_suffix = nn.Linear(d_motion, d_expert).to(self.device).eval().requires_grad_(False)
            self.motion_to_suffix.load_state_dict(ck["motion_to_suffix"])
            self._orig_embed_suffix = self.policy.model.embed_suffix

            def _peach_embed_suffix(noisy_actions, timestep):
                embs, pad_masks, att_masks = self._orig_embed_suffix(noisy_actions, timestep)
                if self._cur_m_emb is not None:
                    embs = embs + self._cur_m_emb.to(dtype=embs.dtype)[:, None, :]
                return embs, pad_masks, att_masks

            self.policy.model.embed_suffix = _peach_embed_suffix
            self.peach_enabled = True
            print(f"[peach] loaded PEACH Option 2 delta: {peach_delta} (d_motion={d_motion}, win={self._peach_win})", flush=True)

        # Optional ROBOTIS-style Vision-Conditioned RLT (rlt_policy.pt)
        self.rlt_enabled = False
        self._rlt_captured = {}
        if rlt_ckpt:
            ck = torch.load(str(rlt_ckpt), map_location="cpu", weights_only=False)
            d_vlm = int(ck["d_vlm"])
            d_tok = int(ck["d_tok"])
            rlt_k = int(ck["k_tokens"])
            self._rlt_k = rlt_k
            self._rlt_h = int(ck["chunk_steps"])
            self._rlt_max_res = float(ck.get("max_res", 0.0))
            flat_act = self._rlt_h * int(ck["action_dim"])

            class _RLTEnc(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.in_proj = nn.Linear(d_vlm, d_tok)
                    self.readout = nn.Parameter(torch.randn(1, 1, d_tok) * 0.02)
                    self.pos = nn.Parameter(torch.randn(1, rlt_k + 1, d_tok) * 0.02)
                    el = nn.TransformerEncoderLayer(d_model=d_tok, nhead=4, dim_feedforward=d_tok * 4,
                                                    dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
                    self.enc = nn.TransformerEncoder(el, num_layers=2)
                    self.norm = nn.LayerNorm(d_tok)
                def forward(self, feat):
                    B, K, _ = feat.shape
                    x = self.in_proj(feat)
                    seq = torch.cat([self.readout.expand(B, -1, -1), x], dim=1) + self.pos[:, : K + 1]
                    return self.norm(self.enc(seq)[:, 0])

            class _RLTAct(nn.Module):
                def __init__(self):
                    super().__init__()
                    in_d = d_tok + 16 + flat_act
                    self.net = nn.Sequential(
                        nn.Linear(in_d, 256), nn.LayerNorm(256), nn.ReLU(),
                        nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
                        nn.Linear(256, flat_act),
                    )
                def forward(self, z, s, a_vla):
                    B = z.shape[0]
                    af = a_vla.reshape(B, flat_act)
                    raw = self.net(torch.cat([z, s, af], dim=-1))
                    delta = self._max_res * torch.tanh(raw) if self._max_res > 0 else raw
                    return (af + delta).reshape(B, -1, 16)

            self.rlt_enc = _RLTEnc().to(self.device).eval().requires_grad_(False)
            self.rlt_enc.load_state_dict(ck["encoder"])
            self.rlt_actor = _RLTAct().to(self.device).eval().requires_grad_(False)
            self.rlt_actor._max_res = self._rlt_max_res
            self.rlt_actor.load_state_dict(ck["actor"])
            nm = ck["norm"]
            self._rlt_s_mean = torch.as_tensor(nm["s_mean"], dtype=torch.float32, device=self.device)
            self._rlt_s_std = torch.as_tensor(nm["s_std"], dtype=torch.float32, device=self.device)
            self._rlt_a_mean = torch.as_tensor(nm["a_mean"], dtype=torch.float32, device=self.device)
            self._rlt_a_std = torch.as_tensor(nm["a_std"], dtype=torch.float32, device=self.device)

            self._orig_vlm_fwd = self.policy.model.vlm_with_expert.forward

            def _rlt_fwd(*args, **kwargs):
                out = self._orig_vlm_fwd(*args, **kwargs)
                if isinstance(out, tuple) and isinstance(out[0], (list, tuple)) and out[0][0] is not None:
                    if "prefix" not in self._rlt_captured:
                        self._rlt_captured["prefix"] = out[0][0].detach()
                return out

            self.policy.model.vlm_with_expert.forward = _rlt_fwd
            self.rlt_enabled = True
            print(f"[rlt] loaded ROBOTIS RLT policy: {rlt_ckpt} (H={self._rlt_h}, K={self._rlt_k}, d_tok={d_tok})", flush=True)

    def push_global_frame(self, img_hwc: np.ndarray, force: bool = False):
        """Push a cam_global RGB frame into the 15 Hz 8-frame PEACH motion buffer (every 2nd 30 Hz tick)."""
        if not self.peach_enabled:
            return
        self._peach_tick += 1
        if not force and (self._peach_tick % 2 != 1) and len(self._peach_buf) > 0:
            return
        crop = img_hwc[80:480, :, :] if img_hwc.shape[0] >= 480 else img_hwc
        t = self.torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).unsqueeze(0).float()
        small = self.F.interpolate(t, size=(64, 80), mode="area")[0].div_(255.0)  # (3, 64, 80)
        with self._peach_lock:
            self._peach_buf.append(small)
            if len(self._peach_buf) > self._peach_win:
                self._peach_buf = self._peach_buf[-self._peach_win:]

    def set(self, steps: int, rtc: bool):
        self.policy.config.num_steps = self.policy.model.config.num_steps = int(steps)
        self.rtc = bool(rtc)

    def __call__(self, state, images: dict, task: str, seed=None, prefix=None, prefix_len=0, delay=0) -> np.ndarray:
        """state (D,), images {cam: RGB uint8 HWC}, task -> (H, D) absolute actions."""
        torch = self.torch
        with torch.no_grad():
            batch = {"observation.state": torch.as_tensor(np.asarray(state, np.float32))[None]}
            for cam, img in images.items():
                batch[f"observation.images.{cam}"] = torch.from_numpy(np.ascontiguousarray(img))[None] \
                    .permute(0, 3, 1, 2).float().div_(255.0)
            batch["task"] = [task]
            batch = self.pre(batch)
            noise = None
            if seed is not None:          # fixed flow-matching noise -> every configuration sees the same samples
                g = torch.Generator(device="cpu").manual_seed(int(seed))
                noise = torch.randn((1, self.chunk_size, self.max_action_dim), generator=g).to(self.device)
            p = self.policy
            with torch.autocast("cuda", dtype=self.amp, enabled=self.amp is not None):
                if self.peach_enabled:
                    if not self._peach_buf and "cam_global" in images:
                        self.push_global_frame(images["cam_global"], force=True)
                    with self._peach_lock:
                        buf = list(self._peach_buf)
                    while len(buf) < self._peach_win:
                        buf.insert(0, buf[0])
                    seq = torch.stack(buf[-self._peach_win:], 0).unsqueeze(0).to(self.device)
                    self._cur_m_emb = self.motion_to_suffix(self.motion_enc(seq))
                imgs, masks = p.prepare_images(batch)
                st = p.prepare_state(batch)
                rtc = {}
                if self.rtc and prefix is not None and prefix_len > 0:
                    y = (torch.as_tensor(np.asarray(prefix, np.float32), device=self.device) - self.a_mean) / self.a_std
                    rtc = dict(prev_chunk_left_over=y[None], inference_delay=int(delay),
                               execution_horizon=int(min(prefix_len, int(delay) + self.rtc_tail)))
                try:
                    self._rlt_captured.clear()
                    acts = p.model.sample_actions(imgs, masks, batch["observation.language.tokens"],
                                                  batch["observation.language.attention_mask"], st, noise=noise, **rtc)
                finally:
                    self._cur_m_emb = None
            acts = self.post(acts[:, :, : self.action_dim].float())
            if self.rlt_enabled and "prefix" in self._rlt_captured:
                acts_d = acts.to(self.device)
                pref = self._rlt_captured["prefix"].to(self.device)
                pref_k = self.F.adaptive_avg_pool1d(pref.float().transpose(1, 2), self._rlt_k).transpose(1, 2)
                z = self.rlt_enc(pref_k)
                s_t = torch.as_tensor(np.asarray(state, np.float32), device=self.device)[None]
                s_n = (s_t - self._rlt_s_mean) / self._rlt_s_std
                H_r = min(self._rlt_h, acts_d.shape[1])
                av_n = (acts_d[:, :H_r, :16] - self._rlt_a_mean) / self._rlt_a_std
                ref = self.rlt_actor(z, s_n, av_n) * self._rlt_a_std + self._rlt_a_mean
                delta_r = ref - acts_d[:, :H_r, :16]
                # Smooth RLT arm delta along time (removes MLP per-step micro-jitter so speed governor stays unlocked)
                # and ramp in over first 3 steps to preserve RTC step-0 continuity.
                d_np = delta_r[0].detach().cpu().numpy()
                d_np = smooth_chunk(d_np, sigma=2.0)
                if H_r >= 3:
                    d_np[:3, ARM] *= np.array([[0.15], [0.55], [0.85]], dtype=np.float32)
                delta_s = torch.as_tensor(d_np, dtype=acts_d.dtype, device=self.device)[None]
                tail_delta = delta_s[:, -1:, :]
                acts_d = acts_d.clone()
                acts_d[:, :H_r, :16] = acts_d[:, :H_r, :16] + delta_s
                tail_n = min(8, acts_d.shape[1] - H_r)
                if tail_n > 0:
                    w_fade = torch.linspace(1.0, 0.0, tail_n + 2, device=self.device)[1:-1].view(1, tail_n, 1)
                    acts_d[:, H_r : H_r + tail_n, :16] = acts_d[:, H_r : H_r + tail_n, :16] + w_fade * tail_delta
                acts = acts_d
        return acts[0].detach().cpu().numpy().astype(np.float32)


# ═══════════════════════════════════ System 2: RL policy (no image) ═══════════════════════════════════
class RLPolicy:
    """The PPO actor trained in the replay world (daksha/scripts/train_rl.py), standalone.

    obs  = [state (16, normalised), plan at ptr+0/5/10 (48, normalised), plan(ptr+5/10) - state (32),
            ptr/H, min(since,K)/K, gripper event in the next ~0.4 s (3), previous action (17), filtered action (17)]
    act  = 17 in [-1, 1] -> low-passed -> residual (16, x residual scale) + playback rate rho (1)."""

    def __init__(self, path):
        import torch
        import torch.nn as nn
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        self.cfg = ck["env_cfg"]
        sd = ck["ac"]
        hid = [sd[k].shape[0] for k in sorted((k for k in sd if k.startswith("actor.") and k.endswith(".weight")
                                                and sd[k].ndim == 2), key=lambda k: int(k.split(".")[1]))][:-1]
        layers, d = [], ck["obs_dim"]
        for h in hid:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, ck["act_dim"]))
        self.net = nn.Sequential(*layers).eval()
        self.net.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")})
        self.o_mean = sd["obs_norm.mean"].numpy()
        self.o_std = np.sqrt(sd["obs_norm.var"].numpy() + 1e-8)
        n = ck["norm"]
        self.s_mean, self.s_std = np.array(n["s_mean"], np.float32), np.array(n["s_std"], np.float32)
        self.a_mean, self.a_std = np.array(n["a_mean"], np.float32), np.array(n["a_std"], np.float32)
        self.act_dim, self.torch = ck["act_dim"], torch
        self.res_scale = np.full(16, self.cfg["residual_arm"], np.float32)
        self.res_scale[GRIP] = self.cfg["residual_grip"]
        self.beta = float(self.cfg["action_filter_beta"])
        self.lookahead = tuple(self.cfg["lookahead"])
        self.speed_lo, self.speed_hi = self.cfg["speed_range"]
        self.info = {k: ck.get(k) for k in ("iter", "eval")}
        self.reset()

    def reset(self):
        self.filt = np.zeros(self.act_dim, np.float32)
        self.prev_a = np.zeros(self.act_dim, np.float32)

    def __call__(self, obs):
        x = np.clip((obs - self.o_mean) / self.o_std, -8, 8).astype(np.float32)
        with self.torch.no_grad():
            a = self.net(self.torch.from_numpy(x)[None])[0].numpy()
        a = np.clip(a, -1, 1)
        self.filt += self.beta * (a - self.filt)
        self.prev_a = a
        x = float(np.clip(self.filt[16], -1, 1))
        rho = 1 + x * (self.speed_hi - 1) if x > 0 else 1 + x * (1 - self.speed_lo)
        return self.filt[:16] * self.res_scale, rho


# ═══════════════════════════════════ safety, motor guard, smoothing ═══════════════════════════════════
class Safety:
    """Per tick: non-finite -> hold; rate limit vs last command; clamp arm joints to the demo range +- margin and the
    grippers to their stroke."""

    def __init__(self, hz: float, margin=0.10):
        self.lo, self.hi = DATA_MIN - margin, DATA_MAX + margin
        self.lo[GRIP], self.hi[GRIP] = GRIP_LO, GRIP_HI
        self.max_delta = MAX_DELTA_30HZ * (DATA_HZ / hz)
        self.last = None

    def reset(self, q):
        self.last = np.clip(np.asarray(q, np.float32), self.lo, self.hi)

    def __call__(self, a):
        a = np.asarray(a, np.float32)
        if not np.all(np.isfinite(a)):
            return self.last.copy(), ["nonfinite"]
        flags = []
        d = a - self.last
        dc = np.clip(d, -self.max_delta, self.max_delta)
        if np.any(dc != d):
            flags.append("rate_limit")
        a = self.last + dc
        c = np.clip(a, self.lo, self.hi)
        if np.any(c[ARM] != a[ARM]):
            flags.append("joint_clamp")
        if np.any(c[GRIP] != a[GRIP]):
            flags.append("gripper_clamp")
        self.last = c
        return c.copy(), flags


class MotionGuard:
    """Velocity + acceleration limiter on the 14 arm joints, with braking: the commanded velocity never exceeds
    sqrt(2 * a_max * distance-to-target), so it decelerates in time instead of overshooting."""

    def __init__(self, hz, vmax=None, amax=None, scale=1.0):
        self.dt = 1.0 / hz
        vmax = DEMO_VMAX if vmax is None else vmax
        amax = DEMO_AMAX if amax is None else amax
        self.vmax, self.amax = np.asarray(vmax, np.float32) * scale, np.asarray(amax, np.float32) * scale
        self.q = self.v = None
        self.n_limited = 0

    def reset(self, q):
        self.q, self.v = np.asarray(q, np.float32)[ARM].copy(), np.zeros(len(ARM), np.float32)

    def __call__(self, cmd):
        cmd = np.asarray(cmd, np.float32).copy()
        if self.q is None:
            self.reset(cmd)
        err = cmd[ARM] - self.q
        v_brake = np.sqrt(2 * self.amax * np.abs(err))
        v_des = np.clip(err / self.dt, -np.minimum(self.vmax, v_brake), np.minimum(self.vmax, v_brake))
        v = np.clip(v_des, self.v - self.amax * self.dt, self.v + self.amax * self.dt)
        if np.any(np.abs(v - err / self.dt) > 1e-6):
            self.n_limited += 1
        self.v = v
        self.q = self.q + v * self.dt
        cmd[ARM] = self.q
        return cmd


def smooth_chunk(chunk: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of an (H, D) plan along time, arm joints only (grippers left as-is). Non-causal within the
    plan (the whole plan is known when it arrives): removes jitter without adding lag. sigma in ticks (0 = off)."""
    if not sigma or sigma <= 0:
        return chunk
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = chunk.copy()
    x = chunk[:, ARM]
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    for n, j in enumerate(ARM):
        out[:, j] = np.convolve(pad[:, n], k, mode="valid")
    return out


# ═══════════════════════════════════ controller: plan playback ═══════════════════════════════════
# ---------------------------------------------------------------- grasp guard
# Verbatim copy of dkvla/grasp_guard.py (tests/test_rl_parity.py checks they match). Slows the plan around grasps,
# waits for a firm grip, caps the carry speed. Tick counts assume the 30 Hz control loop.
CLOSE_CMD_M = 0.015          # |plan gripper| above this = close command (open < 0.010, holding 0.027-0.036)
HOLD_MIN_M = 0.022           # measured closure: grip is firm
HOLD_MAX_M = 0.0375          # above this the fingers closed on nothing (~0.039)
GRIP_IDX = (7, 15)
ARM_IDX = (slice(0, 7), slice(8, 15))

GUARD_DEFAULTS = dict(event_rho=1.0, event_back=5, event_fwd=8, settle_lead=4, settle_vel=0.0044, settle_max=4,
                      hold_rho=0.45, confirm_rho=0.60, confirm_max=10, carry_rho=1.45, down=0.25, up=0.15)


class GraspGuard:
    def __init__(self, N, H, rho_hi=2.0, **kw):
        p = {**GUARD_DEFAULTS, **kw}
        self.N, self.H, self.rho_hi = N, H, float(rho_hi)
        for k, v in p.items():
            setattr(self, k, v)
        self.cap = np.full(N, self.rho_hi)
        self.prev_q = np.zeros((N, 16), np.float32)
        self.has_prev = np.zeros(N, bool)
        self.prev_g = np.zeros((N, 2), np.float32)        # |plan gripper| at ptr on the previous tick
        self.settle_t = np.zeros((N, 2), np.int64)
        self.settle_done = np.zeros((N, 2), bool)
        self.conf_left = np.zeros((N, 2), np.int64)
        self.holding = np.zeros((N, 2), bool)             # latched only after an open->close onset (no idle false-carry)
        self.last = {}

    def reset(self, ids):
        self.cap[ids] = self.rho_hi
        self.has_prev[ids] = False
        self.prev_g[ids] = 0.0
        self.settle_t[ids] = 0
        self.settle_done[ids] = False
        self.conf_left[ids] = 0
        self.holding[ids] = False

    def step(self, chunk, ptr, state):
        """chunk (N, H, 16) current plan, ptr (N,) plan position, state (N, 16) measured. Returns the cap (N,)."""
        N, H = self.N, self.H
        n = np.arange(N)[:, None]
        i0 = np.floor(ptr).astype(np.int64)
        G = list(GRIP_IDX)
        # 1. gripper event in the plan window around ptr
        idx = np.clip(i0[:, None] + np.arange(-self.event_back, self.event_fwd + 1)[None], 0, H - 1)
        win = np.abs(chunk[n, idx][:, :, G])                                   # (N, W, 2)
        event = ((win.max(1) - win.min(1)) > GRIP_EVENT_M).any(1)
        g_now = np.abs(chunk[np.arange(N), np.minimum(i0, H - 1)][:, G])     # (N, 2)
        g_lead = np.abs(chunk[np.arange(N), np.minimum(i0 + self.settle_lead, H - 1)][:, G])
        meas = np.abs(state[:, G])
        # 2. brief settle before a close (bounded hold_rho, never dead-stop 0.0)
        about = (g_now < CLOSE_CMD_M) & (g_lead >= CLOSE_CMD_M)
        dq = np.abs(state - np.where(self.has_prev[:, None], self.prev_q, state))
        still = np.stack([dq[:, a].max(1) < self.settle_vel for a in ARM_IDX], 1)
        active = about & ~self.settle_done
        self.settle_t = np.where(active, self.settle_t + 1, 0)
        self.settle_done = np.where(about, self.settle_done | (active & (still | (self.settle_t > self.settle_max))), False)
        hold = (about & ~self.settle_done).any(1)
        # 3. confirm the grip after the close command
        onset = (g_now >= CLOSE_CMD_M) & (self.prev_g < CLOSE_CMD_M)
        self.conf_left = np.where(onset, self.confirm_max, self.conf_left)
        self.conf_left = np.where(meas >= HOLD_MIN_M, 0, self.conf_left)
        confirming = (self.conf_left > 0).any(1)
        self.conf_left = np.maximum(self.conf_left - 1, 0)
        # 4. carrying (only latched after actual open->close onset, cleared on open or empty close)
        self.holding = np.where(onset, True, self.holding)
        self.holding = np.where((meas < 0.012) | (meas > HOLD_MAX_M), False, self.holding)
        carry = (self.holding & (meas >= HOLD_MIN_M) & (meas <= HOLD_MAX_M)).any(1)
        tgt = np.full(N, self.rho_hi)
        tgt = np.where(event, np.minimum(tgt, self.event_rho), tgt)
        tgt = np.where(carry, np.minimum(tgt, self.carry_rho), tgt)
        tgt = np.where(confirming, np.minimum(tgt, self.confirm_rho), tgt)
        tgt = np.where(hold, np.minimum(tgt, self.hold_rho), tgt)
        self.cap = np.where(tgt < self.cap, self.cap + self.down * (tgt - self.cap), self.cap + self.up * (tgt - self.cap))
        self.prev_q = state.astype(np.float32).copy()
        self.has_prev[:] = True
        self.prev_g = g_now.astype(np.float32)
        self.last = dict(event=event, hold=hold, confirming=confirming, carry=carry)
        return self.cap.copy()
@dataclass
class _Query:
    prog_obs: float
    step_obs: int
    chunk: np.ndarray | None = None
    latency: float = 0.0
    error: str | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Controller:
    """Plan playback (same logic as the Piper controller, rlvla/rl/driver.py).

    sync=True : the VLA is called inline every K plan steps (replay).
    sync=False: the VLA runs in a background thread; the next query goes out early enough to land before the plan
                runs out; on arrival the stale head of the new plan is skipped and it crossfades in over `blend` ticks.
    """

    def __init__(self, vla: SmolVLA, hz=DATA_HZ, sync=False, blend=8, blend_shape="cosine", rho_max=1.5,
                 replan_every=27, latency_guess=0.45, seed=0, smooth_sigma=0.0, speed_scale=1.0, motion_guard=True,
                 guard_scale=1.0, speed_governor=True, rl: RLPolicy | None = None, grasp_guard: dict | None = None):
        self.vla, self.hz, self.sync, self.blend, self.blend_shape = vla, float(hz), sync, blend, blend_shape
        self.rl = rl
        self.smooth_sigma = smooth_sigma
        self.H = vla.chunk_size
        self.D = vla.action_dim
        self.K = int(replan_every)
        self.scale = DATA_HZ / self.hz
        self.rho_max = rho_max
        self.safety = Safety(self.hz)
        self.speed_scale = float(speed_scale)
        self.speed_governor = speed_governor
        self.guard = MotionGuard(self.hz, scale=guard_scale) if motion_guard else None
        self.grasp_guard = GraspGuard(1, self.H, rho_hi=rho_max, **grasp_guard) if grasp_guard is not None else None
        self.k_lag = (max(1, round(TRACK_LAG_TICKS[0] * self.hz / DATA_HZ)), max(2, round(TRACK_LAG_TICKS[1] * self.hz / DATA_HZ)))
        self.latency_ema, self.latencies, self.seed, self.n_queries = latency_guess, [], seed, 0
        self._cv, self._req, self._stop = threading.Condition(), None, False
        self._worker = None
        if not sync:
            self._worker = threading.Thread(target=self._loop, daemon=True)
            self._worker.start()

    def reset(self, state):
        self.chunk = self.old_chunk = None
        self.ptr = self.old_ptr = self.prog = 0.0
        self.blend_left = self.since = self.t = 0
        self.pending: _Query | None = None
        self.last_rho = self.cur_scale = self.gov_cap = 1.0
        self.n_starved = 0
        self.cmd_hist = []
        if self.guard is not None:
            self.guard.reset(state)
        if self.grasp_guard is not None:
            self.grasp_guard.reset(np.arange(1))
        self.safety.reset(state)
        if self.rl is not None:
            self.rl.reset()

    def close(self):
        self._stop = True
        with self._cv:
            self._cv.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def _rtc_args(self, lat_ticks):
        if not self.vla.rtc or self.chunk is None:
            return {}
        pre, n = plan_prefix(self.chunk, self.ptr)
        return dict(prefix=pre, prefix_len=n, delay=int(np.ceil(lat_ticks * max(self.last_rho, 1.0))))

    def infer(self, state, images, task, rtc=None):
        t0 = time.perf_counter()
        seed = None if self.seed is None else self.seed * 100003 + self.n_queries
        self.n_queries += 1
        chunk = self.vla(state, images, task, seed=seed, **(rtc or {}))
        dt = time.perf_counter() - t0
        self.latencies.append(dt)
        self.latency_ema = 0.8 * self.latency_ema + 0.2 * dt
        return chunk

    def _loop(self):
        while not self._stop:
            with self._cv:
                while self._req is None and not self._stop:
                    self._cv.wait(0.1)
                if self._stop:
                    return
                req, self._req = self._req, None
            q, state, images, task, rtc = req
            try:
                q.chunk = self.infer(state, images, task, rtc)
            except Exception as e:        # never kill the control loop
                q.error = repr(e)
            q.done.set()

    def _swap(self, chunk, ptr, since):
        if self.chunk is not None and self.blend > 0:
            self.old_chunk, self.old_ptr, self.blend_left = self.chunk, self.ptr, self.blend
        self.chunk = smooth_chunk(chunk, self.smooth_sigma)
        self.ptr, self.since = float(min(ptr, self.H - 1)), int(since)

    def _replan(self, state, images, task):
        if self.sync:
            if self.chunk is None or self.since >= self.K or self.ptr >= self.H - 1:
                self._swap(self.infer(state, images, task, self._rtc_args(0.0)), 0.0, 0)
            return
        q = self.pending
        if q is not None and q.done.is_set():
            self.pending = None
            if q.error:
                print(f"[ctl] VLA query failed: {q.error}", flush=True)
            else:
                self._swap(q.chunk, self.prog - q.prog_obs, self.t - q.step_obs)
        if self.pending is None:
            lead = self.latency_ema * DATA_HZ * max(self.last_rho, 1.0)
            if self.chunk is None or self.ptr >= min(self.K, self.H - 1 - lead - 2):
                q = _Query(prog_obs=self.prog, step_obs=self.t)
                with self._cv:
                    self._req = (q, np.array(state, np.float32), {k: np.array(v) for k, v in images.items()}, task,
                                 self._rtc_args(self._lat_ticks()))
                    self._cv.notify()
                self.pending = q

    def _at(self, chunk, p):
        p = float(np.clip(p, 0, self.H - 1))
        lo = int(p)
        hi = min(lo + 1, self.H - 1)
        return (1 - (p - lo)) * chunk[lo] + (p - lo) * chunk[hi]

    def _lat_ticks(self):
        recent = self.latencies[-10:]
        lat = max(self.latency_ema, float(np.percentile(recent, 80)) if recent else self.latency_ema)
        return lat * DATA_HZ

    def _govern(self, rho, state):
        """Cap the part of rho above 1x: the plan must last until the next one arrives, the played plan must stay
        within the motor-guard limits, and the arm must keep up (error vs the commands sent 2-8 ticks ago)."""
        H = self.H
        caps = [] if self.sync else [(H - 3) / (2.0 * max(1.0, self._lat_ticks()))]
        vmax = self.guard.vmax if self.guard is not None else DEMO_VMAX
        amax = self.guard.amax if self.guard is not None else DEMO_AMAX
        i0 = int(self.ptr)
        w = self.chunk[i0:min(H, i0 + 5)][:, ARM]
        if len(w) >= 2:
            v = np.abs(np.diff(w, axis=0)).max(0) * DATA_HZ
            caps.append(float(np.min(vmax / np.maximum(v, 1e-6))))
        if len(w) >= 3:
            acc = np.abs(np.diff(w, 2, axis=0)).max(0) * DATA_HZ ** 2
            caps.append(float(np.min(np.sqrt(amax / np.maximum(acc, 1e-6)))))
        hist = self.cmd_hist
        k0, k1 = self.k_lag
        if len(hist) >= k0:
            e = min(float(np.abs(hist[-k][ARM] - state[ARM]).max()) for k in range(k0, min(k1, len(hist)) + 1))
        else:
            e = float(np.abs(hist[-1][ARM] - state[ARM]).max()) if hist else 0.0
        caps.append(1.0 + 9.0 * float(np.clip((0.10 - e) / 0.05, 0.0, 1.0)))
        cap = max(1.0, min(caps))
        self.gov_cap = cap if cap < self.gov_cap else self.gov_cap + 0.15 * (cap - self.gov_cap)
        return min(rho, self.gov_cap)

    def _blend_w(self):
        s = 1.0 - self.blend_left / (self.blend + 1)
        return 0.5 - 0.5 * np.cos(np.pi * s) if self.blend_shape == "cosine" else s

    def _phase_scale(self):
        """speed_scale in free motion; 1.0 when either gripper moves > GRIP_EVENT_M within the next ~0.4 s
        (grasp, handover, release). Low-passed so the playback rate never jumps."""
        target = self.speed_scale
        if target > 1.0 and self.chunk is not None:
            i0 = int(self.ptr)
            win = self.chunk[i0:min(self.H, i0 + 13)][:, GRIP]
            if len(win) and np.abs(win - win[0]).max() > GRIP_EVENT_M:
                target = 1.0
        self.cur_scale += 0.15 * (target - self.cur_scale)
        return self.cur_scale

    def _free_motion(self):
        i0 = int(self.ptr)
        win = self.chunk[i0:min(self.H, i0 + 13)][:, GRIP]
        return not (len(win) and np.abs(win - win[0]).max() > GRIP_EVENT_M)

    def rl_obs(self, state):
        """The RL actor's observation (same as dkvla/replay_env.py ReplayWorld.actor_obs)."""
        r = self.rl
        looks = [(self._at(self.chunk, self.ptr + o) - r.a_mean) / r.a_std for o in r.lookahead]
        rel = [(self._at(self.chunk, self.ptr + o) - state) / r.a_std for o in r.lookahead[1:]]
        misc = np.array([self.ptr / self.H, min(self.since, self.K) / self.K, 0.0 if self._free_motion() else 1.0],
                        np.float32)
        return np.concatenate([(state - r.s_mean) / r.s_std, *looks, *rel, misc, r.prev_a, r.filt]).astype(np.float32)

    def step(self, state, images, task):
        """One control tick -> (safety-filtered 16-D absolute command, info)."""
        if "cam_global" in images:
            self.vla.push_global_frame(images["cam_global"])
        state = np.asarray(state, np.float32)
        residual, rho = np.zeros(self.D, np.float32), 1.0
        if self.rl is not None and self.chunk is not None:
            residual, rho = self.rl(self.rl_obs(state))   # observation before the replan, as in training
        self._replan(state, images, task)
        info = {"hold": False, "flags": [], "rho": 1.0, "ptr": -1.0}
        if self.chunk is None:
            cmd, f = self.safety(self.safety.last)
            self.t += 1
            info.update(hold=True, flags=f)
            return cmd, info
        if self.speed_scale != 1.0:
            rho = rho * self._phase_scale()
        rho = float(min(rho, self.rho_max))
        if self.grasp_guard is not None:
            rho = float(min(rho, self.grasp_guard.step(self.chunk[None], np.array([self.ptr]), state[None])[0]))
            info["guard"] = {k: bool(v[0]) for k, v in self.grasp_guard.last.items()}
            info["flags"] = info["flags"] + [f"grasp_{k}" for k in ("hold", "confirming") if info["guard"][k]]
        if self.speed_governor:
            rho = float(self._govern(rho, state))
        b = self._at(self.chunk, self.ptr)
        if self.blend_left > 0 and self.old_chunk is not None:
            w = self._blend_w()
            b = w * b + (1 - w) * self._at(self.old_chunk, self.old_ptr)
            self.old_ptr += rho * self.scale
            self.blend_left -= 1
        info.update(ptr=self.ptr, rho=rho, base=b)
        if self.ptr >= self.H - 1 - 1e-6:
            self.n_starved += 1
            info["flags"] = info["flags"] + ["starved"]
        adv = min(rho * self.scale, self.H - 1 - self.ptr)
        self.ptr += adv
        self.prog += adv
        self.since += 1
        self.t += 1
        self.last_rho = rho
        info["residual"] = residual
        cmd, sf = self.safety(b + residual)
        info["flags"] = info["flags"] + sf
        if self.guard is not None:
            g = self.guard(cmd)
            if np.any(np.abs(g[ARM] - cmd[ARM]) > 1e-4):
                info["flags"].append("motion_guard")
            gc = np.clip(g[ARM], self.safety.lo[ARM], self.safety.hi[ARM])
            hit = gc != g[ARM]
            if np.any(hit):
                self.guard.q[hit] = gc[hit]
                self.guard.v[hit] = 0.0
                g[ARM] = gc
            cmd = g
            self.safety.last = cmd.copy()
        self.cmd_hist = (self.cmd_hist + [cmd.copy()])[-(self.k_lag[1] + 1):]
        return cmd, info


# ═══════════════════════════════════ recorded episodes (LeRobot v2.1) ═══════════════════════════════════
class Episode:
    def __init__(self, root: Path, i: int):
        import pandas as pd
        info = json.loads((root / "meta/info.json").read_text())
        tasks = [json.loads(l)["task"] for l in (root / "meta/tasks.jsonl").read_text().splitlines() if l.strip()]
        ch = i // info["chunks_size"]
        df = pd.read_parquet(root / info["data_path"].format(episode_chunk=ch, episode_index=i))
        self.S = np.stack(df["observation.state"].values).astype(np.float32)
        self.A = np.stack(df["action"].values).astype(np.float32)
        self.task = tasks[int(df["task_index"].iloc[0])]
        self.videos = {c: root / info["video_path"].format(episode_chunk=ch, video_key=f"observation.images.{c}",
                                                           episode_index=i) for c in CAMS}

    def frames(self, cam, n):
        import av
        with av.open(str(self.videos[cam])) as c:
            for k, fr in enumerate(c.decode(video=0)):
                if k >= n:
                    return
                yield fr.to_ndarray(format="rgb24")


# ═══════════════════════════════════ metrics ═══════════════════════════════════
def run_metrics(cmd, rho=None, gt=None, hz=DATA_HZ):
    cmd = np.asarray(cmd, np.float32)
    m = {"ticks": int(len(cmd))}
    if len(cmd) > 3:
        j = np.diff(cmd[:, ARM], 2, axis=0)
        m["cmd_jerk_deg"] = float(np.abs(j).mean() * DEG)
        m["cmd_jerk_p99_deg"] = float(np.percentile(np.abs(j), 99) * DEG)
        vel = np.abs(np.diff(cmd[:, ARM], axis=0)) * hz
        acc = np.abs(np.diff(cmd[:, ARM], 2, axis=0)) * hz * hz
        m["cmd_vel_max"] = float(vel.max())
        m["cmd_acc_p99"] = float(np.percentile(acc, 99))
        m["cmd_acc_max"] = float(acc.max())
    if rho is not None and len(rho):
        m["rho_mean"] = float(np.mean(rho))
    if gt is not None:
        gt = np.asarray(gt, np.float32)[: len(cmd)]
        e = np.abs(cmd - gt)
        m["gt_arm_mae_deg"] = float(e[:, ARM].mean() * DEG)
        m["gt_right_deg"] = float(e[:, :7].mean() * DEG)
        m["gt_left_deg"] = float(e[:, 8:15].mean() * DEG)
        m["gt_gripper_mae_mm"] = float(e[:, GRIP].mean() * 1000)
        m["gt_gripper_agree"] = float(((np.abs(cmd[:, GRIP]) > 0.02) == (np.abs(gt[:, GRIP]) > 0.02)).mean())
        m["gt_jerk_deg"] = float(np.abs(np.diff(gt[:, ARM], 2, axis=0)).mean() * DEG)
    return m


def print_table(rows, cols):
    head = ["config"] + [c[1] for c in cols]
    body = [[r["config"]] + [("–" if r.get(k) is None else format(r[k], f)) for k, _, f in cols] for r in rows]
    w = [max(len(str(x)) for x in col) for col in zip(head, *body)]
    line = lambda xs: "  ".join(str(x).rjust(n) for x, n in zip(xs, w))
    print(line(head))
    print("  ".join("-" * n for n in w))
    for b in body:
        print(line(b))


# ═══════════════════════════════════ mode: replay ═══════════════════════════════════
def mode_replay(a):
    vla = SmolVLA(Path(a.model_dir), peach_delta=a.peach_delta, rlt_ckpt=a.rlt)
    data = Path(a.dataset)
    out_dir = Path(a.out or ROOT / f"runs/replay_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)
    allm = {c: [] for c in a.configs}
    for ep in a.episodes:
        E = Episode(data, ep)
        n = min(len(E.S), a.max_steps)
        print(f"\n[replay] episode {ep}: '{E.task}', {n} ticks", flush=True)
        for c in a.configs:
            cfg = CONFIGS[c]
            vla.set(cfg["steps"], cfg["rtc"])
            ctl = Controller(vla, sync=True, blend=0, rho_max=a.rho_max, replan_every=a.replan_every,
                             smooth_sigma=cfg["sigma"], motion_guard=cfg["guard"], speed_governor=True,
                             seed=a.seed + ep, rl=RLPolicy(a.rl) if a.rl else None)
            ctl.reset(E.S[0])
            gens = {cam: E.frames(cam, n) for cam in CAMS}
            cmds, rhos, guard_ticks = [], [], 0
            for i in range(n):
                imgs = {cam: next(g) for cam, g in gens.items()}
                cmd, info = ctl.step(E.S[i], imgs, E.task)          # open loop: the state comes from the recording
                cmds.append(cmd)
                rhos.append(info["rho"])
                guard_ticks += "motion_guard" in info["flags"]
            ctl.close()
            m = run_metrics(cmds, rhos, gt=E.A[:n])
            m.update(config=c, episode=ep, guard_ticks=guard_ticks, vla_ms=float(np.median(ctl.latencies) * 1e3))
            allm[c].append(m)
            np.savez_compressed(out_dir / f"ep{ep}_{c}.npz", cmd=np.asarray(cmds), gt=E.A[:n], state=E.S[:n],
                                rho=np.asarray(rhos))
            print(f"  {c:7s}: GT arm {m['gt_arm_mae_deg']:.2f} deg (R {m['gt_right_deg']:.2f} / L {m['gt_left_deg']:.2f}) | "
                  f"gripper {m['gt_gripper_mae_mm']:.1f} mm | jerk {m['cmd_jerk_deg']:.3f} deg (demo {m['gt_jerk_deg']:.3f}) | "
                  f"acc max {m['cmd_acc_max']:.0f} | VLA {m['vla_ms']:.0f} ms", flush=True)
    keys = ("gt_arm_mae_deg", "gt_right_deg", "gt_left_deg", "gt_gripper_mae_mm", "gt_gripper_agree", "cmd_jerk_deg",
            "gt_jerk_deg", "cmd_vel_max", "cmd_acc_p99", "cmd_acc_max", "guard_ticks", "vla_ms")
    rows = []
    for c, ms in allm.items():
        r = {"config": c, **{k: float(np.mean([m[k] for m in ms])) for k in keys}}
        r["cmd_vel_max"] = float(np.max([m["cmd_vel_max"] for m in ms]))
        r["cmd_acc_max"] = float(np.max([m["cmd_acc_max"] for m in ms]))
        rows.append(r)
    print(f"\n=== {len(a.episodes)} recorded episodes, open loop, ground truth = the human demo's recorded action ===")
    print_table(rows, [("gt_arm_mae_deg", "arm err [deg]", ".2f"), ("gt_right_deg", "right", ".2f"),
                       ("gt_left_deg", "left", ".2f"), ("gt_gripper_mae_mm", "gripper [mm]", ".1f"),
                       ("gt_gripper_agree", "gripper agree", ".1%"), ("cmd_jerk_deg", "jerk [deg]", ".3f"),
                       ("gt_jerk_deg", "demo jerk", ".3f"), ("cmd_vel_max", "vel max", ".2f"),
                       ("cmd_acc_p99", "acc p99", ".1f"), ("cmd_acc_max", "acc max", ".1f"),
                       ("guard_ticks", "guard ticks", ".0f"), ("vla_ms", "VLA ms", ".0f")])
    for c in a.configs:
        print(f"  {c}: {CONFIGS[c]}")
    (out_dir / "summary.json").write_text(json.dumps({"rows": rows, "per_episode": allm, "configs": CONFIGS,
                                                      "args": vars(a)}, indent=1, default=str))
    print(f"\n[replay] saved -> {out_dir}")


# ═══════════════════════════════════ mode: fake robot (real-time, asynchronous) ═══════════════════════════════════
def mode_fake(a):
    """The asynchronous robot loop at --hz, fed with a recorded episode in real time (state + frames advance with the
    wall clock). Measures VLA latency, plan starvation (the arm waiting for a plan), motor-guard activity and speed."""
    vla = SmolVLA(Path(a.model_dir), peach_delta=a.peach_delta, rlt_ckpt=a.rlt)
    cfg = CONFIGS[a.config]
    vla.set(cfg["steps"], cfg["rtc"])
    E = Episode(Path(a.dataset), a.episode)
    n_frames = min(len(E.S), int(a.seconds * DATA_HZ))
    frames = {cam: list(E.frames(cam, n_frames)) for cam in CAMS}
    ctl = Controller(vla, hz=a.hz, sync=False, rho_max=a.rho_max, replan_every=a.replan_every,
                     smooth_sigma=cfg["sigma"], motion_guard=cfg["guard"], speed_scale=a.speed_scale, seed=None,
                     rl=RLPolicy(a.rl) if a.rl else None)
    imgs0 = {c: frames[c][0] for c in CAMS}
    for _ in range(2):                                                   # warm up the GPU + latency estimate
        ctl.infer(E.S[0], imgs0, E.task)
    ctl.latencies.clear()
    ctl.reset(E.S[0])
    period, t0 = 1.0 / a.hz, time.perf_counter()
    cmds, rhos, guard, loop_ms = [], [], 0, []
    for step in range(int(a.seconds * a.hz)):
        ts = time.perf_counter()
        k = min(int((ts - t0) * DATA_HZ), n_frames - 1)                 # recording time = wall clock
        cmd, info = ctl.step(E.S[k], {c: frames[c][k] for c in CAMS}, E.task)
        cmds.append(cmd)
        rhos.append(info["rho"])
        guard += "motion_guard" in info["flags"]
        loop_ms.append((time.perf_counter() - ts) * 1e3)
        dt = t0 + (step + 1) * period - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
    ctl.close()
    m = run_metrics(cmds, rhos, hz=a.hz)
    m.update(config=a.config, episode=a.episode, hz=a.hz, speed_scale=a.speed_scale,
             vla_ms_p50=float(np.median(ctl.latencies) * 1e3), vla_ms_p90=float(np.percentile(ctl.latencies, 90) * 1e3),
             n_queries=len(ctl.latencies), starved_ticks=ctl.n_starved, guard_ticks=guard,
             loop_ms_p99=float(np.percentile(loop_ms, 99)))
    print(json.dumps(m, indent=1))
    out = Path(a.out or ROOT / f"runs/fake_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({**m, "args": vars(a)}, indent=1, default=str))
    np.savez_compressed(out / "log.npz", cmd=np.asarray(cmds), rho=np.asarray(rhos))
    print(f"[fake] saved -> {out}")


# ═══════════════════════════════════ mode: robot (ROS 2) ═══════════════════════════════════
STATE_JOINTS = ([f"right_joint_{i}" for i in range(1, 8)] + ["right_gripper_right_joint"]
                + [f"left_joint_{i}" for i in range(1, 8)] + ["left_gripper_left_joint"])   # dataset feature names


def mode_robot(a):
    """Real Daksha over ROS 2 (via system Python 3.10 ROS 2 bridge when rclpy is not in this Python env).
    Without --real nothing is published (dry run: ZERO publishers created).

    sub  /RightArmSystem_ordered_joint_states + /LeftArmSystem_ordered_joint_states (sensor_msgs/JointState)
    sub  3 x CompressedImage (or raw Image) --cam-topics in order: cam_global, gripper_left, gripper_right
    """
    import cv2, os, pickle, socket, struct, subprocess

    def _send(conn, obj):
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        conn.sendall(struct.pack("!I", len(data)) + data)

    def _recv(conn):
        hdr = b""
        while len(hdr) < 4:
            ch = conn.recv(4 - len(hdr))
            if not ch:
                return None
            hdr += ch
        (n,) = struct.unpack("!I", hdr)
        buf = bytearray()
        while len(buf) < n:
            ch = conn.recv(min(65536, n - len(buf)))
            if not ch:
                return None
            buf.extend(ch)
        return pickle.loads(buf)

    def _decode_img(item):
        if item[0] == "compressed":
            arr = np.frombuffer(item[1], np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = bgr[:, :, ::-1]
        else:
            _, h, w, enc, raw = item
            buf = np.frombuffer(raw, np.uint8).reshape(h, w, -1)[:, :, :3]
            rgb = buf[:, :, ::-1] if enc.lower().startswith("bgr") else buf
        if rgb.shape[:2] != (480, 640):
            rgb = cv2.resize(np.ascontiguousarray(rgb), (640, 480), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb)

    bridge_py = Path(__file__).resolve().parent / "ros2_bridge.py"
    sock_path = f"/tmp/daksha_ros2_bridge_{os.getpid()}.sock"
    cmd_args = [
        a.ros_python, str(bridge_py),
        "--sock", sock_path,
        "--right-joint-topic", a.right_joint_topic,
        "--left-joint-topic", a.left_joint_topic,
        "--cam-topics", *a.cam_topics,
        "--pub-mode", a.pub_mode,
        "--cmd-topic", a.cmd_topic,
        "--traj-lead-ms", str(a.traj_lead_ms),
    ]
    if a.real:
        cmd_args.append("--real")
    ros_cmd = f"source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID={a.ros_domain_id} && exec " + " ".join(f"'{x}'" for x in cmd_args)
    bridge_proc = subprocess.Popen(["/bin/bash", "-c", ros_cmd])

    # Wait for Unix socket
    t_sock = time.time()
    while not os.path.exists(sock_path):
        if bridge_proc.poll() is not None:
            raise SystemExit(f"[robot] ros2_bridge exited early with code {bridge_proc.returncode}")
        if time.time() - t_sock > 15:
            bridge_proc.terminate()
            raise SystemExit("[robot] timed out waiting for ros2_bridge socket")
        time.sleep(0.05)

    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(sock_path)

    def get_obs():
        _send(conn, {"op": "get"})
        return _recv(conn)

    print(f"[robot] waiting for {a.right_joint_topic}, {a.left_joint_topic}, and 3 cameras ...", flush=True)
    t_wait = time.time()
    first = None
    while True:
        res = get_obs()
        if res is None:
            raise SystemExit("[robot] lost connection to ros2_bridge")
        if res["q"] is not None and all(i in res["imgs"] for i in range(3)):
            imgs0 = {CAMS[i]: _decode_img(res["imgs"][i]) for i in range(3)}
            if all(v is not None for v in imgs0.values()):
                first = (np.array(res["q"], np.float32), imgs0, res["img_counts"])
                break
        if time.time() - t_wait > 20:
            have = [CAMS[i] for i in range(3) if i in res["imgs"]]
            bridge_proc.terminate()
            raise SystemExit(f"[robot] no data after 20 s: right={'ok' if res['has_right'] else 'MISSING'}, "
                             f"left={'ok' if res['has_left'] else 'MISSING'}, cameras={have} of {list(CAMS)} "
                             f"(topics {a.cam_topics})")
        time.sleep(0.05)

    q0, imgs0, counts0 = first
    vla = SmolVLA(Path(a.model_dir), peach_delta=a.peach_delta, rlt_ckpt=a.rlt)
    cfg = CONFIGS["deploy"]
    vla.set(cfg["steps"], cfg["rtc"])
    rl = RLPolicy(a.rl) if a.rl else None
    ctl = Controller(vla, hz=a.hz, sync=False, rho_max=a.rho_max, replan_every=a.replan_every,
                     smooth_sigma=cfg["sigma"], motion_guard=True, speed_scale=a.speed_scale, seed=None, rl=rl,
                     grasp_guard=a.gg)
    for _ in range(2):
        ctl.infer(q0, imgs0, a.task)
    ctl.latencies.clear()
    out_of_range = (q0 < DATA_MIN - 0.10) | (q0 > DATA_MAX + 0.10)
    if out_of_range.any():
        print(f"[robot] WARNING: start state outside the demo range on {[NAMES[i] for i in np.where(out_of_range)[0]]}: "
              f"{q0[out_of_range].round(3)} (check joint convention)", flush=True)
    print(f"[robot] start state {q0.round(3)}\n[robot] {'REAL: publishing commands' if a.real else 'DRY RUN: nothing is published (0 publishers)'}"
          f" | RLT {'on: ' + str(a.rlt) if a.rlt else 'off'}"
          f" | PEACH {'on: ' + str(a.peach_delta) if a.peach_delta else 'off'}"
          f" | RL {'on: ' + str(a.rl) if rl else 'off'} | rho_max {a.rho_max} speed_scale {a.speed_scale} | "
          f"{a.minutes} min", flush=True)
    ctl.reset(q0)
    out = Path(a.out or ROOT / f"runs/robot_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    recorder = None
    if getattr(a, "record_ui", False):
        from label_ui import LiveLabelRecorder
        recorder = LiveLabelRecorder(
            out, port=a.ui_port, video_stride=2,
            meta=dict(model_dir=str(a.model_dir), rl=str(a.rl) if a.rl else None,
                      peach_delta=str(a.peach_delta) if a.peach_delta else None,
                      real=bool(a.real), speed_scale=float(a.speed_scale)),
        )
    grip_hold_until = [0.0, 0.0]
    grip_was_closed = [abs(q0[7]) >= CLOSE_CMD_M, abs(q0[15]) >= CLOSE_CMD_M]
    grip_last_close = [0.038, -0.038]
    log = {k: [] for k in ("t", "state", "cmd", "rho", "flags")}
    period, t0 = 1.0 / a.hz, time.perf_counter()
    prev_counts = list(counts0)
    prev_t_hz = t0
    try:
        for step in range(int(a.minutes * 60 * a.hz)):
            res = get_obs()
            if res is None:
                print("[robot] bridge disconnected", flush=True)
                break
            q = np.array(res["q"], np.float32)
            imgs = {CAMS[i]: _decode_img(res["imgs"][i]) for i in range(3)}
            cmd, info = ctl.step(q, imgs, a.task)
            now_rel = time.perf_counter() - t0
            if getattr(a, "grip_debounce", 0.0) > 0.0:
                for gi, gidx in enumerate(GRIP):
                    if abs(cmd[gidx]) >= CLOSE_CMD_M:
                        if not grip_was_closed[gi]:
                            grip_hold_until[gi] = now_rel + float(a.grip_debounce)
                        grip_was_closed[gi] = True
                        grip_last_close[gi] = float(cmd[gidx])
                    elif now_rel < grip_hold_until[gi]:
                        cmd[gidx] = grip_last_close[gi]
                        info["flags"].append("grip_debounce")
                    else:
                        grip_was_closed[gi] = False
            if a.real:
                _send(conn, {"op": "pub", "cmd": cmd.tolist()})
                _recv(conn)
            vla_ms = float(1e3 * np.median(ctl.latencies[-10:] or [0.0]))
            if recorder is not None:
                recorder.push(now_rel, q, cmd, info["rho"], info["flags"], vla_ms, res["imgs"])
            log["t"].append(now_rel)
            log["state"].append(q)
            log["cmd"].append(cmd)
            log["rho"].append(info["rho"])
            log["flags"].append(",".join(info["flags"]))
            if step % int(a.hz * 5) == 0:
                now = time.perf_counter()
                dt_hz = max(now - prev_t_hz, 1e-3)
                cur_c = res["img_counts"]
                cam_hz = [(cur_c[i] - prev_counts[i]) / dt_hz for i in range(3)]
                prev_counts, prev_t_hz = list(cur_c), now
                e = np.abs(cmd[ARM] - q[ARM]).max() * DEG
                print(f"[robot] t {step / a.hz:6.1f}s rho {info['rho']:.2f} |cmd-state| max {e:5.1f} deg "
                      f"VLA {vla_ms:.0f} ms starved {ctl.n_starved} "
                      f"cam_hz [{cam_hz[0]:.0f},{cam_hz[1]:.0f},{cam_hz[2]:.0f}] flags {info['flags']}", flush=True)
            dt = t0 + (step + 1) * period - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
    except KeyboardInterrupt:
        print("[robot] stopped by user", flush=True)
    finally:
        if recorder is not None:
            recorder.close()
        ctl.close()
        try:
            _send(conn, {"op": "quit"})
        except Exception:
            pass
        conn.close()
        bridge_proc.terminate()
        bridge_proc.wait(timeout=5)
        np.savez_compressed(out / "log.npz", t=np.asarray(log["t"]), state=np.asarray(log["state"]),
                            cmd=np.asarray(log["cmd"]), rho=np.asarray(log["rho"]), flags=np.asarray(log["flags"]))
        m = run_metrics(log["cmd"], log["rho"], hz=a.hz) if log["cmd"] else {}
        m.update(real=a.real, rl=a.rl, vla_ms_p50=float(np.median(ctl.latencies) * 1e3) if ctl.latencies else None,
                 starved_ticks=ctl.n_starved)
        (out / "summary.json").write_text(json.dumps({**m, "args": vars(a)}, indent=1, default=str))
        print(json.dumps(m, indent=1, default=str))
        print(f"[robot] log saved -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("replay", "fake", "robot"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", default=str(DEFAULT_MODEL))
        p.add_argument("--dataset", default=str(DEFAULT_DATA))
        p.add_argument("--rho-max", type=float, default=None,
                       help="absolute cap on the plan playback rate (default: the RL policy's training cap, 1.5 without RL)")
        p.add_argument("--replan-every", type=int, default=27, help="plan steps between VLA queries (plan = 40)")
        p.add_argument("--rl", default=None, help="RL policy checkpoint (.pt); default: VLA + deploy layer only")
        p.add_argument("--rlt", default=None, help="ROBOTIS Vision-Conditioned RLT checkpoint (rlt_policy.pt)")
        p.add_argument("--peach-delta", default=None, help="PEACH Option 2 delta checkpoint (peach_vla_delta.pt) for conveyor motion conditioning")
        p.add_argument("--grasp-guard", choices=["on", "off"], default="on",
                       help="slow the plan around grasps/releases, wait for a firm grip, cap the carry speed (default on)")
        p.add_argument("--carry-rho", type=float, default=None,
                       help="grasp guard: max playback rate while a gripper holds the parcel (default: the RL policy's "
                            "training value, else 1.5)")
        p.add_argument("--event-rho", type=float, default=1.0,
                       help="grasp guard: playback rate near gripper events (default 1.0 to avoid slowing below 1x)")
        p.add_argument("--out", default=None)
    rb = sub.choices["robot"]
    rb.add_argument("--real", action="store_true", help="publish commands (default: dry run)")
    rb.add_argument("--record-ui", action="store_true", help="launch live Web Labeling & Episode Recording UI (http://localhost:8765)")
    rb.add_argument("--ui-port", type=int, default=8765, help="port for the live labeling Web UI")
    rb.add_argument("--grip-debounce", type=float, default=0.5,
                    help="minimum seconds to hold a fresh gripper close before allowing re-open (default 0.5s; 0 to disable)")
    rb.add_argument("--minutes", type=float, default=2.0)
    rb.add_argument("--hz", type=float, default=30.0)
    rb.add_argument("--speed-scale", type=float, default=1.0)
    rb.add_argument("--task", default=TASK)
    rb.add_argument("--right-joint-topic", default="/RightArmSystem_ordered_joint_states")
    rb.add_argument("--left-joint-topic", default="/LeftArmSystem_ordered_joint_states")
    rb.add_argument("--cam-topics", nargs=3, default=[
        "/global/global_camera/color/image_raw/compressed",
        "/gripper_left/gripper_left_camera/color/image_rect_raw/compressed",
        "/gripper_right/gripper_right_camera/color/image_rect_raw/compressed",
    ])
    rb.add_argument("--ros-python", default="/usr/bin/python3")
    rb.add_argument("--ros-domain-id", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    rb.add_argument("--pub-mode", choices=["joint_cmd", "mit"], default="joint_cmd")
    rb.add_argument("--cmd-topic", default="/joint_cmd")
    rb.add_argument("--traj-lead-ms", type=float, default=50.0)
    r = sub.choices["replay"]
    r.add_argument("--episodes", type=int, nargs="+", default=[3, 40, 120])
    r.add_argument("--configs", nargs="+", default=["raw", "deploy"], choices=sorted(CONFIGS))
    r.add_argument("--max-steps", type=int, default=990)
    r.add_argument("--seed", type=int, default=0)
    f = sub.choices["fake"]
    f.add_argument("--episode", type=int, default=40)
    f.add_argument("--config", default="deploy", choices=sorted(CONFIGS))
    f.add_argument("--hz", type=float, default=30.0, help="control loop rate")
    f.add_argument("--seconds", type=float, default=20.0)
    f.add_argument("--speed-scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.rl:                        # the policy must run with the speed cap it was trained with
        import torch
        ck = torch.load(a.rl, map_location="cpu", weights_only=False)
        trained_cap = float(ck["env_cfg"].get("rho_max", 1.5))
        if a.rho_max is None:
            a.rho_max = trained_cap
        elif a.rho_max < trained_cap:
            print(f"[rl] note: --rho-max {a.rho_max} is below the cap the policy was trained with ({trained_cap}); "
                  "it will run slower than in training", flush=True)
        if ck.get("model"):
            print(f"[rl] policy trained on the plans of: {ck['model']}  (this run: {a.model_dir})", flush=True)
    if a.rho_max is None:
        a.rho_max = 1.5
    a.gg = None
    if a.grasp_guard == "on":
        trained = ck["env_cfg"] if a.rl else {}
        a.gg = {k: float(trained.get(k, GUARD_DEFAULTS[k])) for k in ("event_rho", "confirm_rho", "carry_rho")}
        if a.carry_rho is not None:
            a.gg["carry_rho"] = a.carry_rho
        if getattr(a, "event_rho", None) is not None:
            a.gg["event_rho"] = a.event_rho
        if a.rl and not trained.get("grasp_guard", False):
            print("[rl] note: this policy was trained without the grasp guard; the guard still runs (it only slows "
                  "the plan down near grasps / while carrying). --grasp-guard off restores the old behaviour", flush=True)
    print(f"[guard] grasp guard {'on: ' + str(a.gg) if a.gg else 'off'}", flush=True)
    {"replay": mode_replay, "fake": mode_fake, "robot": mode_robot}[a.mode](a)


if __name__ == "__main__":
    main()
