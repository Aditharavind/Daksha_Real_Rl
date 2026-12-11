"""PEACH (arXiv:2612.05027) Visual Motion Pathway for Daksha moving-conveyor grasping.

Reads T=8 recent 15 Hz cam_global workspace frames (64x80 RGB, 0.53s history) ->
SpatialSoftmax 2D Keypoint CNN -> 2-layer LSTM -> Motion Token m_t (128-dim)
supervised with auxiliary 2D foreground (u, v, du/dt, dv/dt, energy) loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmaxKeypointCNN(nn.Module):
    def __init__(self, n_kp: int = 16):
        super().__init__()
        self.n_kp = n_kp
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, n_kp, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, H, W) in [0, 1] -> keypoints (N, 2*n_kp) in [-1, 1]."""
        feat = self.conv(x)  # (N, K, h, w)
        N, K, h, w = feat.shape
        probs = F.softmax(feat.reshape(N, K, h * w), dim=-1).reshape(N, K, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=probs.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=probs.dtype)
        ex = (probs.sum(dim=2) * xs[None, None, :]).sum(dim=-1)
        ey = (probs.sum(dim=3) * ys[None, None, :]).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)  # (N, 2*K)


class PEACHMotionEncoder(nn.Module):
    """Encodes an 8-frame temporal window of cam_global into a 128-dim Motion Token m_t."""

    def __init__(self, n_kp: int = 16, d_motion: int = 128):
        super().__init__()
        self.n_kp, self.d_motion = n_kp, d_motion
        self.kp_cnn = SpatialSoftmaxKeypointCNN(n_kp=n_kp)
        # Per-step input = keypoints (2*n_kp) + frame-to-frame delta keypoints (2*n_kp)
        self.lstm = nn.LSTM(input_size=4 * n_kp, hidden_size=d_motion, num_layers=2, batch_first=True)
        self.norm = nn.LayerNorm(d_motion)
        self.pv_head = nn.Sequential(
            nn.Linear(d_motion, 64),
            nn.SiLU(),
            nn.Linear(64, 5),  # (u, v, du/dt, dv/dt, energy)
        )

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """seq: (B, T, 3, H, W) float in [0, 1] -> (m_t (B, d_motion), pv_pred (B, 5))."""
        B, T, C, H, W = seq.shape
        kps = self.kp_cnn(seq.reshape(B * T, C, H, W)).reshape(B, T, -1)
        dkps = torch.zeros_like(kps)
        dkps[:, 1:] = kps[:, 1:] - kps[:, :-1]
        inp = torch.cat([kps, dkps], dim=-1)
        out, _ = self.lstm(inp)
        m = self.norm(out[:, -1])
        pv = self.pv_head(m)
        return m, pv


def gather_motion_windows(cache: dict, ep_ids, frame_ids, win_len: int = 8):
    """Gather (B, win_len, 3, H, W) float32 in [0,1] and target pv (B, 5) from peach_motion_cache.pt."""
    stride = int(cache["stride"])
    frames_list = cache["frames"]
    pv_list = cache["pv"]
    seqs, pvs = [], []
    for e, f in zip(ep_ids, frame_ids):
        ef = frames_list[int(e)]
        epv = pv_list[int(e)]
        M = len(ef)
        idx_end = min(max(int(f) // stride, 0), M - 1)
        idxs = [max(0, idx_end - (win_len - 1 - k)) for k in range(win_len)]
        seqs.append(ef[idxs])       # (T, H, W, 3) uint8
        pvs.append(epv[idx_end])    # (5,) float32
    seq_t = torch.stack(seqs, 0).permute(0, 1, 4, 2, 3).float().div_(255.0)
    pv_t = torch.stack(pvs, 0).float()
    return seq_t, pv_t
