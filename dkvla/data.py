"""Reader for the Daksha conveyor dataset (LeRobot v2.1: one parquet + one mp4 per camera per episode)."""
from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd

CAMS = ("cam_global", "cam_gripper_left", "cam_gripper_right")
# order of the 16-dim state/action vector: right arm (7 joints + gripper), left arm (7 joints + gripper)
NAMES = [f"R{i}" for i in range(1, 8)] + ["Rg"] + [f"L{i}" for i in range(1, 8)] + ["Lg"]
ARM = np.r_[0:7, 8:15]                    # the 14 arm joints
GRIP = np.array([7, 15])                  # gripper channels (metres, 0..0.044; left is mirrored: -0.044..0)
HZ = 30


class Dataset:
    def __init__(self, root):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.n_episodes = int(self.info["total_episodes"])
        self.tasks = [json.loads(l)["task"] for l in (self.root / "meta/tasks.jsonl").read_text().splitlines() if l.strip()]

    def episode(self, i: int) -> "Episode":
        return Episode(self, i)


class Episode:
    def __init__(self, ds: Dataset, i: int):
        self.ds, self.i = ds, i
        df = pd.read_parquet(ds.root / ds.info["data_path"].format(episode_chunk=i // ds.info["chunks_size"], episode_index=i))
        self.S = np.stack(df["observation.state"].values).astype(np.float32)
        self.A = np.stack(df["action"].values).astype(np.float32)
        self.task = ds.tasks[int(df["task_index"].iloc[0])]

    def __len__(self):
        return len(self.S)

    def video(self, cam: str) -> Path:
        return self.ds.root / self.ds.info["video_path"].format(
            episode_chunk=self.i // self.ds.info["chunks_size"], video_key=f"observation.images.{cam}", episode_index=self.i)

    def frames_at(self, cam: str, idxs) -> dict[int, np.ndarray]:
        """decode sequentially, keep only the requested frame indices -> {idx: (H,W,3) uint8}"""
        want, out = set(int(k) for k in idxs), {}
        if not want:
            return out
        last = max(want)
        with av.open(str(self.video(cam))) as c:
            for k, fr in enumerate(c.decode(video=0)):
                if k in want:
                    out[k] = fr.to_ndarray(format="rgb24")
                if k >= last:
                    break
        return out

    def glitch(self) -> np.ndarray:
        """ticks where the recorded action jumps by > 0.5 rad in one tick (an encoder glitch seen once in the data)"""
        d = np.abs(np.diff(self.A[:, ARM], axis=0)).max(1)
        g = np.zeros(len(self.A), bool)
        g[1:] |= d > 0.5
        g[:-1] |= d > 0.5
        return g
