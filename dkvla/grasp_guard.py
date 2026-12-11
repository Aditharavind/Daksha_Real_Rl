"""Grasp guard: a deterministic cap on the plan playback rate (rho) around grasps, releases and while carrying.

Why: on the robot (runs/daksha_rl_logs/01_real_cl_15) the RL played the plan at rho ~2.0 straight through every grasp.
The arm never paused while the fingers closed (human demos: median 8.5 ticks of pause after the close command), so
the hand left before the grip was firm and the parcel slipped. Gripper closure runs in physical time, arm motion in
plan time; speeding up the plan breaks that timing.

The same class (copy in inference/infer_daksha.py, checked by tests/test_rl_parity.py) runs in every training world
and on the robot, so the policy is trained with the rule it will be deployed with:

1. event:   a gripper moves more than GRIP_EVENT_M within [ptr - event_back, ptr + event_fwd] of the plan
            -> rho <= event_rho (1.0 = the demonstrated timing around grasps, handover and the drop)
2. settle:  a gripper close starts within the next settle_lead plan steps -> hold (rho -> 0) until that arm's
            measured joints are still (max |dq| < settle_vel per tick) or settle_max ticks have passed
3. confirm: after the plan's close command -> rho <= confirm_rho until the measured closure reaches HOLD_MIN_M
            (a firm grip) or confirm_max ticks have passed
4. carry:   a measured closure in the holding band [HOLD_MIN_M, HOLD_MAX_M] -> rho <= carry_rho

The targets are combined (min) and smoothed (down / up rates per tick) so the cap never steps the playback rate.
"""
from __future__ import annotations

import numpy as np

GRIP_EVENT_M = 0.0035
CLOSE_CMD_M = 0.015          # |plan gripper| above this = close command (open < 0.010, holding 0.027-0.036)
HOLD_MIN_M = 0.022           # measured closure: grip is firm
HOLD_MAX_M = 0.0375          # above this the fingers closed on nothing (~0.039)
GRIP_IDX = (7, 15)
ARM_IDX = (slice(0, 7), slice(8, 15))

GUARD_DEFAULTS = dict(event_rho=0.85, event_back=10, event_fwd=13, settle_lead=4, settle_vel=0.0044, settle_max=4,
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
