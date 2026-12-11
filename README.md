# Daksha_Real_Rl — Real-World RL + Vision-Language-Action (SmolVLA) for Dual-Arm Manipulation

End-to-end real-robot reinforcement learning and deployment stack for **Daksha** (dual 7-DoF arms + 2 parallel grippers = **16-DoF** at **30 Hz** with 3 RGB cameras), combining:
1. **Frozen 70k SmolVLA + Real-Time Chunking (RTC)** (~95–100 ms async vision-language-action planner),
2. **Vision-Conditioned ROBOTIS RL Tokens + 4-Stage TD3+BC (`RLT_v1` → `RLT_v2`)** trained on **302 real labeled 3-camera robot episodes + 298 human demos**,
3. **Real-Dynamics Replay-World PPO (`M_sim_j15` → `M_sim_v2_rho20`)** for dynamic **2.0× speed optimization**, lag/gravity-sag lead compensation, and ultra-smooth execution (`0.049°` jerk),
4. **Closed-Loop MuJoCo PPO (`CL_merged_v2`)** & **PEACH Option 2 Motion Pathway** (benchmarked baselines), and
5. **Real-Time Safety & Control Layer** (`GraspGuard`, `MotionGuard` with kinematic braking, cosine crossfade, Gaussian plan smoothing, rising-edge `0.5 s` grip debounce, and a live 3-camera Web Labeling UI).

![Daksha Speed and Accuracy Summary](assets/daksha_speed_accuracy_summary.png)

---

## 1. Two-System Architecture (Real-Time Inference Pipeline)

Instead of forcing one large VLM to control motors at 30 Hz, Daksha splits control into **System 1 (Vision Brain, ~10 Hz async)** and **System 2 (Fast RL Reflex + Safety Guards, 30 Hz sync)**:

```mermaid
flowchart TD
    OBS["3 RGB Cameras (cam_global, cam_gripper_left, cam_gripper_right)<br/>+ 16-D Measured Joint/Gripper State s_t (30 Hz)"]

    subgraph SYS1["System 1 — Vision Brain (~10 Hz Async, ~95 ms on RTX 5060 Ti)"]
        VLM["Frozen SmolVLA VLM Prefix<br/>(SmolVLM2-500M, 16 layers)"]
        FLOW["Flow-Matching Action Expert<br/>(6 Denoise Steps + Guided RTC)<br/>→ Raw 40-Step Plan A_vla (40×16)"]
        POOL["Adaptive Avg Pool<br/>VLM Prefix → K=64 Tokens (64×960)"]
        ENC["RL Token Encoder (2-Layer Transformer)<br/>[READOUT] + 64 Tokens → RL Token z_t (256-D)"]
        ACTMLP["RLT Action MLP (TD3+BC)<br/>(z_t, s_t, A_vla[:16]) → tanh-Bounded ΔA<br/>+ 3-Step Cosine Ramp-In + σ=2.0 Smooth"]
    end

    subgraph SYS2["System 2 — Fast RL Reflex & Safety (30 Hz Sync, <1 ms)"]
        SMOOTH["Gaussian Plan Smoothing (σ=2.5, arms only)<br/>+ 8-Tick Cosine Crossfade"]
        PPO["30 Hz PPO Actor (M_sim_v2_rho20)<br/>Obs: 133-D (state + plan lookahead + lag)<br/>Out: 16-D Residual + Playback Speed ρ ∈ [0.85, 2.0]"]
        GG["GraspGuard (Phase-Aware Speed Envelope)<br/>Free Motion: 2.0× | Carry: 1.45× | Event: 1.0× | Hold/Confirm: 0.45–0.60×"]
        MG["Safety Filter + MotionGuard (Kinematic Braking)<br/>+ 0.5s Rising-Edge Grip Debounce"]
    end

    CMD["16-D Smooth, Fast Joint Commands → ROS 2 /joint_cmd (30 Hz)"]

    OBS --> VLM
    VLM --> FLOW
    VLM --> POOL --> ENC --> ACTMLP
    FLOW --> ACTMLP
    ACTMLP --> SMOOTH
    OBS --> PPO
    SMOOTH --> PPO
    PPO --> GG --> MG --> CMD
```

---

## 2. Step-by-Step: How the RL Token (`z_t`) Works & Passes Through the Network

A major challenge in applying RL on top of a 500M-parameter VLA is that backpropagating RL gradients directly into the VLM is slow, unstable, and overfits on real-robot datasets. Following **ROBOTIS RL Tokens (RLT)**, we compress the frozen VLM's rich multi-camera representation into a single compact **256-D RL Token `z_t`** (`training/vision_rlt/train_rlt_daksha.py`):

### Exact Tensor Flow of the RL Token
1. **Capture Contextualized VLM Prefix (`O_hat`):**
   - During SmolVLA's forward pass (`vlm_with_expert.forward`), the frozen 16-layer VLM attends jointly across all **3 RGB cameras** (`cam_global`, `cam_gripper_left`, `cam_gripper_right`), the **language prompt** (`"pick the package from conveyor and put into the box"`), and the **robot state**.
   - A forward wrapper captures the contextualized prefix hidden states:
     `O_hat ∈ R^(B × L × 960)` (where `D_vlm = 960`).
2. **Sequence Pooling to Fixed Visual Tokens (`K = 64`):**
   - We apply `F.adaptive_avg_pool1d` along the sequence dimension `L → K = 64`:
     `O_pool ∈ R^(B × 64 × 960)` (stored in `fp16` during offline caching).
3. **Compressing into One RL Token (`RLTokenEncoder` $\Pi_\phi$):**
   - Project `960 → 256` (`Linear(960, 256)`).
   - Prepend a learnable **`[READOUT]` token** `r ∈ R^(1 × 1 × 256)` and add learned positional embeddings `pos ∈ R^(1 × 65 × 256)`.
   - Pass through a **2-layer Pre-Norm Transformer Encoder** (`d_model=256, nhead=4, GELU`) and take index `0` (`[READOUT]` output) + `LayerNorm`:
     **`z_t = Π_φ(O_pool) ∈ R^(B × 256)`**
4. **How `z_t` Is Trained (Stage 1 — Self-Supervised Autoregressive Reconstruction):**
   - A training-only causal Transformer Decoder $D_\psi(z_t, O_{\text{pool}}^{(1:i-1)}) \to \tilde{O}_{\text{pool}}^{(i)}$ reconstructs all 64 VLM tokens autoregressively using **only `z_t`** as its bottleneck:
     $$\mathcal{L}_{\text{Stage1}} = \mathbb{E}\left[\|D_\psi(z_t, O_{\text{pool}}^{<i}) - O_{\text{pool}}\|_2^2\right]$$
   - Because the decoder must reconstruct every visual/semantic token from `z_t`, `z_t` is forced to retain parcel position, slip state, gripper alignment, and handover geometry.
   - After Stage 1 (`recon_mse = 0.01305` on `26,648` chunks), **the decoder $D_\psi$ is discarded and $\Pi_\phi$ is frozen**.
5. **How `z_t` Feeds Both the Actor and Twin Critics (Stages 2–4 & Live Inference):**
   - **Actor (`ActionMLP` $\pi_\theta$):** Concatenates `[z_t (256), s_norm (16), flatten(A_vla_norm[:16]) (256)]` = **`528-D`** → 3-layer MLP (`528 → 256 → 256 → 256` with `LayerNorm + ReLU`) → outputs a **`tanh`-bounded residual** (`max_res = 0.25` in normalized action space):
     $$\hat{A}_{1:16} = A_{\text{vla}, 1:16} + \text{max\_res} \cdot \tanh\!\big(f_\theta(z_t, s_t, A_{\text{vla}})\big)$$
   - **Twin Critics ($Q_1, Q_2$):** Concatenate `[z_t (256), s_norm (16), flatten(A_chunk) (256)]` = **`528-D`** → two independent 3-layer MLPs outputting scalar discounted return $Q(z_t, s_t, A) \in [0, 1]$.
   - **Live Inference Continuity (`deploy/infer_daksha.py`):** The 16-step RLT correction $\Delta A$ is temporally smoothed (`Gaussian σ = 2.0`), ramped in over the first 3 ticks (`[0.15, 0.55, 0.85]`) to preserve RTC step-0 continuity, and faded smoothly across ticks `16..23`. Total runtime overhead on RTX 5060 Ti: **`~0–2 ms`**.

---

## 3. Vision-Based Offline/Online RL: 4-Stage TD3+BC + CQL (`RLT_v1` → `RLT_v2`)

Implemented in [`training/vision_rlt/train_rlt_daksha.py`](training/vision_rlt/train_rlt_daksha.py).

### Real-World Data Collection & Quality Gate (`deploy/label_ui.py`)
Using our live Web Labeling UI (`http://<robot-ip>:8765`), we collected **339 real robot episodes** across **Run 12** (`173` eps) and **Run 14** (`166` eps) with 3-camera H.264 video + 30 Hz telemetry and **6 stage-aware outcome labels**:

| Label | Key | Stage Reached | Terminal Reward $r_T$ | Used in BC Mask ($\mathbb{1}_{\text{succ}}$) |
|---|---|---|---|---|
| `full_success` | `[1]` | `bin` | **`1.00`** | **Yes (`1.0`)** |
| `bin_drop_fail` | `[3]` | `right_picked` | **`0.60`** | No (`0.0`) |
| `right_grasp_fail` | `[2]` | `left_picked` | **`0.35`** | No (`0.0`) |
| `slipped` | `[4]` | `slipped` | **`0.20`** | No (`0.0`) |
| `missed_pick` | `[5]` | `missed_pick` | **`0.00`** | No (`0.0`) |
| `did_not_pick` | `[6]` | `did_not_pick` | **`0.00`** | No (`0.0`) |

- **Automatic Data Hygiene:** Filters out any episode with missing video, `< 4.0 s` active duration, or `< 12°` arm motion → **`302` clean real episodes (`161,551` ticks ≈ 90 min)**: `44 full_success`, `102 did_not_pick`, `101 slipped`, `20 right_grasp_fail`, `19 missed_pick`, `16 bin_drop_fail`.
- **Pause-Gap Splitting:** Any mid-episode human pause (`dt > 0.2 s`) splits the trajectory so no 16-step chunk bridges a pause.

### The 4 Training Stages
- **Stage 0 (Cached Extraction):** Run frozen 70k SmolVLA once over `298` human demos + `302` real episodes (`26,648` chunks total, `stride = 16`, `H = 16`).
- **Stage 1 (RL Token Encoder):** `3,500` steps of autoregressive VLM token reconstruction (`recon_mse = 0.01305`), then freeze $\Pi_\phi$.
- **Stage 2 (Positive-Only BC Warmup):** `4,000` steps training $\pi_\theta$ **only on positive trajectories** (`298` demos + `44` real `full_success`) with `10%` VLA-chunk dropout (`A_drop`, forcing $\pi_\theta$ to use `z_t` and `s_t`) + temporal jerk smoothness penalty:
  $$\mathcal{L}_{\text{Stage2}} = \mathbb{E}_{\text{succ}}\!\left[\|\hat{A} - A_{\text{data}}\|_2^2\right] + w_{\text{jerk}}\,\mathbb{E}\!\left[\|\Delta^2 \hat{A}_{\text{arm}}\|_2^2\right]$$
- **Stage 3 (Twin Critic Warmup on Real Outcomes + CQL Conservatism):** `3,500` steps with chunk discount $\beta = \gamma^{16}$ ($\gamma = 0.99$) and Polyak target networks ($\tau = 0.005$):
  - **Key fix vs synthetic negatives:** Earlier offline RLT using synthetic Gaussian negatives regressed to `2.04°` MAE. Replacing synthetic negatives with **real failure rollouts** (on-policy SARSA-style next-chunk targets for failures + explicit 50/50 positive/negative balancing + mild CQL OOD penalty `0.15 * ReLU(Q(a_ood) - 0.5)^2`) prevented Q-explosion and boosted held-out **Critic Q-separation to `3.51×`** (`0.1664` real success vs `0.0474` real fail; `0.0511` `did_not_pick`, `0.0324` `slipped`).
- **Stage 4 (Off-Policy TD3+BC Joint RL):** `4,500` steps optimizing:
  $$\mathcal{L}_\pi = -\frac{\mathbb{E}[Q_{\min}(z_t, s_t, \hat{A} + \sigma\epsilon)]}{|\bar{Q}|} + \lambda_{\text{BC}}\,\mathbb{E}\!\left[\mathbb{1}_{\text{succ}}\|\hat{A} - A_{\text{data}}\|_2^2\right] + w_{\text{jerk}}\,\mathbb{E}\!\left[\|\Delta^2 \hat{A}_{\text{arm}}\|_2^2\right]$$
  with $\lambda_{\text{BC}} = 25.0$, $w_{\text{jerk}} = 1.0$, and `max_res = 0.25`.

---

## 4. All RL & Policy Methods Tried & Compared

### Method A1 — Real-Matched Replay-World PPO (`M_sim_j15` → `M_sim_v2_rho20`) 🏆 *Best Speed & Smoothness*
- **Files:** [`training/ppo/train_rl.py`](training/ppo/train_rl.py), [`training/ppo/sysid.py`](training/ppo/sysid.py), [`dkvla/replay_env.py`](dkvla/replay_env.py), [`dkvla/sim_world.py`](dkvla/sim_world.py), [`dkvla/grasp_guard.py`](dkvla/grasp_guard.py).
- **Real-Hardware System ID (`configs/sysid_real_v3.json`):** Fitted on `108,000` real autonomous ticks from Run 12:
  - Per-joint arm model $q_{t+1} = q_t + \alpha_j(a_{t-d_j} - q_t) + b_j$ (**`0.112°` mean one-step RMSE**, capturing ~200 ms arm lag & `0.8–1.3°` gravity sag).
  - Per-gripper rate-limited model (**`0.69–0.75 mm` RMSE**, capturing that real grippers are **3×–4.5× slower** than teleop demos).
- **PPO Actor (`30 Hz`, `< 1 ms`, no images):**
  - **133-D Observation:** Normalized `state (16)` + VLA plan lookahead at `ptr+0, +5, +10 (48)` + relative tracking error `plan(ptr+5/10) - state (32)` + `[ptr/H, since/K, grip_event_soon] (3)` + `prev_action (17)` + `filtered_action (17)`.
  - **17-D Action:** Low-pass filtered (`β = 0.20`) → **16-D residual** (lag/gravity-sag lead compensation + anti-chatter) + **dynamic playback rate $\rho \in [0.85, 2.0]$**.
- **Breakthrough (`M_sim_j15` → `M_sim_v2_rho20`):**
  - Run 12 telemetry proved the hardware had `58%+` unused velocity headroom (`1.30°` tracking lag), while `M_sim_j15` stayed conservative (`w_speed=0.08`, `rho_max=1.6`, `event_rho=0.85`).
  - Retraining `20M` steps on `sysid_real_v3.json` with **`rho_max = 2.0`, `w_speed = 0.18`, `event_rho = 1.0`, `carry_rho = 1.45`** jumped sim IN-BIN **`52.2% → 60.9%`**, cut cycle time **`17.7 s → 13.3 s`**, and on the real robot (`13b`) delivered **`+40.1%` faster speed (`1.05× → 1.48×` mean, `2.00×` peak)** at **`0.049°` jerk** with **`-28%` less left-gripper chatter**.

### Method A2 — Closed-Loop MuJoCo PPO (`CL_merged_v2`)
- **Files:** [`training/ppo/train_closed_loop_rl.py`](training/ppo/train_closed_loop_rl.py), [`dkvla/closed_loop_env.py`](dkvla/closed_loop_env.py).
- Trained `2M` steps (`96` parallel MuJoCo envs, task-first rewards, $\gamma = 0.995$). Improved `4.2×` over baseline in MuJoCo (`8.7%` CL in-bin, `65%` pick), but MuJoCo contact/visual sim-to-real gap made Method A1 (`M_sim_v2`) significantly stronger and faster on real hardware.

### Method B — Vision-Conditioned ROBOTIS RLT (`RLT_v1_real` → `RLT_v2_real`) 🏆 *Best Visual Accuracy & Failure Rejection*
- **File:** [`training/vision_rlt/train_rlt_daksha.py`](training/vision_rlt/train_rlt_daksha.py).
- Stacks directly inside System 1 on top of 70k SmolVLA (`~0 ms` latency overhead) and feeds visually-refined chunks into System 2 (`M_sim_v2_rho20`).

### Method C — PEACH Option 1 & Option 2 (8-Frame Conveyor Motion Pathway) — ❌ *Failed / Hesitant on Real Robot*
- **Files:** [`training/peach/train_peach_vla.py`](training/peach/train_peach_vla.py), [`training/peach/train_peach_lite.py`](training/peach/train_peach_lite.py), [`dkvla/peach_motion.py`](dkvla/peach_motion.py).
- **Architecture:** Added a 16-keypoint Spatial-Softmax CNN + 2-layer Motion LSTM over an 8-frame `15 Hz` `cam_global` history window, injected into the trainable 100M SmolVLA Action Expert (`peach_vla_delta.pt`, `199 MB`).
- **Why It Failed on the Real Robot (`Runs 06 & 07`):**
  - Even though offline MAE looked close to base 70k SmolVLA (`2.146°` NEW, `1.476°` OLD), on the real robot PEACH Option 2 became **noticeably more hesitant** — only **`37%` active motion** vs **`51%`** for pure 70k SmolVLA (`Run 06`), achieving **`0` full end-to-end bin cycles**.
  - **Root cause:** Without a dedicated parcel-only object tracker, the unsupervised 16-keypoint CNN on `cam_global` latched onto robot-arm/background motion rather than pure conveyor parcel velocity, injecting noisy motion embeddings that caused hesitation.
  - **Verdict:** Dropped from the production stack in favor of **pure 70k SmolVLA + Vision RLT (TD3+BC) + `M_sim_v2_rho20` PPO**.

---

## 5. Verified Real-Robot & Offline Results

![Morning vs M_sim_v2 Comparison](assets/daksha_morning_vs_rho20_comparison.png)

### Real-Robot Progression (`starlord`, RTX 5060 Ti, 30 Hz)

| Run | Stack | Mean Speed (`rho`) | Peak `p90 / max` | Jerk (`deg`) | Track Err | Key Real-Robot Outcome |
|---|---|---:|---:|---:|---:|---|
| `04` (Dec 9) | 70k VLA Alone | `0.89×` | `1.00× / 1.00×` | `0.025°` | `0.67°` | Heavy gripper chatter (`42/min`), slow (`51%` active) |
| `06–07` (Dec 9) | **PEACH Option 2** (± `M_sim_j15`) | `0.90–0.96×` | `1.00–1.20×` | `0.024°` | `0.68°` | **❌ Failed / Dropped:** Hesitant (`37%` active vs `51%` VLA), `0` bin cycles |
| `08` (Dec 9) | 70k + **`CL_merged_v2`** (MuJoCo PPO) | `0.95×` | `1.18× / 1.35×` | `0.032°` | `0.74°` | `5/9` right handovers, conservative (sim-to-real gap) |
| `12` (Dec 10, 60m) | 70k + `M_sim_j15` (`rho 1.6`) | `1.05×` | `1.17× / 1.42×` | `0.030°` | `0.70°` | `12.8%` full_success (`19/148`), `37.8%` slip, `9.5%` bin fail |
| `13b` (Dec 10) | 70k + **`M_sim_v2_rho20`** | **`1.48×`** | **`1.99× / 2.00×`** | **`0.049°`** | **`0.75°`** | **`+40.1%` faster**, `66.7%` ticks `>1.3×`, `-28%` L-chatter, `96 ms` |
| `14` (Dec 11, 60m) | 70k + `RLT_v1` + `M_sim_v2` | `1.13×` | `1.52× / 2.00×` | `0.071°` | `1.08°` | **`16.2%` full_success (`+27%`)**, `-86%` bin fail (`1.3%`), `-59%` R-handover fail (`3.9%`), fastest `14.3 s` |
| `15` (Dec 11, 10m) | 70k + **`RLT_v2`** + **`M_sim_v2`** | **`1.15×`** | **`1.56× / 2.00×`** | **`0.064°`** | **`1.01°`** | Smoother (`-10%` jerk vs `RLT_v1`), `98.6 ms`, `0` starved |

### Vision RLT Offline Progression (`RLT_v1` → `RLT_v2`)

| Metric | `RLT_v1` (`148` real eps) | **`RLT_v2` (`302` real eps + jerk reg)** |
|---|---:|---:|
| **Held-Out Critic Q (`succ / fail`)** | `0.125 / 0.094` (`1.33×`) | **`0.166 / 0.047` (`3.51×`)** *(dnp `0.051`, slip `0.032`)* |
| **Held-Out MAE (`NEW / OLD / REAL`)** | `1.55° / 1.57° / 1.83°` | **`1.53° / 1.43° / 1.73°`** |
| **Step-0 MAE (`NEW / OLD / REAL`)** | `1.08° / 1.32° / 1.62°` | **`0.98° / 1.10° / 1.42°`** |

---

## 6. Repository Layout

```text
Daksha_Real_Rl/
├── deploy/
│   ├── infer_daksha.py          # Full 2-system deploy stack (SmolVLA + RTC + RLT + PPO + Guards)
│   ├── label_ui.py              # Live 3-camera Web Labeling & Episode Recorder (:8765)
│   └── ros2_bridge.py           # ROS 2 Humble <-> Conda Unix-socket bridge
├── training/
│   ├── ppo/
│   │   ├── train_rl.py          # Method A1: Real-matched Replay-World PPO (M_sim_v2_rho20)
│   │   ├── train_closed_loop_rl.py # Method A2: Closed-Loop MuJoCo PPO (CL_merged_v2)
│   │   ├── sysid.py             # Real-hardware system identification fitter
│   │   └── precompute_plans.py  # Offline SmolVLA chunk precomputation
│   ├── vision_rlt/
│   │   └── train_rlt_daksha.py  # Method B: 4-Stage ROBOTIS RL Tokens + TD3+BC + CQL + Jerk Reg
│   ├── peach/
│   │   ├── train_peach_vla.py   # Method C: PEACH Option 2 Motion Pathway + Action Expert
│   │   ├── train_peach_lite.py  # PEACH Option 1 lightweight motion conditioning
│   │   └── extract_conveyor_motion.py
│   └── run_post70k_both_rl.sh   # End-to-end training orchestrator
├── dkvla/                       # ReplayWorld, SimWorld, ClosedLoopEnv, GraspGuard, PEACH modules
├── configs/                     # sysid_real_v2/v3.json, smolvla_config.json, joint_map.json
└── assets/                      # Real-robot speed, jerk, and accuracy comparison charts
```

---

## 7. Quickstart Commands

### Real-Robot Deployment (`deploy/infer_daksha.py`)
```bash
# Dry-run safety check (0 ROS publishers)
python deploy/infer_daksha.py robot --minutes 1 \
  --rlt rlt/rlt_v2_real.pt --rl rl/M_sim_v2_rho20_last.pt --rho-max 2.0

# Real robot: Max Speed + Smoothness (70k SmolVLA + M_sim_v2_rho20)
python deploy/infer_daksha.py robot --real --minutes 10 \
  --rl rl/M_sim_v2_rho20_last.pt --rho-max 2.0

# Real robot: Full Vision RLT v2 + M_sim_v2_rho20 + Live Labeling UI
python deploy/infer_daksha.py robot --real --minutes 60 \
  --rlt rlt/rlt_v2_real.pt --rl rl/M_sim_v2_rho20_last.pt --rho-max 2.0 \
  --record-ui --out logs/run_rlt_v2
```

### Training Commands (Server)
```bash
# 1. Train Real-Matched Speed+Residual PPO (M_sim_v2_rho20)
python training/ppo/train_rl.py --world sim --name M_sim_v2_rho20 \
  --plans runs/plans_merged --sysid configs/sysid_real_v3.json \
  --steps 20e6 --sim-workers 48 --jerk-target 1.8 \
  --set w_speed=0.18 rho_max=2.0 speed_range=0.85,2.0 \
        grasp_guard=true event_rho=1.0 confirm_rho=0.60 carry_rho=1.45

# 2. Train 4-Stage Vision-Conditioned RLT (TD3+BC on Real Labeled Rollouts)
python training/vision_rlt/train_rlt_daksha.py \
  --model models/daksha_merged_ft/final \
  --data data/daksha_dataset_merged \
  --real-rlt-dir data/run12_rlt/rlt_episodes data/run14_rlt/rlt_episodes \
  --out runs/rl/RLT_v2_real --bc-lambda 25.0 --jerk-weight 1.0 --max-res 0.25
```
