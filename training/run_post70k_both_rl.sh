#!/usr/bin/env bash
# Follow-on post-70k RL queue: runs BOTH Method A (real-matched PPO Residual+Speed RL)
# AND Method B (ROBOTIS-style RL Token + 4-Stage TD3+BC) automatically once
# daksha-finetune-merged.service finishes.
# Target completion: ~12:30-1:00 PM IST (well before 3:00 PM evaluation).
# Systemd unit: daksha-post70k-both-rl.service  |  Log: daksha/runs/post70k_both_rl.log
set -u
cd /home/deeptech/Desktop/R/Viveka/RL-VLA
unset LD_LIBRARY_PATH
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
PY=/home/deeptech/Desktop/R/miniconda3/envs/vla_rl/bin/python
R=daksha/runs
LOG=$R/post70k_both_rl.log
SY=$R/sysid_real_v2.json

log() { echo "[$(date '+%F %I:%M:%S %p')] $*" >> "$LOG"; }

log "watcher started: waiting for daksha-finetune-merged.service to finish..."
while systemctl --user is-active --quiet daksha-finetune-merged.service; do
  sleep 60
done
log "daksha-finetune-merged.service finished!"

BEST_CKPT="daksha/models/daksha_merged_ft/final"
if [ -f "$R/best_merged_ft_ckpt.txt" ]; then
  BEST_CKPT="$(cat "$R/best_merged_ft_ckpt.txt")"
fi
if [ ! -f "$BEST_CKPT/model.safetensors" ]; then
  log "ERROR: BEST_CKPT=$BEST_CKPT missing model.safetensors; aborting."
  exit 1
fi
log "Using BEST_CKPT=$BEST_CKPT"

# ════════════════════ METHOD A: Upgraded Real-Matched Residual+Speed RL (PPO) ════════════════════
if [ "$(ls $R/plans_merged/ep*.npz 2>/dev/null | wc -l)" -lt 268 ]; then
  log "[Method A] Precomputing plans_merged..."
  $PY -u daksha/scripts/precompute_plans.py --model "$BEST_CKPT" --out "$R/plans_merged" --batch 32 > "$R/plans_merged_v2.log" 2>&1
  log "[Method A] plans_merged exit $?, $(ls $R/plans_merged/ep*.npz 2>/dev/null | wc -l) eps"
fi

log "[Method A1] Starting real-matched SimWorld RL (M_sim_j15 & M_sim_j20 with sysid_real_v2 + rho_max=1.60)..."
for jt in 15 20; do
  $PY daksha/scripts/train_rl.py --world sim --name M_sim_j$jt --plans "$R/plans_merged" \
    --sysid "$SY" --steps 15e6 --sim-workers 32 --jerk-target ${jt:0:1}.${jt:1} \
    --set w_speed=0.08 rho_max=1.6 speed_range=0.85,1.6 latency_ticks=2.5,5.5 \
          residual_grip=0.0025 action_filter_beta=0.20 grasp_guard=true \
          event_rho=0.85 confirm_rho=0.60 carry_rho=1.45 \
    --seed $jt > "$R/rl_M_sim_j$jt.log" 2>&1 &
done
wait
log "[Method A1] SimWorld RL done: $(ls $R/rl/M_sim_j*/best.pt 2>/dev/null | tr '\n' ' ')"

log "[Method A2] Starting real-matched Closed-Loop MuJoCo RL (CL_merged_v2, 2M steps, 96 envs / 32 workers)..."
$PY -u daksha/scripts/train_closed_loop_rl.py \
  --name CL_merged_v2 \
  --model "$BEST_CKPT" \
  --sysid "$SY" \
  --envs 96 --workers 32 --rollout 256 --steps 2000000 \
  --lr 2e-4 --gamma 0.995 --eval-every 20 --eval-workers 16 \
  --eligible-jerk 1.80 \
  --set w_speed=0.015 w_time=0.003 rho_max=1.6 speed_range=0.85,1.6 \
        latency_ticks=2.5,5.5 residual_grip=0.0025 action_filter_beta=0.20 \
        grasp_guard=true event_rho=0.85 confirm_rho=0.60 carry_rho=1.45 \
  > "$R/rl_CL_merged_v2.log" 2>&1
log "[Method A2] CL_merged_v2 exit $?"

for ck in "$R/rl/M_sim_j15/best.pt" "$R/rl/M_sim_j20/best.pt" "$R/rl/CL_merged_v2/best.pt" "$R/rl/CL_merged_v2/last.pt"; do
  if [ -f "$ck" ]; then
    $PY daksha/tests/test_rl_parity.py --ckpt "$ck" 2>&1 | tail -1 | sed "s|^|PARITY $ck: |" >> "$LOG"
  fi
done

# ════════════════════ METHOD B: ROBOTIS-style RL Token + 4-Stage TD3+BC ════════════════════
log "[Method B] Starting ROBOTIS RL Token + 4-Stage TD3+BC (RLT_merged)..."
$PY -u daksha/scripts/train_rlt_daksha.py \
  --model "$BEST_CKPT" \
  --data daksha/data/daksha_dataset_merged \
  --out "$R/rl/RLT_merged" \
  --cache "$R/rlt_vlm_cache.pt" \
  --chunk-steps 16 --stride 16 --k-tokens 64 --d-tok 256 \
  --stage1-steps 2500 --stage2-steps 3000 --stage3-steps 2500 --stage4-steps 3000 \
  --bc-lambda 4.0 --vla-drop 0.15 --seed 0 \
  > "$R/rl_RLT_merged.log" 2>&1
log "[Method B] RLT_merged exit $?"
# Free temporary feature cache to keep disk headroom healthy
rm -f "$R/rlt_vlm_cache.pt"

# ════════════════════ FINAL SIDE-BY-SIDE SUMMARY ════════════════════
$PY - <<'PYSUM' >> "$LOG" 2>&1
import json
from pathlib import Path
R = Path("daksha/runs")
out = {"best_vla_ckpt": (R / "best_merged_ft_ckpt.txt").read_text().strip() if (R / "best_merged_ft_ckpt.txt").exists() else None}
for name, p in [
    ("vla_new_heldout", R / "offline_merged_ft_new_heldout.json"),
    ("method_b_rlt", R / "rl/RLT_merged/eval.json"),
]:
    if p.exists():
        out[name] = json.loads(p.read_text())
import torch
out["method_a_ppo"] = {}
for k, p in [
    ("M_sim_j15", R / "rl/M_sim_j15/best.pt"),
    ("M_sim_j20", R / "rl/M_sim_j20/best.pt"),
    ("CL_merged_v2_best", R / "rl/CL_merged_v2/best.pt"),
    ("CL_merged_v2_last", R / "rl/CL_merged_v2/last.pt"),
]:
    if p.exists():
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        out["method_a_ppo"][k] = {"iter": ck.get("iter"), "eval": ck.get("eval")}
(R / "compare_both_rl_methods.json").write_text(json.dumps(out, indent=2) + "\n")
print("WROTE compare_both_rl_methods.json", flush=True)
PYSUM
log "ALL DONE (Method A + Method B ready for 3 PM evaluation)"
