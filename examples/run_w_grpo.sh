#!/usr/bin/env bash

set -e

project_name=nsr_psr
exp_name=grpo_psr_w_0_1
adv_estimator=grpo_nsr_psr

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
DATA_PATH="${DATA_PATH:-/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data}"
TRAIN_FILE="${DATA_PATH}/math/train.parquet"
VAL_FILE_MATH="${DATA_PATH}/math/test.parquet"
VAL_FILE_AMC23="${DATA_PATH}/amc23/test.parquet"
VAL_FILE_AIME25="${DATA_PATH}/aime2025/test.parquet"

if [ ! -f "$TRAIN_FILE" ]; then
  echo "Error: train file not found: $TRAIN_FILE"
  echo "Set DATA_PATH to a directory containing train.parquet (and val.parquet or test.parquet)"
  exit 1
fi

train_files="['$TRAIN_FILE']"
val_files="['$VAL_FILE_MATH', '$VAL_FILE_AMC23', '$VAL_FILE_AIME25']"

# -----------------------------------------------------------------------------
# Data / sequence lengths
# -----------------------------------------------------------------------------
train_batch_size=1024
max_prompt_length=1024
max_response_length=3072
return_raw_chat=True
filter_overlong_prompts=True
truncation=error

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
model_path=/inspire/hdd/project/exploration-topic/public/yliu/models/Qwen2.5-Math-7B
use_remove_padding=True
enable_gradient_checkpointing=True

# -----------------------------------------------------------------------------
# Actor: optimizer & PPO
# -----------------------------------------------------------------------------
actor_lr=1e-6
ppo_mini_batch_size=256

# -----------------------------------------------------------------------------
# Actor: KL & entropy
# -----------------------------------------------------------------------------
kl_loss_coef=0.001
entropy_coeff=0

# -----------------------------------------------------------------------------
# Actor: FSDP
# -----------------------------------------------------------------------------
actor_param_offload=False
actor_optimizer_offload=False

# -----------------------------------------------------------------------------
# Rollout (vLLM) & REINFORCE
# -----------------------------------------------------------------------------
rollout_name=vllm
rollout_tensor_model_parallel_size=2
rollout_gpu_memory_utilization=0.7
rollout_n=8

# -----------------------------------------------------------------------------
# Ref policy
# -----------------------------------------------------------------------------
ref_param_offload=True

# -----------------------------------------------------------------------------
# Algorithm
# -----------------------------------------------------------------------------
use_kl_in_reward=False
kl_coef=0.0
adv_mode=w_reinforce
psr_weight=0.1

# -----------------------------------------------------------------------------
# Checkpoint & Log dir
# -----------------------------------------------------------------------------
CKPT_DIR="/inspire/qb-ilm/project/exploration-topic/public/yfgao/${project_name}/${exp_name}"
LOG_DIR="${CKPT_DIR}/ray_logs"
mkdir -p "$LOG_DIR"

# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------
critic_warmup=0
logger='["console","wandb"]'
n_gpus_per_node=8
nnodes=1
save_freq=40
test_freq=10
total_epochs=25
rollout_data_dir="${CKPT_DIR}/rollout_logs"
validation_data_dir="${CKPT_DIR}/val_logs"


# ---
# Ray
# ---
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
NNODES=${NNODES:-1}



# Wandb 配置：根据 exp_name 动态设置，每个实验独立目录
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_NAME="${exp_name}_${TIMESTAMP}"
RUNTIME_ENV_FILE="/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/runtime_env/${RUN_NAME}.yaml"
WANDB_BASE_DIR=${WANDB_BASE_DIR:-"/inspire/qb-ilm/project/exploration-topic/public/yfgao/wandb"}
WANDB_DIR=${WANDB_DIR:-"${WANDB_BASE_DIR}/${project_name}/${exp_name}"}

cat > "${RUNTIME_ENV_FILE}" <<EOF
working_dir: ./
excludes:
  - "/.git/"
env_vars:
  TORCH_NCCL_AVOID_RECORD_STREAMS: "1"
  CUDA_DEVICE_MAX_CONNECTIONS: "1"
  WANDB_MODE: "offline"
  WANDB_DIR: "${WANDB_DIR}"
EOF

# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
ray job submit --no-wait --runtime-env="${RUNTIME_ENV_FILE}" \
  --working-dir "${WORKING_DIR}" \
  -- python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator="$adv_estimator" \
  +algorithm.adv_mode="$adv_mode" \
  +algorithm.psr_weight="$psr_weight" \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.return_raw_chat=$return_raw_chat \
  data.train_batch_size=$train_batch_size \
  data.max_prompt_length=$max_prompt_length \
  data.max_response_length=$max_response_length \
  data.filter_overlong_prompts=$filter_overlong_prompts \
  data.truncation=$truncation \
  actor_rollout_ref.model.path=$model_path \
  actor_rollout_ref.model.use_remove_padding=$use_remove_padding \
  actor_rollout_ref.model.enable_gradient_checkpointing=$enable_gradient_checkpointing \
  actor_rollout_ref.actor.optim.lr=$actor_lr \
  actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
  actor_rollout_ref.actor.entropy_coeff=$entropy_coeff \
  actor_rollout_ref.actor.fsdp_config.param_offload=$actor_param_offload \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$actor_optimizer_offload \
  actor_rollout_ref.rollout.name=$rollout_name \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$rollout_tensor_model_parallel_size \
  actor_rollout_ref.rollout.gpu_memory_utilization=$rollout_gpu_memory_utilization \
  actor_rollout_ref.rollout.n=$rollout_n \
  actor_rollout_ref.ref.fsdp_config.param_offload=$ref_param_offload \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=48000 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=64000 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=64000 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  algorithm.use_kl_in_reward=$use_kl_in_reward \
  algorithm.kl_ctrl.kl_coef=$kl_coef \
  trainer.critic_warmup=$critic_warmup \
  trainer.logger="$logger" \
  trainer.project_name=$project_name \
  trainer.n_gpus_per_node=$n_gpus_per_node \
  trainer.nnodes=$nnodes \
  trainer.save_freq=$save_freq \
  trainer.test_freq=$test_freq \
  trainer.experiment_name=$exp_name \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.val_before_train=True \
  trainer.rollout_data_dir=$rollout_data_dir \
  trainer.validation_data_dir=$validation_data_dir \
  trainer.total_epochs=$total_epochs "$@"
