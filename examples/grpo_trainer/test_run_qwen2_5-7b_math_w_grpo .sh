set -x

adv_mode=w_reinforce
psr_weight=0.1
kl_coef=0.0


project_name=nsr_psr
exp_name=w_grpo_based_on_grpo_trainer
CKPTS_DIR=${CKPTS_DIR:-"/inspire/qb-ilm/project/exploration-topic/public/yfgao/ckpts/${project_name}/${exp_name}"}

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
test_files="['$VAL_FILE_MATH', '$VAL_FILE_AMC23', '$VAL_FILE_AIME25']"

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
# ---
# Ray
# ---
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
NNODES=${NNODES:-1}

ray job submit --no-wait --runtime-env="${RUNTIME_ENV_FILE}" \
  --working-dir "${WORKING_DIR}" \
  -- python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=reinforce_nsr_psr \
    +algorithm.adv_mode="$adv_mode" \
    +algorithm.psr_weight="$psr_weight" \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=1024 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/inspire/hdd/project/exploration-topic/public/yliu/models/Qwen2.5-Math-7B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$project_name \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=25 $@
