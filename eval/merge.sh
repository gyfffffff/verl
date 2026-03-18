CKPT_PATH=/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/yfgao_shared/ckpts/nsr_psr/MATH-Qwen2.5-Math-7B-GRPO/global_step_119/actor
HF_PATH=/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/yfgao_shared/nsr_psr/ckpts/MATH-Qwen2.5-Math-7B-GRPO
cd /inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir ${CKPT_PATH} \
    --target_dir ${HF_PATH} \
    --private