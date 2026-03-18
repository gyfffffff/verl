#!/bin/bash

MODEL_PATH=/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/yfgao_shared/nsr_psr/ckpts/MATH-Qwen2.5-Math-7B-GRPO
OUTPUT_DIR=/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/eval/output/MATH-Qwen2.5-Math-7B-GRPO
mkdir -p "$OUTPUT_DIR"
echo "Evaluating $MODEL_PATH"

  # --datasets="/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data/amc23/,/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data/math" \

python eval.py \
  --model_name="$MODEL_PATH" \
  --datasets="/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data/aime2025,/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data/amc23,/inspire/qb-ilm/project/exploration-topic/public/yliu/yfgao/verl/data/math" \
  --split="test" \
  --output_dir="$OUTPUT_DIR" \
  --batch_size=1000 \
  --max_tokens=4096 \
  --num_gpus=2 \
  --temperature=0.6 \
  --top_p=0.95 \
  --num_generation=256