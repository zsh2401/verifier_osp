#!/bin/bash
set -e


swift sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset dataset/NAIVE/v2_train.jsonl \
    --val_dataset dataset/NAIVE/v2_val.jsonl \
    --train_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 2e-4 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --attn_impl flash_attn \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner false \
    --gradient_checkpointing false \
    --gradient_accumulation_steps 16 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 2 \
    --logging_steps 10 \
    --max_length 6144 \
    --output_dir checkpoints/qwen3_vl_8b_instruct_verifier_lora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 16 \
    --dataset_num_proc 64 \
    --load_from_cache_file true

echo "✅ Done: checkpoints/qwen3_vl_8b_instruct_verifier_lora"
