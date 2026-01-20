#!/usr/bin/env python3
"""
Verifier V6 训练脚本 (交互式)

特点：
- 50 个特殊 token (1 main + 49 auxiliary)
- 单文件训练 (train.jsonl 内部已包含三阶段渐进式数据)
- 内化 tokens + XML COT 输出
- 更快的阶段转换: 25%/50%/25%
- 模拟 epochs 效果已在数据集中实现

与 V5 的区别:
- 使用 50 个特殊 token (vs V5 的 17 个)
- 更多语义容量用于内化 system prompt

使用方法:
    python -m src.swift_lab.train_v6
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# ============================================================================
# 配置文件路径
# ============================================================================
CONFIG_FILE = Path.home() / ".cache" / "last_train_v6.json"


# ============================================================================
# 预设配置
# ============================================================================

MODELS = {
    "1": ("Qwen/Qwen3-VL-2B-Instruct", "2B", {"batch": 4, "rank": 8, "lr": "1e-4"}),
    "2": ("Qwen/Qwen3-VL-4B-Instruct", "4B", {"batch": 2, "rank": 16, "lr": "1e-4"}),
    "3": ("Qwen/Qwen3-VL-8B-Instruct", "8B", {"batch": 1, "rank": 32, "lr": "5e-5"}),
}

TRAIN_TYPES = {
    "1": "lora",
    "2": "qlora",
    "3": "full",
}

DEEPSPEED_OPTIONS = {
    "1": ("关闭", None),
    "2": ("ZeRO-2", "zero2"),
    "3": ("ZeRO-3", "zero3"),
}

TRUNCATION_STRATEGIES = {
    "1": ("delete", "删除超长样本"),
    "2": ("left", "左侧裁剪 (多模态可能OOM)"),
    "3": ("right", "右侧裁剪 (多模态可能OOM)"),
}

IMAGE_MAX_TOKEN_OPTIONS = {
    "1": ("512", "低分辨率 (节省显存)"),
    "2": ("768", "中等分辨率"),
    "3": ("1024", "高分辨率 (默认)"),
}

# V6 默认数据集和 tokens
DEFAULT_TRAIN_DATASET = "dataset/NAIVE/v6_train.jsonl"
DEFAULT_SPECIAL_TOKENS = "src/common/v6_special_tokens.txt"

# V6 冻结策略 (与 V4/V5 一致)
DEFAULT_FREEZE_CONFIG = {
    "freeze_vit": "true",
    "freeze_llm": "false",
    "freeze_aligner": "false",
}


def get_checkpoint_path(model_name: str) -> str:
    """获取 checkpoint 路径"""
    return f"checkpoints/verifier_v6_{model_name.lower()}"


def load_last_config() -> dict:
    """加载上次的配置"""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_config(config: dict) -> None:
    """保存配置"""
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def get_gpu_count() -> int:
    """获取 GPU 数量"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            return len(result.stdout.strip().split('\n'))
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass

    return 1


def get_cpu_count() -> int:
    """获取 CPU 核心数"""
    try:
        return os.cpu_count() or 4
    except Exception:
        return 4


def count_jsonl_samples(filepath: str) -> int:
    """统计 JSONL 文件的样本数"""
    try:
        with open(filepath, 'r') as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def ask(prompt: str, default: str = "") -> str:
    """交互式询问"""
    if default:
        result = input(f"{prompt} [{default}]: ").strip()
        return result if result else default
    return input(f"{prompt}: ").strip()


def ask_choice(prompt: str, choices: dict, default: str = "1") -> str:
    """选择题"""
    print(f"\n{prompt}")
    for key, value in choices.items():
        if isinstance(value, tuple):
            marker = " *" if key == default else ""
            print(f"  {key}) {value[1]} ({value[0]}){marker}")
        else:
            marker = " *" if key == default else ""
            print(f"  {key}) {value}{marker}")
    return ask("选择", default)


def main():
    print("=" * 60)
    print("🚀 Verifier V6 训练配置 (50 tokens + XML COT)")
    print("=" * 60)
    print("📝 V6 使用 50 个特殊 token (vs V5 的 17 个)")
    print("📝 阶段分布: 25% / 50% / 25% (更快转换)")
    print()

    # 加载上次配置
    last = load_last_config()
    if last:
        print("📝 已加载上次配置 (显示为默认值)")

    # 1. 选择模型
    default_model = last.get("model_choice", "2")
    model_choice = ask_choice("选择基座模型:", MODELS, default_model)
    model_id, model_name, defaults = MODELS.get(model_choice, MODELS["2"])

    output_dir = get_checkpoint_path(model_name)
    print(f"\n  → 输出目录: {output_dir}")

    # 2. 训练类型
    default_train_type = last.get("train_type_choice", "1")
    train_type_choice = ask_choice("选择训练类型:", TRAIN_TYPES, default_train_type)
    train_type_selection = TRAIN_TYPES.get(train_type_choice, "lora")
    use_qlora = (train_type_selection == "qlora")
    train_type = "lora" if use_qlora else train_type_selection

    # 3. 数据集路径
    print("\n📂 数据集配置:")
    default_train_dataset = last.get("train_dataset", DEFAULT_TRAIN_DATASET)
    train_dataset = ask("  训练集路径", default_train_dataset)

    # 4. Special tokens 路径
    print("\n🔤 Special Tokens 配置 (V6: 50 tokens):")
    default_special_tokens = last.get("special_tokens_path", DEFAULT_SPECIAL_TOKENS)
    special_tokens_path = ask("  special_tokens 路径 (留空跳过)", default_special_tokens)

    # 5. LoRA 参数 (仅 lora/qlora)
    if train_type == "lora" or use_qlora:
        print("\n📐 LoRA 参数:")
        default_rank = last.get("lora_rank", str(defaults["rank"]))
        lora_rank = ask("  LoRA Rank", default_rank)
        default_alpha = last.get("lora_alpha", str(int(lora_rank) * 2))
        lora_alpha = ask("  LoRA Alpha", default_alpha)
    else:
        lora_rank, lora_alpha = "0", "0"

    # 6. 训练参数
    print("\n⚙️  训练参数:")
    default_batch = last.get("per_device_batch", str(defaults["batch"]))
    per_device_batch = ask("  Per-device batch size", default_batch)
    default_lr = last.get("learning_rate", defaults["lr"])
    learning_rate = ask("  Learning rate", default_lr)
    # V6 数据集已包含 epoch 模拟，固定训练 1 epoch
    num_epochs = "1"
    default_max_len = last.get("max_length", "4096")
    max_length = ask("  Max length", default_max_len)

    # 7. GPU 配置
    gpu_count = get_gpu_count()
    print(f"\n🖥️  检测到 {gpu_count} 个 GPU")
    default_gpus = last.get("use_gpus", str(gpu_count))
    use_gpus = ask("  使用 GPU 数量", default_gpus)

    # 8. Gradient checkpointing 和 accumulation
    print("\n🔧 优化选项:")
    default_gc = last.get("gradient_checkpointing", "false")
    gradient_checkpointing = ask("  Gradient checkpointing (true/false)", default_gc)

    if gradient_checkpointing.lower() == "true":
        default_effective = last.get("effective_batch", "64")
        effective_batch = int(ask("  目标 effective batch size", default_effective))
        effective_per_step = int(use_gpus) * int(per_device_batch)
        grad_accum = max(1, effective_batch // effective_per_step)
        actual_effective = effective_per_step * grad_accum
        print(f"  → Gradient accumulation: {grad_accum} (实际 effective batch: {actual_effective})")
        grad_accum = str(grad_accum)
    else:
        grad_accum = "1"
        effective_batch = int(use_gpus) * int(per_device_batch)
        actual_effective = effective_batch
        print(f"  → 不使用 gradient accumulation (effective batch: {actual_effective})")

    # 计算动态 eval_steps (总步数 / 5)
    num_samples = count_jsonl_samples(train_dataset)
    if num_samples > 0:
        total_steps = num_samples // actual_effective
        eval_steps = max(1, total_steps // 5)
        print(f"  → 样本数: {num_samples}, 总步数: ~{total_steps}, eval_steps: {eval_steps}")
    else:
        eval_steps = 500  # 回退默认值
        print(f"  → 无法读取样本数，使用默认 eval_steps: {eval_steps}")

    # Flash attention
    default_flash = last.get("use_flash_attn", "true")
    use_flash_attn = ask("  Flash Attention (true/false)", default_flash)

    # 高效 GPU 利用
    default_efficient_gpu = last.get("efficient_gpu", "true")
    efficient_gpu = ask("  高效 GPU 利用 (padding_free + packing) (true/false)", default_efficient_gpu)

    # DeepSpeed 配置
    default_deepspeed = last.get("deepspeed_choice", "1" if int(use_gpus) == 1 else "2")
    deepspeed_choice = ask_choice("选择 DeepSpeed 配置:", DEEPSPEED_OPTIONS, default_deepspeed)
    deepspeed_name, deepspeed_value = DEEPSPEED_OPTIONS.get(deepspeed_choice, DEEPSPEED_OPTIONS["1"])

    # Truncation strategy
    default_truncation = last.get("truncation_strategy_choice", "1")
    truncation_choice = ask_choice("选择超长样本处理策略:", TRUNCATION_STRATEGIES, default_truncation)
    truncation_value, truncation_desc = TRUNCATION_STRATEGIES.get(truncation_choice, TRUNCATION_STRATEGIES["1"])

    # IMAGE_MAX_TOKEN_NUM 配置
    default_image_max_token = last.get("image_max_token_choice", "3")
    image_max_token_choice = ask_choice("选择图像最大 Token 数:", IMAGE_MAX_TOKEN_OPTIONS, default_image_max_token)
    image_max_token_value, image_max_token_desc = IMAGE_MAX_TOKEN_OPTIONS.get(image_max_token_choice, IMAGE_MAX_TOKEN_OPTIONS["3"])

    # 9. 数据加载配置
    cpu_count = get_cpu_count()
    print(f"\n📊 数据加载 (检测到 {cpu_count} 个 CPU 核心):")
    default_workers = last.get("dataloader_num_workers", str(max(1, cpu_count // 2)))
    dataloader_num_workers = ask("  Dataloader workers", default_workers)
    default_num_proc = last.get("dataset_num_proc", str(cpu_count))
    dataset_num_proc = ask("  Dataset num_proc", default_num_proc)

    # 10. Freeze 配置
    print("\n🧊 冻结配置 (V6 默认值):")
    default_freeze_vit = last.get("freeze_vit", DEFAULT_FREEZE_CONFIG["freeze_vit"])
    freeze_vit = ask("  Freeze ViT (true/false)", default_freeze_vit)
    default_freeze_llm = last.get("freeze_llm", DEFAULT_FREEZE_CONFIG["freeze_llm"])
    freeze_llm = ask("  Freeze LLM (true/false)", default_freeze_llm)
    default_freeze_aligner = last.get("freeze_aligner", DEFAULT_FREEZE_CONFIG["freeze_aligner"])
    freeze_aligner = ask("  Freeze Aligner (true/false)", default_freeze_aligner)

    # 保存本次配置
    current_config = {
        "model_choice": model_choice,
        "train_type_choice": train_type_choice,
        "train_dataset": train_dataset,
        "special_tokens_path": special_tokens_path,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "per_device_batch": per_device_batch,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "use_gpus": use_gpus,
        "gradient_checkpointing": gradient_checkpointing,
        "effective_batch": str(effective_batch) if gradient_checkpointing.lower() == "true" else "64",
        "use_flash_attn": use_flash_attn,
        "efficient_gpu": efficient_gpu,
        "deepspeed_choice": deepspeed_choice,
        "truncation_strategy_choice": truncation_choice,
        "image_max_token_choice": image_max_token_choice,
        "dataloader_num_workers": dataloader_num_workers,
        "dataset_num_proc": dataset_num_proc,
        "freeze_vit": freeze_vit,
        "freeze_llm": freeze_llm,
        "freeze_aligner": freeze_aligner,
    }
    save_config(current_config)

    # 11. 构建命令
    cmd = ["swift", "sft"]
    cmd.extend(["--model", model_id])
    cmd.extend(["--dataset", train_dataset])
    cmd.extend(["--train_type", train_type])
    cmd.extend(["--torch_dtype", "bfloat16"])
    cmd.extend(["--num_train_epochs", num_epochs])
    cmd.extend(["--per_device_train_batch_size", per_device_batch])
    cmd.extend(["--learning_rate", learning_rate])

    if train_type == "lora" or use_qlora:
        cmd.extend(["--lora_rank", lora_rank])
        cmd.extend(["--lora_alpha", lora_alpha])
        cmd.extend(["--target_modules", "all-linear"])
        cmd.extend(["--modules_to_save", "model.language_model.embed_tokens", "lm_head"])

    if use_qlora:
        cmd.extend(["--quant_bits", "4"])
        cmd.extend(["--bnb_4bit_compute_dtype", "bfloat16"])
        cmd.extend(["--bnb_4bit_quant_type", "nf4"])
        cmd.extend(["--bnb_4bit_use_double_quant", "true"])

    cmd.extend(["--freeze_vit", freeze_vit.lower()])
    cmd.extend(["--freeze_llm", freeze_llm.lower()])
    cmd.extend(["--freeze_aligner", freeze_aligner.lower()])

    if gradient_checkpointing.lower() == "true":
        cmd.extend(["--gradient_checkpointing", "true"])
        cmd.extend(["--vit_gradient_checkpointing", "false"])
    if use_flash_attn.lower() == "true":
        cmd.extend(["--attn_impl", "flash_attn"])
    cmd.extend(["--gradient_accumulation_steps", grad_accum])
    cmd.extend(["--eval_steps", str(eval_steps)])
    cmd.extend(["--save_steps", "100"])
    cmd.extend(["--save_total_limit", "3"])
    cmd.extend(["--logging_steps", "10"])
    cmd.extend(["--max_length", max_length])
    cmd.extend(["--output_dir", output_dir])
    cmd.extend(["--warmup_ratio", "0.05"])
    if efficient_gpu.lower() == "true":
        cmd.extend(["--padding_free", "true"])
        cmd.extend(["--packing", "true"])
    cmd.extend(["--dataloader_num_workers", dataloader_num_workers])
    cmd.extend(["--dataset_num_proc", dataset_num_proc])
    cmd.extend(["--dataloader_pin_memory", "false"])
    cmd.extend(["--dataloader_prefetch_factor", "1"])
    cmd.extend(["--dataset_shuffle", "false"])  # V6 数据集已模拟三阶段渐进，保持顺序
    cmd.extend(["--train_dataloader_shuffle", "false"])

    if special_tokens_path and special_tokens_path.strip():
        cmd.extend(["--new_special_tokens", special_tokens_path])

    if deepspeed_value:
        cmd.extend(["--deepspeed", deepspeed_value])
        cmd.extend(["--ddp_find_unused_parameters", "false"])

    cmd.extend(["--truncation_strategy", truncation_value])

    # 12. 展示完整参数
    print("\n" + "=" * 70)
    print("📋 完整训练参数 (V6: 50 tokens)")
    print("=" * 70)

    print("\n🤖 模型配置:")
    print(f"  --model                      {model_id}")
    print(f"  --train_type                 {train_type}")

    if train_type == "lora" or use_qlora:
        print(f"\n📐 LoRA 配置:")
        print(f"  --lora_rank                  {lora_rank}")
        print(f"  --lora_alpha                 {lora_alpha}")

    if special_tokens_path:
        print(f"\n🔤 Special Tokens (50 tokens):")
        print(f"  --new_special_tokens         {special_tokens_path}")

    print(f"\n📂 数据集:")
    print(f"  --dataset                    {train_dataset}")

    print(f"\n⚙️  训练参数:")
    print(f"  --num_train_epochs           {num_epochs} (数据集已模拟多epochs)")
    print(f"  --per_device_train_batch_size {per_device_batch}")
    print(f"  --learning_rate              {learning_rate}")
    effective = int(per_device_batch) * int(use_gpus) * int(grad_accum)
    print(f"  (effective batch size)       {effective}")

    print(f"\n🔧 冻结配置:")
    print(f"  --freeze_vit                 {freeze_vit}")
    print(f"  --freeze_llm                 {freeze_llm}")
    print(f"  --freeze_aligner             {freeze_aligner}")

    print(f"\n💾 输出:")
    print(f"  --output_dir                 {output_dir}")

    # 展示完整命令
    print("\n" + "=" * 70)
    print("📜 完整执行命令:")
    print("=" * 70)
    if int(use_gpus) > 1:
        full_cmd = f"PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' NPROC_PER_NODE={use_gpus} IMAGE_MAX_TOKEN_NUM={image_max_token_value} ROOT_IMAGE_DIR=dataset/NAIVE/media " + " ".join(cmd)
    else:
        full_cmd = f"PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' IMAGE_MAX_TOKEN_NUM={image_max_token_value} ROOT_IMAGE_DIR=dataset/NAIVE/media " + " ".join(cmd)
    print(full_cmd)
    print("=" * 70)

    confirm = ask("\n确认开始训练? (y/n)", "y")
    if confirm.lower() != "y":
        print("❌ 已取消")
        return

    # 13. 执行
    print("\n🚀 开始训练...\n")

    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["IMAGE_MAX_TOKEN_NUM"] = image_max_token_value
    env["ROOT_IMAGE_DIR"] = "dataset/NAIVE/media"
    if int(use_gpus) > 1:
        env["NPROC_PER_NODE"] = use_gpus

    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y-%m-%d %H:%M:%S")

    try:
        subprocess.run(cmd, env=env, check=True)
        end_time = datetime.now()
        end_time_str = end_time.strftime("%Y-%m-%d %H:%M:%S")
        duration = end_time - start_time
        hours, remainder = divmod(int(duration.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        duration_str = f"{hours}h {minutes}m {seconds}s"

        print("\n" + "=" * 70)
        print("✅ 训练完成!")
        print("=" * 70)
        print(f"模型保存到: {output_dir}")
        print(f"开始时间:   {start_time_str}")
        print(f"结束时间:   {end_time_str}")
        print(f"训练耗时:   {duration_str}")
        print("-" * 70)
        print("评估命令:")
        print(f"python -m src.swift_lab.benchmark4xmlcot.main --model {model_id} --ckpt {output_dir}/vX-XXXXXXXX-XXXXXX/checkpoint-XXX --test-set dataset/NAIVE/v6_test.jsonl")
        print("=" * 70)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 训练失败: {e}")
        print("-" * 70)
        print("可复制的完整命令:")
        print(full_cmd)
        print("=" * 70)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  训练被中断")
        print("-" * 70)
        print("可复制的完整命令:")
        print(full_cmd)
        print("=" * 70)
        sys.exit(0)


if __name__ == "__main__":
    main()
