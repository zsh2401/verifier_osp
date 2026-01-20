#!/usr/bin/env python3
"""
Verifier V1 训练脚本 (交互式)

使用方法:
    python -m src.swift_lab.train_v1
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
CONFIG_FILE = Path.home() / ".cache" / "last_train_v1.json"


# ============================================================================
# 预设配置
# ============================================================================

MODELS = {
    "1": ("Qwen/Qwen3-VL-2B-Instruct", "2B", {"batch": 4, "rank": 8, "lr": "1e-4"}),
    "2": ("Qwen/Qwen3-VL-4B-Instruct", "4B", {"batch": 2, "rank": 16, "lr": "1e-4"}),
    "3": ("Qwen/Qwen3-VL-8B-Instruct", "8B", {"batch": 1, "rank": 32, "lr": "5e-5"}),
    "4": ("llava-hf/llava-1.5-7b-hf", "LLaVA-7B", {"batch": 1, "rank": 16, "lr": "5e-5"}),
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
    "2": ("left", "左侧裁剪 (⚠️ 多模态可能OOM)"),
    "3": ("right", "右侧裁剪 (⚠️ 多模态可能OOM)"),
}


def count_jsonl_samples(filepath: str) -> int:
    """统计 JSONL 文件的样本数"""
    try:
        with open(filepath, 'r') as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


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

    # 备用方案：通过 torch 检测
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
    print("🚀 Verifier V1 训练配置 (XML 格式输出)")
    print("=" * 60)

    # 加载上次配置
    last = load_last_config()
    if last:
        print("📝 已加载上次配置 (显示为默认值)")

    # 1. 选择模型
    default_model = last.get("model_choice", "3")
    model_choice = ask_choice("选择基座模型:", MODELS, default_model)
    model_id, model_name, defaults = MODELS.get(model_choice, MODELS["3"])

    # 2. 训练类型
    default_train_type = last.get("train_type_choice", "1")
    train_type_choice = ask_choice("选择训练类型:", TRAIN_TYPES, default_train_type)
    train_type_selection = TRAIN_TYPES.get(train_type_choice, "lora")
    # QLoRA 实际上是 LoRA + 量化，train_type 仍然是 lora
    use_qlora = (train_type_selection == "qlora")
    train_type = "lora" if use_qlora else train_type_selection

    # 3. LoRA 参数 (仅 lora/qlora)
    if train_type == "lora" or use_qlora:
        print("\n📐 LoRA 参数:")
        default_rank = last.get("lora_rank", str(defaults["rank"]))
        lora_rank = ask("  LoRA Rank", default_rank)
        default_alpha = last.get("lora_alpha", str(int(lora_rank) * 2))
        lora_alpha = ask("  LoRA Alpha", default_alpha)
    else:
        lora_rank, lora_alpha = "0", "0"

    # 4. 训练参数
    print("\n⚙️  训练参数:")
    default_batch = last.get("per_device_batch", str(defaults["batch"]))
    per_device_batch = ask("  Per-device batch size", default_batch)
    default_lr = last.get("learning_rate", defaults["lr"])
    learning_rate = ask("  Learning rate", default_lr)
    default_epochs = last.get("num_epochs", "3")
    num_epochs = ask("  Epochs", default_epochs)
    default_max_len = last.get("max_length", "4096")
    max_length = ask("  Max length", default_max_len)

    # 5. GPU 配置
    gpu_count = get_gpu_count()
    print(f"\n🖥️  检测到 {gpu_count} 个 GPU")
    default_gpus = last.get("use_gpus", str(gpu_count))
    use_gpus = ask("  使用 GPU 数量", default_gpus)

    # 6. Gradient checkpointing 和 accumulation
    print("\n🔧 优化选项:")
    default_gc = last.get("gradient_checkpointing", "false")
    gradient_checkpointing = ask("  Gradient checkpointing (true/false)", default_gc)

    if gradient_checkpointing.lower() == "true":
        # 开启 checkpointing 时，询问目标 effective batch size
        default_effective = last.get("effective_batch", "64")
        effective_batch = int(ask("  目标 effective batch size", default_effective))
        effective_per_step = int(use_gpus) * int(per_device_batch)
        grad_accum = max(1, effective_batch // effective_per_step)
        actual_effective = effective_per_step * grad_accum
        print(f"  → Gradient accumulation: {grad_accum} (实际 effective batch: {actual_effective})")
        grad_accum = str(grad_accum)
    else:
        # 关闭 checkpointing，不使用 gradient accumulation
        grad_accum = "1"
        effective_batch = int(use_gpus) * int(per_device_batch)
        actual_effective = effective_batch
        print(f"  → 不使用 gradient accumulation (effective batch: {actual_effective})")

    # Flash attention
    default_flash = last.get("use_flash_attn", "true")
    use_flash_attn = ask("  ⚡ Flash Attention (true/false)", default_flash)

    # 高效 GPU 利用
    default_efficient_gpu = last.get("efficient_gpu", "true")
    efficient_gpu = ask("  🚀 高效 GPU 利用 (padding_free + packing) (true/false)", default_efficient_gpu)

    # DeepSpeed 配置
    default_deepspeed = last.get("deepspeed_choice", "1" if int(use_gpus) == 1 else "2")
    deepspeed_choice = ask_choice("选择 DeepSpeed 配置:", DEEPSPEED_OPTIONS, default_deepspeed)
    deepspeed_name, deepspeed_value = DEEPSPEED_OPTIONS.get(deepspeed_choice, DEEPSPEED_OPTIONS["1"])

    # Truncation strategy
    default_truncation = last.get("truncation_strategy_choice", "1")
    truncation_choice = ask_choice("选择超长样本处理策略:", TRUNCATION_STRATEGIES, default_truncation)
    truncation_value, truncation_desc = TRUNCATION_STRATEGIES.get(truncation_choice, TRUNCATION_STRATEGIES["1"])

    # Freeze 配置
    print("\n🧊 冻结配置:")
    default_freeze_vit = last.get("freeze_vit", "false")
    freeze_vit = ask("  🖼️  Freeze ViT (true/false)", default_freeze_vit)
    default_freeze_llm = last.get("freeze_llm", "false")
    freeze_llm = ask("  🧠 Freeze LLM (true/false)", default_freeze_llm)
    default_freeze_aligner = last.get("freeze_aligner", "false")
    freeze_aligner = ask("  🔗 Freeze Aligner (true/false)", default_freeze_aligner)

    # 7. 数据加载配置
    cpu_count = get_cpu_count()
    print(f"\n📊 数据加载 (检测到 {cpu_count} 个 CPU 核心):")
    default_workers = last.get("dataloader_num_workers", str(max(1, cpu_count // 2)))
    dataloader_num_workers = ask("  Dataloader workers (训练时数据加载并行数)", default_workers)
    default_num_proc = last.get("dataset_num_proc", str(cpu_count))
    dataset_num_proc = ask("  Dataset num_proc (数据集预处理并行数)", default_num_proc)

    # 8. 数据集
    print("\n📂 数据集:")
    default_train = last.get("train_dataset", "dataset/NAIVE/v1_train.jsonl")
    train_dataset = ask("  训练集", default_train)
    default_val = last.get("val_dataset", "dataset/NAIVE/v1_val.jsonl")
    val_dataset = ask("  验证集", default_val)

    # 计算动态 eval_steps (总步数 / 3)
    num_samples = count_jsonl_samples(train_dataset)
    if num_samples > 0:
        steps_per_epoch = num_samples // actual_effective
        total_steps = steps_per_epoch * int(num_epochs)
        eval_steps = max(1, total_steps // 3)
        print(f"  → 样本数: {num_samples}, 每epoch步数: {steps_per_epoch}, 总步数: ~{total_steps}, eval_steps: {eval_steps}")
    else:
        eval_steps = 500  # 回退默认值
        print(f"  → 无法读取样本数，使用默认 eval_steps: {eval_steps}")

    # 8. 输出目录 (不记忆，每次根据模型名生成默认值)
    print("\n💾 输出:")
    default_output = f"checkpoints/qwen3_vl_{model_name.lower()}_verifier_v1"
    output_dir = ask("  Checkpoint 目录", default_output)

    # 保存本次配置 (不保存 output_dir，每次都生成新的)
    current_config = {
        "model_choice": model_choice,
        "train_type_choice": train_type_choice,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "per_device_batch": per_device_batch,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "max_length": max_length,
        "use_gpus": use_gpus,
        "gradient_checkpointing": gradient_checkpointing,
        "effective_batch": str(effective_batch) if gradient_checkpointing.lower() == "true" else "64",
        "use_flash_attn": use_flash_attn,
        "efficient_gpu": efficient_gpu,
        "deepspeed_choice": deepspeed_choice,
        "truncation_strategy_choice": truncation_choice,
        "freeze_vit": freeze_vit,
        "freeze_llm": freeze_llm,
        "freeze_aligner": freeze_aligner,
        "dataloader_num_workers": dataloader_num_workers,
        "dataset_num_proc": dataset_num_proc,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
    }
    save_config(current_config)

    # 9. 构建命令
    cmd = ["swift", "sft"]
    cmd.extend(["--model", model_id])
    cmd.extend(["--dataset", train_dataset])
    cmd.extend(["--val_dataset", val_dataset])
    cmd.extend(["--train_type", train_type])
    cmd.extend(["--torch_dtype", "bfloat16"])
    cmd.extend(["--num_train_epochs", num_epochs])
    cmd.extend(["--per_device_train_batch_size", per_device_batch])
    cmd.extend(["--per_device_eval_batch_size", "1"])
    cmd.extend(["--learning_rate", learning_rate])

    if train_type == "lora" or use_qlora:
        cmd.extend(["--lora_rank", lora_rank])
        cmd.extend(["--lora_alpha", lora_alpha])
        cmd.extend(["--target_modules", "all-linear"])

    # QLoRA 特有参数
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

    # DeepSpeed 配置（用户选择）
    if deepspeed_value:
        cmd.extend(["--deepspeed", deepspeed_value])
        cmd.extend(["--ddp_find_unused_parameters", "false"])

    # Truncation strategy
    cmd.extend(["--truncation_strategy", truncation_value])

    # 10. 展示完整参数
    print("\n" + "=" * 70)
    print("📋 完整训练参数")
    print("=" * 70)

    # 格式化显示所有参数
    params = {}
    i = 1
    while i < len(cmd):
        if cmd[i].startswith("--"):
            key = cmd[i][2:]
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                params[key] = cmd[i + 1]
                i += 2
            else:
                params[key] = "true"
                i += 1
        else:
            i += 1

    # 分组显示
    print("\n🤖 模型配置:")
    print(f"  --model                      {params.get('model', '')}")
    print(f"  --train_type                 {params.get('train_type', '')}")
    print(f"  --torch_dtype                {params.get('torch_dtype', '')}")

    if train_type == "lora" or use_qlora:
        print(f"\n📐 LoRA 配置:")
        print(f"  --lora_rank                  {params.get('lora_rank', '')}")
        print(f"  --lora_alpha                 {params.get('lora_alpha', '')}")
        print(f"  --target_modules             {params.get('target_modules', '')}")

    if use_qlora:
        print(f"\n🔢 QLoRA 量化配置:")
        print(f"  --quant_bits                 {params.get('quant_bits', '')}")
        print(f"  --bnb_4bit_compute_dtype     {params.get('bnb_4bit_compute_dtype', '')}")
        print(f"  --bnb_4bit_quant_type        {params.get('bnb_4bit_quant_type', '')}")
        print(f"  --bnb_4bit_use_double_quant  {params.get('bnb_4bit_use_double_quant', '')}")

    print(f"\n📂 数据集:")
    print(f"  --dataset                    {params.get('dataset', '')}")
    print(f"  --val_dataset                {params.get('val_dataset', '')}")
    print(f"  --max_length                 {params.get('max_length', '')}")

    print(f"\n⚙️  训练参数:")
    print(f"  --num_train_epochs           {params.get('num_train_epochs', '')}")
    print(f"  --per_device_train_batch_size {params.get('per_device_train_batch_size', '')}")
    print(f"  --per_device_eval_batch_size {params.get('per_device_eval_batch_size', '')}")
    print(f"  --gradient_accumulation_steps {params.get('gradient_accumulation_steps', '')}")
    print(f"  --learning_rate              {params.get('learning_rate', '')}")
    print(f"  --warmup_ratio               {params.get('warmup_ratio', '')}")
    effective = int(per_device_batch) * int(use_gpus) * int(grad_accum)
    print(f"  (effective batch size)       {effective}")

    print(f"\n🔧 优化配置:")
    print(f"  --freeze_vit                 {params.get('freeze_vit', '')}")
    print(f"  --freeze_aligner             {params.get('freeze_aligner', '')}")
    if 'gradient_checkpointing' in params:
        print(f"  --gradient_checkpointing     {params.get('gradient_checkpointing', '')}")
        print(f"  --vit_gradient_checkpointing {params.get('vit_gradient_checkpointing', '')}")
    else:
        print(f"  --gradient_checkpointing     (disabled)")
    if 'attn_impl' in params:
        print(f"  --attn_impl                  {params.get('attn_impl', '')}")
    else:
        print(f"  --attn_impl                  (default)")
    if 'deepspeed' in params:
        print(f"  --deepspeed                  {params.get('deepspeed', '')}")
        print(f"  --ddp_find_unused_parameters {params.get('ddp_find_unused_parameters', '')}")
    else:
        print(f"  --deepspeed                  (disabled)")
    print(f"  --dataloader_num_workers     {params.get('dataloader_num_workers', '')}")
    print(f"  --dataset_num_proc           {params.get('dataset_num_proc', '')}")
    print(f"  --truncation_strategy        {params.get('truncation_strategy', '')} ({truncation_desc})")

    print(f"\n💾 保存配置:")
    print(f"  --output_dir                 {params.get('output_dir', '')}")
    print(f"  --save_steps                 {params.get('save_steps', '')}")
    print(f"  --save_total_limit           {params.get('save_total_limit', '')}")
    print(f"  --eval_steps                 {params.get('eval_steps', '')}")
    print(f"  --logging_steps              {params.get('logging_steps', '')}")

    print(f"\n🖥️  环境变量:")
    if int(use_gpus) > 1:
        print(f"  NPROC_PER_NODE               {use_gpus}")
    print(f"  IMAGE_MAX_TOKEN_NUM          1024")
    print(f"  ROOT_IMAGE_DIR               dataset/NAIVE/media")
    print(f"  PYTORCH_CUDA_ALLOC_CONF      expandable_segments:True")

    # 展示完整命令
    print("\n" + "=" * 70)
    print("📜 完整执行命令:")
    print("=" * 70)
    if int(use_gpus) > 1:
        full_cmd = f"PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' NPROC_PER_NODE={use_gpus} IMAGE_MAX_TOKEN_NUM=1024 ROOT_IMAGE_DIR=dataset/NAIVE/media " + " ".join(cmd)
    else:
        full_cmd = f"PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' IMAGE_MAX_TOKEN_NUM=1024 ROOT_IMAGE_DIR=dataset/NAIVE/media " + " ".join(cmd)
    print(full_cmd)
    print("=" * 70)

    confirm = ask("\n确认开始训练? (y/n)", "y")
    if confirm.lower() != "y":
        print("❌ 已取消")
        return

    # 11. 执行
    print("\n🚀 开始训练...\n")

    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["IMAGE_MAX_TOKEN_NUM"] = "1024"
    env["ROOT_IMAGE_DIR"] = "dataset/NAIVE/media"
    if int(use_gpus) > 1:
        env["NPROC_PER_NODE"] = use_gpus

    # 记录开始时间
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
        print("完整执行命令:")
        print(full_cmd)
        print("=" * 70)
    except subprocess.CalledProcessError as e:
        end_time = datetime.now()
        end_time_str = end_time.strftime("%Y-%m-%d %H:%M:%S")
        duration = end_time - start_time
        hours, remainder = divmod(int(duration.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        duration_str = f"{hours}h {minutes}m {seconds}s"

        print("\n" + "=" * 70)
        print(f"❌ 训练失败: {e}")
        print("=" * 70)
        print(f"开始时间:   {start_time_str}")
        print(f"失败时间:   {end_time_str}")
        print(f"运行耗时:   {duration_str}")
        print("-" * 70)
        print("可复制的完整命令 (直接粘贴到终端执行):")
        print("-" * 70)
        print(full_cmd)
        print("=" * 70)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  训练被中断")
        print("-" * 70)
        print("可复制的完整命令 (直接粘贴到终端执行):")
        print("-" * 70)
        print(full_cmd)
        print("=" * 70)
        sys.exit(0)


if __name__ == "__main__":
    main()
