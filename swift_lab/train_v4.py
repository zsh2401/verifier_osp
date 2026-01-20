#!/usr/bin/env python3
"""
Verifier V4 训练脚本 (交互式 + 阶段选择)

新增功能:
- 阶段选择 (1/2/3)
- special_tokens 路径配置
- 强制添加 --modules_to_save model.language_model.embed_tokens lm_head

使用方法:
    python -m src.swift_lab.train_v4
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
CONFIG_FILE = Path.home() / ".cache" / "last_train_v4.json"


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
    "2": ("left", "左侧裁剪 (⚠️ 多模态可能OOM)"),
    "3": ("right", "右侧裁剪 (⚠️ 多模态可能OOM)"),
}

IMAGE_MAX_TOKEN_OPTIONS = {
    "1": ("512", "低分辨率 (节省显存)"),
    "2": ("768", "中等分辨率"),
    "3": ("1024", "高分辨率 (默认)"),
}

STAGES = {
    "1": ("阶段1: 全 System 训练", {
        "freeze_vit": "true", "freeze_llm": "true", "freeze_aligner": "false",
        "train_dataset": "dataset/NAIVE/v4_stage1_full.jsonl",
    }),
    "2": ("阶段2: 五五混合训练", {
        "freeze_vit": "true", "freeze_llm": "false", "freeze_aligner": "false",
        "train_dataset": "dataset/NAIVE/v4_stage2_mixed.jsonl",
    }),
    "3": ("阶段3: 特化训练", {
        "freeze_vit": "false", "freeze_llm": "false", "freeze_aligner": "false",
        "train_dataset": "dataset/NAIVE/v4_stage3_special.jsonl",
    }),
}


def get_checkpoint_base_path(model_name: str, stage: str) -> str:
    """获取 checkpoint 基础路径 (用于查找已有 checkpoints)"""
    return f"checkpoints/verifier_v4_{model_name.lower()}_stage{stage}"


def get_checkpoint_path(model_name: str, stage: str) -> str:
    """获取 checkpoint 路径 (不记忆，每次根据模型名和阶段生成)"""
    return f"checkpoints/verifier_v4_{model_name.lower()}_stage{stage}"


def get_adapters_path(model_name: str, stage: str) -> str:
    """获取上一阶段的 adapter 基础路径"""
    if stage == "1":
        return ""
    prev_stage = str(int(stage) - 1)
    return get_checkpoint_base_path(model_name, prev_stage)


def list_versions(base_path: str) -> list:
    """列出目录下的所有 version (v{X}-{timestamp} 格式)"""
    base = Path(base_path)
    if not base.exists():
        return []

    versions = []
    for item in base.iterdir():
        if item.is_dir() and item.name.startswith("v"):
            versions.append(item.name)

    # 按版本号排序
    def version_key(v):
        try:
            return int(v.split("-")[0][1:])
        except (ValueError, IndexError):
            return 0
    versions.sort(key=version_key)
    return versions


def list_checkpoints(version_path: str) -> list:
    """列出 version 目录下的所有 checkpoint"""
    base = Path(version_path)
    if not base.exists():
        return []

    checkpoints = []
    for item in base.iterdir():
        if item.is_dir() and item.name.startswith("checkpoint-"):
            checkpoints.append(item.name)

    # 按 step 数字排序
    def ckpt_key(c):
        try:
            return int(c.split("-")[1])
        except (ValueError, IndexError):
            return 0
    checkpoints.sort(key=ckpt_key)
    return checkpoints


def select_adapter_checkpoint(adapters_base: str) -> str:
    """交互式选择 adapter checkpoint (两级: version -> checkpoint)"""
    # 第一级: 选择 version
    versions = list_versions(adapters_base)
    if not versions:
        print(f"\n⚠️  警告: 未找到上一阶段的 version ({adapters_base})")
        print("    将从头开始训练")
        return ""

    print(f"\n📦 选择上一阶段的 Version ({adapters_base}):")
    for i, ver in enumerate(versions, 1):
        marker = " *" if i == len(versions) else ""
        print(f"  {i}) {ver}{marker}")

    default_ver = str(len(versions))  # 默认选最新的
    ver_choice = ask("选择 version", default_ver)
    try:
        ver_idx = int(ver_choice) - 1
        if 0 <= ver_idx < len(versions):
            selected_version = versions[ver_idx]
        else:
            selected_version = versions[-1]
    except ValueError:
        selected_version = versions[-1]

    version_path = str(Path(adapters_base) / selected_version)

    # 第二级: 选择 checkpoint
    checkpoints = list_checkpoints(version_path)
    if not checkpoints:
        print(f"\n⚠️  警告: 该 version 下未找到 checkpoint ({version_path})")
        print("    将从头开始训练")
        return ""

    print(f"\n📦 选择 Checkpoint ({selected_version}):")
    for i, ckpt in enumerate(checkpoints, 1):
        marker = " *" if i == len(checkpoints) else ""
        print(f"  {i}) {ckpt}{marker}")

    default_ckpt = str(len(checkpoints))  # 默认选最新的
    ckpt_choice = ask("选择 checkpoint", default_ckpt)
    try:
        ckpt_idx = int(ckpt_choice) - 1
        if 0 <= ckpt_idx < len(checkpoints):
            selected_ckpt = checkpoints[ckpt_idx]
        else:
            selected_ckpt = checkpoints[-1]
    except ValueError:
        selected_ckpt = checkpoints[-1]

    return str(Path(version_path) / selected_ckpt)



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
            # 处理 STAGES 格式 (description, config_dict)
            if isinstance(value[1], dict):
                print(f"  {key}) {value[0]}{marker}")
            else:
                print(f"  {key}) {value[1]} ({value[0]}){marker}")
        else:
            marker = " *" if key == default else ""
            print(f"  {key}) {value}{marker}")
    return ask("选择", default)


def main():
    print("=" * 60)
    print("🚀 Verifier V4 训练配置 (阶段式训练)")
    print("=" * 60)

    # 加载上次配置
    last = load_last_config()
    if last:
        print("📝 已加载上次配置 (显示为默认值)")

    # 1. 选择模型 (先选模型，用于生成路径)
    default_model = last.get("model_choice", "3")
    model_choice = ask_choice("选择基座模型:", MODELS, default_model)
    model_id, model_name, defaults = MODELS.get(model_choice, MODELS["3"])

    # 2. 选择训练阶段
    default_stage = last.get("stage_choice", "1")
    stage_choice = ask_choice("选择训练阶段:", STAGES, default_stage)
    stage_name, stage_config = STAGES.get(stage_choice, STAGES["1"])
    print(f"  → {stage_name}")

    # 使用固定的 adapters_path 和 output_dir (基于模型名)
    adapters_base = get_adapters_path(model_name, stage_choice)
    output_dir = get_checkpoint_path(model_name, stage_choice)

    # 阶段2/3需要选择具体的 checkpoint (两级选择: version -> checkpoint)
    adapters_path = ""
    if adapters_base:
        adapters_path = select_adapter_checkpoint(adapters_base)

    if adapters_path:
        print(f"  → 上一阶段 Adapter: {adapters_path}")
    print(f"  → 输出目录: {output_dir}")

    # 2. 训练类型
    default_train_type = last.get("train_type_choice", "1")
    train_type_choice = ask_choice("选择训练类型:", TRAIN_TYPES, default_train_type)
    train_type_selection = TRAIN_TYPES.get(train_type_choice, "lora")
    # QLoRA 实际上是 LoRA + 量化，train_type 仍然是 lora
    use_qlora = (train_type_selection == "qlora")
    train_type = "lora" if use_qlora else train_type_selection

    # 3. Special tokens 路径
    print("\n🔤 Special Tokens 配置:")
    default_special_tokens = last.get("special_tokens_path", "src/common/v4_special_tokens.txt")
    special_tokens_path = ask("  special_tokens 路径 (留空跳过)", default_special_tokens)

    # 4. LoRA 参数 (仅 lora/qlora)
    if train_type == "lora" or use_qlora:
        print("\n📐 LoRA 参数:")
        default_rank = last.get("lora_rank", str(defaults["rank"]))
        lora_rank = ask("  LoRA Rank", default_rank)
        default_alpha = last.get("lora_alpha", str(int(lora_rank) * 2))
        lora_alpha = ask("  LoRA Alpha", default_alpha)
    else:
        lora_rank, lora_alpha = "0", "0"

    # 5. 训练参数
    print("\n⚙️  训练参数:")
    default_batch = last.get("per_device_batch", str(defaults["batch"]))
    per_device_batch = ask("  Per-device batch size", default_batch)
    default_lr = last.get("learning_rate", defaults["lr"])
    learning_rate = ask("  Learning rate", default_lr)
    default_epochs = last.get("num_epochs", "3")
    num_epochs = ask("  Epochs", default_epochs)
    default_max_len = last.get("max_length", "4096")
    max_length = ask("  Max length", default_max_len)

    # 6. GPU 配置
    gpu_count = get_gpu_count()
    print(f"\n🖥️  检测到 {gpu_count} 个 GPU")
    default_gpus = last.get("use_gpus", str(gpu_count))
    use_gpus = ask("  使用 GPU 数量", default_gpus)

    # 7. Gradient checkpointing 和 accumulation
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

    # IMAGE_MAX_TOKEN_NUM 配置
    default_image_max_token = last.get("image_max_token_choice", "3")
    image_max_token_choice = ask_choice("选择图像最大 Token 数:", IMAGE_MAX_TOKEN_OPTIONS, default_image_max_token)
    image_max_token_value, image_max_token_desc = IMAGE_MAX_TOKEN_OPTIONS.get(image_max_token_choice, IMAGE_MAX_TOKEN_OPTIONS["3"])

    # 8. 数据加载配置
    cpu_count = get_cpu_count()
    print(f"\n📊 数据加载 (检测到 {cpu_count} 个 CPU 核心):")
    default_workers = last.get("dataloader_num_workers", str(max(1, cpu_count // 2)))
    dataloader_num_workers = ask("  Dataloader workers (训练时数据加载并行数)", default_workers)
    default_num_proc = last.get("dataset_num_proc", str(cpu_count))
    dataset_num_proc = ask("  Dataset num_proc (数据集预处理并行数)", default_num_proc)

    # 9. Freeze 配置 (阶段默认值可修改)
    print(f"\n🧊 冻结配置 (阶段 {stage_choice} 默认值):")
    default_freeze_vit = last.get("freeze_vit", stage_config["freeze_vit"])
    freeze_vit = ask("  🖼️  Freeze ViT (true/false)", default_freeze_vit)
    default_freeze_llm = last.get("freeze_llm", stage_config["freeze_llm"])
    freeze_llm = ask("  🧠 Freeze LLM (true/false)", default_freeze_llm)
    default_freeze_aligner = last.get("freeze_aligner", stage_config["freeze_aligner"])
    freeze_aligner = ask("  🔗 Freeze Aligner (true/false)", default_freeze_aligner)

    # 10. 数据集 (根据阶段自动确定，无验证集)
    train_dataset = stage_config["train_dataset"]
    print(f"\n📂 数据集与输出 (阶段 {stage_choice} 自动选择):")
    print(f"  训练集: {train_dataset}")
    print(f"  验证集: (无)")
    print(f"  输出目录: {output_dir}")

    # 保存本次配置
    current_config = {
        "stage_choice": stage_choice,
        "model_choice": model_choice,
        "train_type_choice": train_type_choice,
        "special_tokens_path": special_tokens_path,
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

    # 如果有上一阶段的 adapter，添加 --adapters 参数
    if adapters_path and adapters_path.strip():
        cmd.extend(["--adapters", adapters_path])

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
        # 强制添加 modules_to_save 以保存 embed_tokens 和 lm_head
        cmd.extend(["--modules_to_save", "model.language_model.embed_tokens", "lm_head"])

    # QLoRA 特有参数
    if use_qlora:
        cmd.extend(["--quant_bits", "4"])
        cmd.extend(["--bnb_4bit_compute_dtype", "bfloat16"])
        cmd.extend(["--bnb_4bit_quant_type", "nf4"])
        cmd.extend(["--bnb_4bit_use_double_quant", "true"])

    # 使用用户输入的 freeze 设置
    cmd.extend(["--freeze_vit", freeze_vit.lower()])
    cmd.extend(["--freeze_llm", freeze_llm.lower()])
    cmd.extend(["--freeze_aligner", freeze_aligner.lower()])

    if gradient_checkpointing.lower() == "true":
        cmd.extend(["--gradient_checkpointing", "true"])
        cmd.extend(["--vit_gradient_checkpointing", "false"])
    if use_flash_attn.lower() == "true":
        cmd.extend(["--attn_impl", "flash_attn"])
    cmd.extend(["--gradient_accumulation_steps", grad_accum])
    cmd.extend(["--eval_steps", "500"])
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

    # Special tokens 配置
    if special_tokens_path and special_tokens_path.strip():
        cmd.extend(["--new_special_tokens", special_tokens_path])

    # DeepSpeed 配置（用户选择）
    if deepspeed_value:
        cmd.extend(["--deepspeed", deepspeed_value])
        cmd.extend(["--ddp_find_unused_parameters", "false"])

    # Truncation strategy
    cmd.extend(["--truncation_strategy", truncation_value])

    # 12. 展示完整参数
    print("\n" + "=" * 70)
    print(f"📋 完整训练参数 ({stage_name})")
    print("=" * 70)

    # 格式化显示所有参数
    params = {}
    i = 1
    while i < len(cmd):
        if cmd[i].startswith("--"):
            key = cmd[i][2:]
            # 收集该参数的所有值
            values = []
            i += 1
            while i < len(cmd) and not cmd[i].startswith("--"):
                values.append(cmd[i])
                i += 1
            params[key] = " ".join(values) if values else "true"
        else:
            i += 1

    # 分组显示
    print("\n🎯 训练阶段:")
    print(f"  阶段                         {stage_choice} - {stage_name}")

    print("\n🤖 模型配置:")
    print(f"  --model                      {params.get('model', '')}")
    if adapters_path and adapters_path.strip():
        print(f"  --adapters                   {params.get('adapters', '')}")
    print(f"  --train_type                 {params.get('train_type', '')}")
    print(f"  --torch_dtype                {params.get('torch_dtype', '')}")

    if train_type == "lora" or use_qlora:
        print(f"\n📐 LoRA 配置:")
        print(f"  --lora_rank                  {params.get('lora_rank', '')}")
        print(f"  --lora_alpha                 {params.get('lora_alpha', '')}")
        print(f"  --target_modules             {params.get('target_modules', '')}")
        print(f"  --modules_to_save            {params.get('modules_to_save', '')}")

    if use_qlora:
        print(f"\n🔢 QLoRA 量化配置:")
        print(f"  --quant_bits                 {params.get('quant_bits', '')}")
        print(f"  --bnb_4bit_compute_dtype     {params.get('bnb_4bit_compute_dtype', '')}")
        print(f"  --bnb_4bit_quant_type        {params.get('bnb_4bit_quant_type', '')}")
        print(f"  --bnb_4bit_use_double_quant  {params.get('bnb_4bit_use_double_quant', '')}")

    if special_tokens_path and special_tokens_path.strip():
        print(f"\n🔤 Special Tokens:")
        print(f"  --new_special_tokens         {params.get('new_special_tokens', '')}")

    print(f"\n📂 数据集:")
    print(f"  --dataset                    {params.get('dataset', '')}")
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

    print(f"\n🔧 优化配置 (阶段 {stage_choice}):")
    print(f"  --freeze_vit                 {params.get('freeze_vit', '')}")
    print(f"  --freeze_llm                 {params.get('freeze_llm', '')}")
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
    print(f"  IMAGE_MAX_TOKEN_NUM          {image_max_token_value} ({image_max_token_desc})")
    print(f"  ROOT_IMAGE_DIR               dataset/NAIVE/media")
    print(f"  PYTORCH_CUDA_ALLOC_CONF      expandable_segments:True")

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
