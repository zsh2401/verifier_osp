#!/usr/bin/env python3
"""
将标注数据转换为 Swift RL 训练格式

RL 版本特点:
- messages 中不包含 assistant 回答（只有 system + user）
- 原本的 assistant 回答放到 solution 字段中
- 用于强化学习训练（GRPO/DPO/PPO 等）

输出格式:
{
    "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."}
    ],
    "solution": "{\"correct\": true, ...}",
    "images": ["path/to/image.jpg"]
}

使用方法:
    python -m src.dataset_factory.nytimes.step06_to_swift_rl \
        --index-db /path/to/label/index.db \
        --out-dir /path/to/swift_data
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import argparse
import sys
import random
from tqdm import tqdm

# 复用 V2 的核心逻辑
from src.dataset_factory.nytimes.step06_to_swift_v2 import (
    to_swift_chat_v2,
    get_tokenizer,
    count_tokens,
    load_samples_from_db
)


def v2_sample_to_rl(v2_sample: Dict[str, Any]) -> Dict[str, Any]:
    """
    将 V2 SFT 样本转换为 RL 格式

    V2 格式: {"messages": [system, user, assistant], "images": [...]}
    RL 格式: {"messages": [system, user], "images": [...], "solution": "..."}
    """
    messages = v2_sample.get("messages", [])
    images = v2_sample.get("images", [])

    # 提取 assistant 的回答作为 solution
    solution = ""
    rl_messages = []

    for msg in messages:
        if msg.get("role") == "assistant":
            solution = msg.get("content", "")
        else:
            rl_messages.append(msg)

    return {
        "messages": rl_messages,
        "images": images,
        "solution": solution
    }


def convert_to_swift_rl(
    db_path: Path,
    out_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    将标注数据转换为 Swift RL 训练格式

    输出文件: train_rl.jsonl / val_rl.jsonl / test_rl.jsonl
    """
    random.seed(seed)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为 1.0"

    print("=" * 80)
    print("📦 数据转换：标注数据 → Swift RL 训练格式")
    print("=" * 80)
    print(f"📂 输入数据库: {db_path}")
    print(f"📂 输出目录: {out_dir}")
    print(f"📊 数据集划分: Train={train_ratio:.1%} / Val={val_ratio:.1%} / Test={test_ratio:.1%}")
    print(f"🎲 随机种子: {seed}")
    print()

    out_dir.mkdir(parents=True, exist_ok=True)

    # 读取所有已标注样本
    all_samples = load_samples_from_db(db_path)
    total_count = len(all_samples)

    if total_count == 0:
        print("⚠️  未找到已标注样本（status='labeled'）")
        return

    print(f"✅ 找到 {total_count:,} 个已标注样本")
    print()

    # 随机打乱
    print("🔀 随机打乱样本顺序...")
    random.shuffle(all_samples)
    print("✅ 完成")
    print()

    # 划分数据集
    print("✂️  划分数据集...")
    train_end = int(total_count * train_ratio)
    val_end = train_end + int(total_count * val_ratio)

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    print(f"   Train: {len(train_samples):,} 个样本")
    print(f"   Val:   {len(val_samples):,} 个样本")
    print(f"   Test:  {len(test_samples):,} 个样本")
    print()

    # 输出文件 (RL)
    rl_files = {
        "Train": out_dir / "train_rl.jsonl",
        "Val": out_dir / "val_rl.jsonl",
        "Test": out_dir / "test_rl.jsonl"
    }

    # 删除旧文件
    for file_path in rl_files.values():
        if file_path.exists():
            print(f"   🗑️  删除旧文件: {file_path.name}")
            file_path.unlink()

    # 转换并保存
    print()
    print("🔄 开始转换...")
    print()

    splits = [
        ("Train", train_samples),
        ("Val", val_samples),
        ("Test", test_samples)
    ]

    total_rl_conversations = 0
    split_rl_counts = {}

    # Token 统计
    tokenizer = get_tokenizer()
    all_token_counts = {
        "system": [],
        "user": [],
        "solution": [],
        "total": []
    }

    for split_name, samples in splits:
        print(f"📝 处理 {split_name} 数据集...")
        rl_count = 0

        rl_file = rl_files[split_name]

        with open(rl_file, 'w', encoding='utf-8') as f_rl:
            for sample in tqdm(samples, desc=f"  {split_name}", unit="sample", ncols=100):
                # 先生成 V2 格式样本
                swift_samples = to_swift_chat_v2(sample)

                if swift_samples:
                    for swift_sample in swift_samples:
                        if swift_sample and swift_sample.get('messages'):
                            # 转换为 RL 格式
                            rl_sample = v2_sample_to_rl(swift_sample)
                            f_rl.write(json.dumps(rl_sample, ensure_ascii=False) + '\n')
                            rl_count += 1

                            # 统计 token 数量
                            if tokenizer is not None:
                                messages = rl_sample.get('messages', [])
                                solution = rl_sample.get('solution', '')

                                system_tokens = 0
                                user_tokens = 0

                                for msg in messages:
                                    role = msg.get('role', '')
                                    content = msg.get('content', '')
                                    token_count = count_tokens(content, tokenizer)

                                    if role == 'system':
                                        system_tokens = token_count
                                    elif role == 'user':
                                        user_tokens = token_count

                                solution_tokens = count_tokens(solution, tokenizer)

                                all_token_counts["system"].append(system_tokens)
                                all_token_counts["user"].append(user_tokens)
                                all_token_counts["solution"].append(solution_tokens)
                                all_token_counts["total"].append(system_tokens + user_tokens + solution_tokens)

        split_rl_counts[split_name] = rl_count
        total_rl_conversations += rl_count

        print(f"   ✅ RL: {rl_file.name}: {rl_count:,} 个对话")
        print()

    # 打印总结
    print("=" * 80)
    print("✅ 转换完成 (RL)")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始样本: {total_count:,}")
    print(f"   RL 对话数: {total_rl_conversations:,}")
    print(f"   扩充倍率: {total_rl_conversations / total_count:.2f}x")
    print()
    print(f"📂 RL 输出文件 (messages + solution):")
    for split_name, file_path in rl_files.items():
        print(f"   {file_path.name}: {split_rl_counts[split_name]:,} 个对话")
    print()

    # Token 统计报告
    if tokenizer is not None and all_token_counts["total"]:
        print("=" * 80)
        print("📊 Token 统计 (Qwen3-VL Tokenizer)")
        print("=" * 80)

        def calc_stats(token_list):
            if not token_list:
                return {"avg": 0, "min": 0, "max": 0, "median": 0}
            sorted_list = sorted(token_list)
            return {
                "avg": sum(token_list) / len(token_list),
                "min": sorted_list[0],
                "max": sorted_list[-1],
                "median": sorted_list[len(sorted_list) // 2]
            }

        system_stats = calc_stats(all_token_counts["system"])
        user_stats = calc_stats(all_token_counts["user"])
        solution_stats = calc_stats(all_token_counts["solution"])
        total_stats = calc_stats(all_token_counts["total"])

        print(f"System Prompt:")
        print(f"   平均: {system_stats['avg']:.1f} tokens")
        print(f"   范围: [{system_stats['min']}, {system_stats['max']}]")
        print()
        print(f"User Message (含图片占位符、文本、候选抽取):")
        print(f"   平均: {user_stats['avg']:.1f} tokens")
        print(f"   中位数: {user_stats['median']} tokens")
        print(f"   范围: [{user_stats['min']}, {user_stats['max']}]")
        print()
        print(f"Solution (期望的 JSON 输出):")
        print(f"   平均: {solution_stats['avg']:.1f} tokens")
        print(f"   中位数: {solution_stats['median']} tokens")
        print(f"   范围: [{solution_stats['min']}, {solution_stats['max']}]")
        print()
        print(f"Total (System + User + Solution):")
        print(f"   平均: {total_stats['avg']:.1f} tokens")
        print(f"   中位数: {total_stats['median']} tokens")
        print(f"   范围: [{total_stats['min']}, {total_stats['max']}]")
        print()

        # 长度分布统计
        buckets = [0, 512, 1024, 2048, 4096, 8192, float('inf')]
        bucket_names = ["<512", "512-1K", "1K-2K", "2K-4K", "4K-8K", ">8K"]
        bucket_counts = [0] * len(bucket_names)

        for total_tokens in all_token_counts["total"]:
            for i in range(len(buckets) - 1):
                if buckets[i] <= total_tokens < buckets[i + 1]:
                    bucket_counts[i] += 1
                    break

        print("长度分布:")
        for name, count in zip(bucket_names, bucket_counts):
            percentage = count / len(all_token_counts["total"]) * 100
            print(f"   {name:8s}: {count:5d} ({percentage:5.1f}%)")
        print()
    else:
        print("⚠️  未进行 token 统计 (tokenizer 不可用)")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='将标注数据转换为 Swift RL 训练格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.nytimes.step06_to_swift_rl \\
      --index-db /path/to/label/index.db \\
      --out-dir /path/to/swift_data

输出格式 (RL):
  {
    "messages": [{"role": "system", ...}, {"role": "user", ...}],
    "images": ["path/to/image.jpg"],
    "solution": "{\\"correct\\": true, ...}"
  }

输出文件: train_rl.jsonl / val_rl.jsonl / test_rl.jsonl
        """
    )

    parser.add_argument('--index-db', type=str, required=True, help='输入数据库路径')
    parser.add_argument('--out-dir', type=str, required=True, help='输出目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='训练集比例')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='验证集比例')
    parser.add_argument('--test-ratio', type=float, default=0.1, help='测试集比例')

    args = parser.parse_args()

    db_path = Path(args.index_db)
    out_dir = Path(args.out_dir)

    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"❌ 错误: 比例之和必须为 1.0")
        sys.exit(1)

    try:
        convert_to_swift_rl(
            db_path,
            out_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
