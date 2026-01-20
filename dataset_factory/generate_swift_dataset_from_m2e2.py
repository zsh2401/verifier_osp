#!/usr/bin/env python3
"""
M2E2 → MS-SWIFT Verifier 数据集生成脚本

将 M2E2 数据集转换为 MS-SWIFT 格式的 Verifier 训练数据，包含：
1. 正确样本（positive samples）- 正确的事件提取
2. 错误样本（negative samples）- 人工构造的错误提取

训练目标：让 Verifier 模型学会判断事件描述是否正确，并给出详细反馈。

Usage:
    python -m src.proj1st_swift.generate_swift_dataset_from_m2e2 \
        --output_dir dataset/swift_verifier \
        --error_ratio 3
"""

import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm

# 导入 M2E2 数据集加载器
from src.common.m2e2dataset import train_set, val_set, test_set, M2E2Sample


# ============================================================================
# 事件类型列表（用于生成错误样本）
# ============================================================================

EVENT_TYPES = [
    "Conflict:Attack",
    "Conflict:Demonstrate",
    "Justice:Arrest-Jail",
    "Life:Die",
    "Life:Injure",
    "Movement:Transport",
    "Contact:Meet",
    "Contact:Phone-Write",
    "Transaction:Transfer-Money",
    "Transaction:Transfer-Ownership",
]

COMMON_TRIGGERS = [
    "killed", "died", "attack", "protest", "arrested", "custody",
    "demonstration", "explosion", "shot", "injured", "meeting",
    "transported", "transferred"
]

ARGUMENT_ROLES = [
    "Person", "Agent", "Place", "Time", "Victim", "Attacker",
    "Participant", "Entity", "Instrument", "Destination", "Origin"
]


# ============================================================================
# 辅助函数：解析事件描述
# ============================================================================

def parse_event_description(response: str) -> Dict[str, Any]:
    """
    解析事件描述字符串为结构化数据

    输入格式:
        Event Type: Justice:Arrest-Jail
        Trigger: custody
        Arguments:
        - Person: man
        - Agent: officers

    返回: {"event_type": "...", "trigger": "...", "arguments": [...]}
    """
    lines = response.strip().split('\n')

    event_type = None
    trigger = None
    arguments = []

    in_arguments = False

    for line in lines:
        line = line.strip()

        if line.startswith("Event Type:"):
            event_type = line.replace("Event Type:", "").strip()
        elif line.startswith("Trigger:"):
            trigger = line.replace("Trigger:", "").strip()
        elif line.startswith("Arguments:"):
            in_arguments = True
        elif in_arguments and line.startswith("- "):
            # 解析参数: "- Person: man"
            arg_line = line[2:].strip()  # 去掉 "- "
            if ":" in arg_line:
                role, value = arg_line.split(":", 1)
                arguments.append({
                    "role": role.strip(),
                    "value": value.strip()
                })

    return {
        "event_type": event_type,
        "trigger": trigger,
        "arguments": arguments
    }


def format_event_description(event_data: Dict[str, Any]) -> str:
    """将结构化事件数据格式化为字符串"""
    lines = []

    if event_data.get("event_type"):
        lines.append(f"Event Type: {event_data['event_type']}")

    if event_data.get("trigger"):
        lines.append(f"Trigger: {event_data['trigger']}")

    if event_data.get("arguments"):
        lines.append("Arguments:")
        for arg in event_data["arguments"]:
            lines.append(f"- {arg['role']}: {arg['value']}")

    return '\n'.join(lines)


# ============================================================================
# 错误样本生成策略
# ============================================================================

def generate_wrong_event_type(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """错误类型1: 错误的事件类型"""
    corrupted = event_data.copy()

    # 选择一个不同的事件类型
    available_types = [t for t in EVENT_TYPES if t != event_data.get("event_type")]
    if available_types:
        corrupted["event_type"] = random.choice(available_types)

    return corrupted


def generate_wrong_trigger(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """错误类型2: 错误的触发词"""
    corrupted = event_data.copy()

    # 选择一个不同的触发词
    available_triggers = [t for t in COMMON_TRIGGERS if t != event_data.get("trigger")]
    if available_triggers:
        corrupted["trigger"] = random.choice(available_triggers)

    return corrupted


def generate_missing_arguments(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """错误类型3: 缺失参数"""
    corrupted = event_data.copy()

    if event_data.get("arguments") and len(event_data["arguments"]) > 1:
        # 随机删除一个参数
        corrupted["arguments"] = event_data["arguments"].copy()
        corrupted["arguments"].pop(random.randint(0, len(corrupted["arguments"]) - 1))

    return corrupted


def generate_wrong_argument_value(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """错误类型4: 错误的参数值"""
    corrupted = event_data.copy()

    if event_data.get("arguments"):
        corrupted["arguments"] = event_data["arguments"].copy()
        # 随机修改一个参数的值
        if corrupted["arguments"]:
            idx = random.randint(0, len(corrupted["arguments"]) - 1)
            corrupted["arguments"][idx] = corrupted["arguments"][idx].copy()
            corrupted["arguments"][idx]["value"] = "[WRONG_VALUE]"

    return corrupted


def generate_extra_arguments(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """错误类型5: 多余的参数（幻觉）"""
    corrupted = event_data.copy()

    if event_data.get("arguments"):
        corrupted["arguments"] = event_data["arguments"].copy()
        # 添加一个假的参数
        fake_role = random.choice(ARGUMENT_ROLES)
        corrupted["arguments"].append({
            "role": fake_role,
            "value": "hallucinated_value"
        })

    return corrupted


# ============================================================================
# 生成验证器训练样本
# ============================================================================

def generate_error_samples(
    correct_event: Dict[str, Any],
    num_errors: int = 3
) -> List[Dict[str, Any]]:
    """
    为每个正确样本生成多个错误版本

    Args:
        correct_event: 正确的事件数据
        num_errors: 生成错误样本的数量

    Returns:
        错误样本列表
    """
    error_generators = [
        generate_wrong_event_type,
        generate_wrong_trigger,
        generate_missing_arguments,
        generate_wrong_argument_value,
        generate_extra_arguments,
    ]

    error_samples = []

    # 随机选择 num_errors 种错误类型
    selected_generators = random.sample(
        error_generators,
        min(num_errors, len(error_generators))
    )

    for generator in selected_generators:
        try:
            corrupted = generator(correct_event)
            error_samples.append(corrupted)
        except Exception as e:
            print(f"  ⚠️ Error generating sample: {e}")
            continue

    return error_samples


def build_verifier_query(
    sample: M2E2Sample,
    generated_event: str,
    include_context: bool = True
) -> str:
    """
    构建验证器的 Query

    ⚠️ 重要：必须包含 <image> 标签以符合 MS-SWIFT 多模态格式

    格式：
        <image>
        Verify this event extraction from the image.

        Article context: ...

        Generated extraction:
        Event Type: ...
        Trigger: ...

        Provide verification feedback.
    """
    query_parts = [
        "<image>",  # ⭐ MS-SWIFT 多模态格式要求
        "Verify this event extraction from the image shown above."
    ]

    if include_context and sample.text:
        context = sample.text[:200].strip()
        if len(sample.text) > 200:
            context += "..."
        query_parts.append(f"\nArticle context: {context}")

    query_parts.append(f"\nGenerated extraction:\n{generated_event}")
    query_parts.append("\nProvide verification feedback:")

    return '\n'.join(query_parts)


def build_verifier_response_correct(correct_event: str) -> str:
    """构建正确样本的 Response"""
    return (
        f"Verification Result: ✅ CORRECT\n\n"
        f"The generated extraction is accurate and matches the image and article context.\n\n"
        f"Verified extraction:\n{correct_event}"
    )


def build_verifier_response_incorrect(
    correct_event: Dict[str, Any],
    wrong_event: Dict[str, Any]
) -> str:
    """构建错误样本的 Response（带详细反馈）"""
    feedback_lines = ["Verification Result: ❌ INCORRECT\n\nErrors found:"]

    error_count = 1

    # 检查事件类型
    if correct_event.get("event_type") != wrong_event.get("event_type"):
        feedback_lines.append(
            f"{error_count}. Event Type: Should be '{correct_event.get('event_type')}', "
            f"not '{wrong_event.get('event_type')}'"
        )
        feedback_lines.append("   - Check the visual content and article context")
        error_count += 1

    # 检查触发词
    if correct_event.get("trigger") != wrong_event.get("trigger"):
        feedback_lines.append(
            f"{error_count}. Trigger: Should be '{correct_event.get('trigger')}', "
            f"not '{wrong_event.get('trigger')}'"
        )
        feedback_lines.append("   - The trigger word should appear in the article")
        error_count += 1

    # 检查参数
    correct_args = {arg['role']: arg['value'] for arg in correct_event.get("arguments", [])}
    wrong_args = {arg['role']: arg['value'] for arg in wrong_event.get("arguments", [])}

    # 缺失的参数
    missing_roles = set(correct_args.keys()) - set(wrong_args.keys())
    if missing_roles:
        feedback_lines.append(f"{error_count}. Missing arguments:")
        for role in missing_roles:
            feedback_lines.append(f"   - {role}: {correct_args[role]}")
        error_count += 1

    # 错误的参数值
    for role in set(correct_args.keys()) & set(wrong_args.keys()):
        if correct_args[role] != wrong_args[role]:
            feedback_lines.append(
                f"{error_count}. Argument '{role}': Should be '{correct_args[role]}', "
                f"not '{wrong_args[role]}'"
            )
            error_count += 1

    # 多余的参数
    extra_roles = set(wrong_args.keys()) - set(correct_args.keys())
    if extra_roles:
        feedback_lines.append(f"{error_count}. Extra arguments (hallucination):")
        for role in extra_roles:
            feedback_lines.append(f"   - {role}: {wrong_args[role]}")
        error_count += 1

    # 添加正确答案
    feedback_lines.append(f"\nCorrect extraction should be:")
    feedback_lines.append(format_event_description(correct_event))

    return '\n'.join(feedback_lines)


def convert_to_verifier_samples(
    sample: M2E2Sample,
    image_dir: Path,
    include_context: bool = True,
    error_ratio: int = 3
) -> List[Dict[str, Any]]:
    """
    将 M2E2 样本转换为 Verifier 训练样本

    对于每个正确样本，生成 1 个正确 + N 个错误样本

    Args:
        sample: M2E2Sample 对象
        image_dir: 图像目录
        include_context: 是否包含文章上下文
        error_ratio: 每个正确样本对应的错误样本数量

    Returns:
        Verifier 训练样本列表
    """
    verifier_samples = []

    # 只处理跨模态样本
    if not sample.has_crossmodal_events():
        return verifier_samples

    for pair in sample.crossmodal_pairs:
        # 找到对应的文本事件
        text_event = None
        for event in sample.text_events:
            if event.sentence_id == pair.text_sentence_id:
                text_event = event
                break

        if not text_event or not text_event.event_mentions:
            continue

        # 找到对应的图像
        image_path = None
        image_id_base = pair.image_id.replace('.jpg', '')

        for i, img in enumerate(sample.images):
            img_id = img.get('image_id', f"{sample.article_id}_{i}")
            if img_id == image_id_base or img_id == pair.image_id:
                image_filename = f"{image_id_base}.jpg"
                image_path = str(image_dir / image_filename)
                break

        if not image_path:
            continue

        # 格式化正确的事件描述
        mention = text_event.event_mentions[0]
        correct_event_data = {
            "event_type": mention.get('event_type', ''),
            "trigger": mention.get('trigger', {}).get('text', ''),
            "arguments": [
                {"role": arg.get('role', ''), "value": arg.get('text', '')}
                for arg in mention.get('arguments', [])
            ]
        }

        correct_event_str = format_event_description(correct_event_data)

        # ====================================================================
        # 1. 生成正确样本（Positive Sample）
        # ====================================================================

        user_query = build_verifier_query(sample, correct_event_str, include_context)
        assistant_response = build_verifier_response_correct(correct_event_str)

        positive_sample = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert event extraction verifier. Your task is to carefully examine images and verify whether the generated event descriptions are accurate. Check the event type, trigger words, and arguments against both the visual content and article context."
                },
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": assistant_response}
            ],
            "images": [image_path],
            "metadata": {
                "article_id": sample.article_id,
                "sample_type": "positive",  # 正确样本
                "event_type": pair.event_type
            }
        }

        verifier_samples.append(positive_sample)

        # ====================================================================
        # 2. 生成错误样本（Negative Samples）
        # ====================================================================

        error_samples = generate_error_samples(correct_event_data, num_errors=error_ratio)

        for wrong_event_data in error_samples:
            wrong_event_str = format_event_description(wrong_event_data)

            user_query = build_verifier_query(sample, wrong_event_str, include_context)
            assistant_response = build_verifier_response_incorrect(correct_event_data, wrong_event_data)

            negative_sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an expert event extraction verifier. Your task is to carefully examine images and verify whether the generated event descriptions are accurate. Check the event type, trigger words, and arguments against both the visual content and article context."
                    },
                    {"role": "user", "content": user_query},
                    {"role": "assistant", "content": assistant_response}
                ],
                "images": [image_path],
                "metadata": {
                    "article_id": sample.article_id,
                    "sample_type": "negative",  # 错误样本
                    "event_type": pair.event_type
                }
            }

            verifier_samples.append(negative_sample)

    return verifier_samples


def save_jsonl(entries: List[Dict[str, Any]], output_file: Path) -> None:
    """保存为 JSONL 文件"""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in entries:
            # 移除元数据（训练时不需要）
            entry_clean = {k: v for k, v in entry.items() if k != 'metadata'}
            f.write(json.dumps(entry_clean, ensure_ascii=False) + '\n')

    print(f"✓ Saved {len(entries)} entries to {output_file}")


def print_statistics(entries: List[Dict[str, Any]]) -> None:
    """打印数据集统计信息"""
    print(f"\n{'='*60}")
    print("Dataset Statistics")
    print(f"{'='*60}")
    print(f"Total samples: {len(entries)}")

    # 统计正负样本
    positive_count = sum(1 for e in entries if e.get('metadata', {}).get('sample_type') == 'positive')
    negative_count = sum(1 for e in entries if e.get('metadata', {}).get('sample_type') == 'negative')

    print(f"\nSample distribution:")
    print(f"  ✅ Positive (correct): {positive_count}")
    print(f"  ❌ Negative (errors):  {negative_count}")
    print(f"  Ratio: 1:{negative_count/max(positive_count, 1):.1f}")

    # 统计事件类型
    event_types = {}
    for entry in entries:
        if 'metadata' in entry:
            event_type = entry['metadata'].get('event_type', 'Unknown')
            event_types[event_type] = event_types.get(event_type, 0) + 1

    print(f"\nEvent type distribution:")
    for event_type, count in sorted(event_types.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {event_type:30s} {count:3d}")

    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Generate Verifier training data from M2E2')
    parser.add_argument(
        '--output_dir',
        type=str,
        default='dataset/swift_verifier',
        help='Output directory for JSONL files'
    )
    parser.add_argument(
        '--image_dir',
        type=str,
        default='dataset/m2e2_rawdata/image/image',
        help='Directory where images are stored'
    )
    parser.add_argument(
        '--error_ratio',
        type=int,
        default=3,
        help='Number of error samples per correct sample (default: 3)'
    )
    parser.add_argument(
        '--no_context',
        action='store_true',
        help='Do not include article context in query'
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    image_dir = Path(args.image_dir)
    include_context = not args.no_context

    print(f"\n{'='*60}")
    print("M2E2 → Verifier Training Data")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"Image directory: {image_dir}")
    print(f"Include context: {include_context}")
    print(f"Error ratio: 1:{args.error_ratio} (1 correct : {args.error_ratio} errors)")
    print(f"{'='*60}\n")

    # 检查数据集是否加载
    if train_set is None or val_set is None or test_set is None:
        print("❌ Error: M2E2 dataset not loaded!")
        print("   Please ensure dataset files exist in dataset/m2e2_rawdata/")
        return

    # 转换各个数据集
    splits = {
        'train': train_set,
        'val': val_set,
        'test': test_set
    }

    for split_name, dataset in splits.items():
        print(f"\nProcessing {split_name} set...")

        entries = []
        for sample in tqdm(dataset.samples, desc=f"Converting {split_name}"):
            sample_entries = convert_to_verifier_samples(
                sample, image_dir, include_context, args.error_ratio
            )
            entries.extend(sample_entries)

        # 保存 JSONL
        output_file = output_dir / f"{split_name}.jsonl"
        save_jsonl(entries, output_file)

        # 打印统计信息
        print_statistics(entries)

    print(f"\n{'='*60}")
    print("✅ Conversion completed!")
    print(f"{'='*60}")
    print(f"\nGenerated files:")
    print(f"  - {output_dir}/train.jsonl")
    print(f"  - {output_dir}/val.jsonl")
    print(f"  - {output_dir}/test.jsonl")
    print(f"\nNext steps:")
    print(f"1. Review samples: head -1 {output_dir}/train.jsonl | python -m json.tool")
    print(f"2. Train with: swift sft --dataset {output_dir}/train.jsonl")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
