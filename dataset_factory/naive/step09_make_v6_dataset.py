#!/usr/bin/env python3
"""
生成 V6 数据集 (扩展内化 tokens: 50 个特殊 token + XML 格式 + 多数据集融合)

特点：
1. 扩展内化 tokens (50 个特殊 token: 1 main + 49 auxiliary)
2. V1 XML 格式输出 (<Analysis> + <Feedback>)
3. 多数据集融合 (接收多个 JSON 文件)
4. 三阶段渐进式训练，模拟 epoch 效果
5. 数据划分在负样本生成之前，避免数据泄露
6. 更快的阶段转换比例: 25%/50%/25% (vs V5 的 30%/40%/30%)

使用方法:
    python -m src.dataset_factory.naive.step09_make_v6_dataset \
        --samples a.json,b.json,c.json \
        --simulate-epoch-num 3 \
        --output-prefix dataset/NAIVE/v6

数据划分策略:
    - train (80%): 三阶段渐进 (25% 完整 → 50% 混合 → 25% 压缩)，每阶段重复 N 次
    - val (10%): 全压缩 tokens，含正负样本，不重复
    - test (10%): 全压缩 tokens，含正负样本，不重复

与 V5 的区别:
    - 使用 50 个特殊 token (vs V5 的 17 个)
    - 更快的阶段转换: 25%/50%/25% (vs V5 的 30%/40%/30%)
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from src.olbench.samples import load_samples, Sample
from src.common.system_prompts import (
    VERIFIER_SYSTEM_PROMPT_V1,
    get_verifier_system_prompt_v6,
)
from src.common.question4verifier import build_verifier_question


# ============================================================================
# XML 反馈模板
# ============================================================================

XML_FEEDBACK_POSITIVE = """<Analysis>
I have checked the candidate extraction against the text and image.
- All event types match the scene
- All arguments are correctly identified
- No significant information is missing
</Analysis>

<Feedback>
Correct.
</Feedback>"""


def generate_xml_feedback_positive() -> str:
    """生成正样本的 V1 XML 反馈"""
    return XML_FEEDBACK_POSITIVE


def generate_xml_feedback_missing_event(events: List[Dict]) -> str:
    """生成缺失事件的 V1 XML 反馈"""
    n = len(events)
    lines = []
    for event in events:
        event_class = event.get('event_class', '')
        event_subtype = event.get('event_subtype', '')
        trigger = event.get('trigger', {}).get('text', '')
        lines.append(f'You missed an event: {event_class}:{event_subtype} (trigger: "{trigger}"). Please add it to the extraction.')

    feedback = "\n".join(lines)

    return f"""<Analysis>
I have checked the candidate extraction and found issues:
- Found {n} missing event(s)
</Analysis>

<Feedback>
{feedback}
</Feedback>"""


def generate_xml_feedback_missing_argument(trigger: str, args: List[Dict]) -> str:
    """生成缺失论元的 V1 XML 反馈"""
    n = len(args)
    lines = []
    for arg in args:
        role = arg.get('role', '')
        entity = arg.get('entity', '')
        lines.append(f'For the event (trigger: "{trigger}"), you missed the following argument: {role}: "{entity}". Please add it to the extraction.')

    feedback = "\n".join(lines)

    return f"""<Analysis>
I have checked the candidate extraction and found issues:
- Found {n} missing argument(s)
</Analysis>

<Feedback>
{feedback}
</Feedback>"""


def generate_xml_feedback_wrong_type(trigger: str, current: str, correct: str) -> str:
    """生成错误类型的 V1 XML 反馈"""
    return f"""<Analysis>
I have checked the candidate extraction and found issues:
- Found 1 wrong event type(s)
</Analysis>

<Feedback>
The event (trigger: "{trigger}") has wrong type {current}, it should be {correct}.
</Feedback>"""


def generate_xml_feedback_wrong_role(entity: str, current_role: str, correct_role: str) -> str:
    """生成错误角色的 V1 XML 反馈"""
    return f"""<Analysis>
I have checked the candidate extraction and found issues:
- Found 1 wrong argument role(s)
</Analysis>

<Feedback>
For entity "{entity}", the role {current_role} is incorrect. It should be {correct_role}.
</Feedback>"""


# ============================================================================
# 负样本扰动策略 (从 generate_samples.py 复用并适配)
# ============================================================================

def normalize_events(
    events: List[Dict],
    with_offset: bool = False,
    with_bbox: bool = False
) -> List[Dict]:
    """规范化事件列表：移除 offset 和 bbox 信息"""
    normalized = copy.deepcopy(events)

    for event in normalized:
        trigger = event.get('trigger', {})
        if isinstance(trigger, dict) and not with_offset:
            trigger.pop('offset', None)

        for arg in event.get('arguments', []):
            if not with_offset:
                arg.pop('offset', None)
            if not with_bbox:
                arg.pop('visual_grounding', None)

    return normalized


def perturb_missing_event(events: List[Dict]) -> Optional[Tuple[List[Dict], str]]:
    """
    扰动：随机删除一个事件

    Returns:
        (perturbed_events, xml_feedback) 或 None
    """
    if len(events) < 2:
        return None

    events_copy = copy.deepcopy(events)
    removed_idx = random.randint(0, len(events_copy) - 1)
    removed_event = events_copy.pop(removed_idx)
    normalized = normalize_events(events_copy)

    feedback = generate_xml_feedback_missing_event([removed_event])

    return normalized, feedback


def perturb_missing_argument(events: List[Dict]) -> Optional[Tuple[List[Dict], str]]:
    """
    扰动：随机删除某个事件的某个论元

    Returns:
        (perturbed_events, xml_feedback) 或 None
    """
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    events_copy = copy.deepcopy(events)
    target_idx, target_event_orig = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])

    num_to_remove = min(random.randint(1, 2), len(arguments))
    removed_indices = random.sample(range(len(arguments)), num_to_remove)
    removed_args = [arguments[i] for i in removed_indices]

    events_copy[target_idx]['arguments'] = [
        arg for i, arg in enumerate(arguments) if i not in removed_indices
    ]
    normalized = normalize_events(events_copy)

    trigger_text = target_event_orig.get('trigger', {}).get('text', '')
    feedback = generate_xml_feedback_missing_argument(trigger_text, removed_args)

    return normalized, feedback


def perturb_wrong_event_type(events: List[Dict]) -> Tuple[List[Dict], str]:
    """
    扰动：随机修改一个事件的类型

    Returns:
        (perturbed_events, xml_feedback)
    """
    events_copy = copy.deepcopy(events)
    target_idx = random.randint(0, len(events_copy) - 1)

    original_class = events[target_idx].get('event_class', '')
    original_subtype = events[target_idx].get('event_subtype', '')
    trigger_text = events[target_idx].get('trigger', {}).get('text', '')

    event_types = [
        ('Justice', 'Arrest-Jail'),
        ('Life', 'Die'),
        ('Public Security', 'Attack'),
        ('Activity', 'Meeting'),
        ('Personnel', 'Start-Position'),
        ('Natural Disaster', 'Natural Disaster'),
        ('Mobile', 'Transport'),
        ('Exhibition', 'Presenting'),
    ]

    wrong_type = random.choice([t for t in event_types if t != (original_class, original_subtype)])
    events_copy[target_idx]['event_class'] = wrong_type[0]
    events_copy[target_idx]['event_subtype'] = wrong_type[1]
    normalized = normalize_events(events_copy)

    current = f"{wrong_type[0]}:{wrong_type[1]}"
    correct = f"{original_class}:{original_subtype}"
    feedback = generate_xml_feedback_wrong_type(trigger_text, current, correct)

    return normalized, feedback


def perturb_wrong_argument_role(events: List[Dict]) -> Optional[Tuple[List[Dict], str]]:
    """
    扰动：随机修改某个事件的某个论元角色

    Returns:
        (perturbed_events, xml_feedback) 或 None
    """
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    events_copy = copy.deepcopy(events)
    target_idx, _ = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])
    target_arg_idx = random.randint(0, len(arguments) - 1)

    original_role = arguments[target_arg_idx].get('role', '')
    entity = arguments[target_arg_idx].get('entity', '')

    common_roles = ['Agent', 'Patient', 'Victim', 'Place', 'Time', 'Instrument', 'Attacker', 'Target']
    wrong_role = random.choice([r for r in common_roles if r != original_role])

    events_copy[target_idx]['arguments'][target_arg_idx]['role'] = wrong_role
    normalized = normalize_events(events_copy)

    feedback = generate_xml_feedback_wrong_role(entity, wrong_role, original_role)

    return normalized, feedback


# ============================================================================
# 样本生成
# ============================================================================

def generate_samples_from_gold(sample: Sample) -> List[Tuple[List[Dict], str]]:
    """
    从单个样本生成正负样本对

    Args:
        sample: 原始样本

    Returns:
        List of (candidate_events, xml_feedback) tuples
    """
    results = []
    events = sample.gold

    if not events:
        return results

    # 1. 正样本
    normalized = normalize_events(events)
    results.append((normalized, generate_xml_feedback_positive()))

    # 2. 负样本 (3-7 个)
    negative_strategies = [
        'missing_event',
        'missing_argument',
        'wrong_event_type',
        'wrong_argument_role'
    ]

    num_negatives = random.randint(3, 7)
    selected_strategies = random.choices(negative_strategies, k=num_negatives)

    for strategy in selected_strategies:
        result = None

        if strategy == 'missing_event' and len(events) > 1:
            result = perturb_missing_event(events)
        elif strategy == 'missing_argument':
            result = perturb_missing_argument(events)
        elif strategy == 'wrong_event_type':
            result = perturb_wrong_event_type(events)
        elif strategy == 'wrong_argument_role':
            result = perturb_wrong_argument_role(events)

        if result:
            results.append(result)

    return results


# 图片路径前缀 (训练时通过 ROOT_IMAGE_DIR 环境变量指定)
IMAGE_PREFIX = "dataset/NAIVE/media/"


def strip_image_prefix(image_path: str) -> str:
    """去掉图片路径前缀，保留相对路径"""
    if image_path and image_path.startswith(IMAGE_PREFIX):
        return image_path[len(IMAGE_PREFIX):]
    return image_path


def convert_to_sft(
    sample: Sample,
    candidate_events: List[Dict],
    xml_feedback: str,
    full_prompt: bool
) -> Dict:
    """
    转换为 MS-SWIFT SFT 格式

    Args:
        sample: 原始样本
        candidate_events: 候选事件列表
        xml_feedback: XML 格式反馈
        full_prompt: 是否使用完整 system prompt

    Returns:
        SFT 格式字典
    """
    system_prompt = VERIFIER_SYSTEM_PROMPT_V1 if full_prompt else get_verifier_system_prompt_v6()

    # 构建 user content
    user_content = build_verifier_question(sample.text, candidate_events, normalize=False)

    # 图片路径去掉前缀 (训练时通过 ROOT_IMAGE_DIR 指定)
    image_path = strip_image_prefix(sample.image) if sample.image else None

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": xml_feedback}
        ],
        "images": [image_path] if image_path else []
    }


# ============================================================================
# 主函数
# ============================================================================

def load_all_samples(sample_files: List[str]) -> List[Sample]:
    """加载并合并多个样本文件"""
    all_samples = []
    for filepath in sample_files:
        filepath = filepath.strip()
        if not filepath:
            continue
        print(f"📂 加载: {filepath}")
        samples = load_samples(filepath, shuffle=False)
        print(f"   → {len(samples)} 个样本")
        all_samples.extend(samples)
    return all_samples


def save_jsonl(data: List[Dict], filepath: str):
    """保存 JSONL 文件"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def make_v6_dataset(
    sample_files: List[str],
    output_prefix: str,
    simulate_epochs: int = 3,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> None:
    """
    生成 V6 数据集

    Args:
        sample_files: 输入样本文件列表
        output_prefix: 输出文件前缀 (如 dataset/NAIVE/v6 -> v6_train.jsonl)
        simulate_epochs: 模拟 epoch 数量
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子
    """
    random.seed(seed)

    print("=" * 80)
    print("📦 生成 V6 数据集 (50 个特殊 token + XML 格式)")
    print("=" * 80)
    print(f"🎲 随机种子: {seed}")
    print(f"📊 模拟 epochs: {simulate_epochs}")
    print(f"📊 划分比例: train={train_ratio:.0%}, val={val_ratio:.0%}, test={1-train_ratio-val_ratio:.0%}")
    print(f"📊 阶段分布: 25% / 50% / 25% (更快转换)")
    print()

    # 1. 加载所有样本
    print("📂 加载样本文件...")
    all_samples = load_all_samples(sample_files)
    total = len(all_samples)
    print(f"✅ 总样本数: {total}")
    print()

    if total == 0:
        print("⚠️  未找到样本")
        return

    # 2. 划分数据集 (在负样本生成之前!)
    print("✂️  划分数据集 (源头层面，避免数据泄露)...")
    random.shuffle(all_samples)

    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    train_raw = all_samples[:train_end]
    val_raw = all_samples[train_end:val_end]
    test_raw = all_samples[val_end:]

    print(f"   train: {len(train_raw)} 原始样本 ({train_ratio:.0%})")
    print(f"   val:   {len(val_raw)} 原始样本 ({val_ratio:.0%})")
    print(f"   test:  {len(test_raw)} 原始样本 ({1-train_ratio-val_ratio:.0%})")
    print()

    # 3. 训练集内部划分 (V6: 25% / 25% / 25% / 25%)
    # stage1_samples     → stage1_full
    # stage2_samples_A   → stage2_full
    # stage2_samples_B   → stage2_inter
    # stage3_samples     → stage3_inter
    n_train = len(train_raw)
    stage1_end = int(n_train * 0.25)
    stage2a_end = int(n_train * 0.50)
    stage2b_end = int(n_train * 0.75)

    stage1_samples = train_raw[:stage1_end]           # 25%
    stage2_samples_A = train_raw[stage1_end:stage2a_end]   # 25% → stage2_full
    stage2_samples_B = train_raw[stage2a_end:stage2b_end]  # 25% → stage2_inter
    stage3_samples = train_raw[stage2b_end:]          # 25%

    print("📊 训练集内部划分 (V6: 25%/25%/25%/25%):")
    print(f"   stage1_samples   → stage1_full:  {len(stage1_samples)} 样本 (25%)")
    print(f"   stage2_samples_A → stage2_full:  {len(stage2_samples_A)} 样本 (25%)")
    print(f"   stage2_samples_B → stage2_inter: {len(stage2_samples_B)} 样本 (25%)")
    print(f"   stage3_samples   → stage3_inter: {len(stage3_samples)} 样本 (25%)")
    print()

    # 4. 生成训练数据
    # ========================================================================
    # 核心公式: shuffle(stage1_full * N) + shuffle((stage2_full + stage2_inter) * N) + shuffle(stage3_inter * N)
    # ========================================================================
    print(f"🔄 生成训练数据...")
    N = simulate_epochs
    print(f"   公式: shuffle(stage1_full * {N}) + shuffle((stage2_full + stage2_inter) * {N}) + shuffle(stage3_inter * {N})")

    def generate_data(samples: List[Sample], full_prompt: bool) -> List[Dict]:
        """从样本生成 SFT 数据"""
        data = []
        for sample in samples:
            pairs = generate_samples_from_gold(sample)
            for events, feedback in pairs:
                data.append(convert_to_sft(sample, events, feedback, full_prompt=full_prompt))
        return data

    def shuffle(data: List[Dict]) -> List[Dict]:
        """打乱列表并返回副本"""
        result = data.copy()
        random.shuffle(result)
        return result

    # ------------------------------------------------------------------------
    # 定义四个数据变量（来自不同样本）
    # ------------------------------------------------------------------------
    print("   生成 stage1_full  ← stage1_samples (25%)...")
    stage1_full = generate_data(stage1_samples, full_prompt=True)

    print("   生成 stage2_full  ← stage2_samples_A (25%)...")
    stage2_full = generate_data(stage2_samples_A, full_prompt=True)

    print("   生成 stage2_inter ← stage2_samples_B (25%)...")
    stage2_inter = generate_data(stage2_samples_B, full_prompt=False)

    print("   生成 stage3_inter ← stage3_samples (25%)...")
    stage3_inter = generate_data(stage3_samples, full_prompt=False)

    # ------------------------------------------------------------------------
    # 用公式构建最终数据
    # ------------------------------------------------------------------------
    print(f"   构建: shuffle(stage1_full * {N}) + shuffle((stage2_full + stage2_inter) * {N}) + shuffle(stage3_inter * {N})")

    train_data = (
        shuffle(stage1_full * N) +
        shuffle((stage2_full + stage2_inter) * N) +
        shuffle(stage3_inter * N)
    )

    # 统计信息
    s1_len = len(stage1_full * N)
    s2_len = len((stage2_full + stage2_inter) * N)
    s3_len = len(stage3_inter * N)

    print(f"✅ 训练数据: {len(train_data)} 样本")
    print(f"   [0:{s1_len}]           Stage 1: shuffle(stage1_full * {N}) = {s1_len} 样本")
    print(f"   [{s1_len}:{s1_len+s2_len}]       Stage 2: shuffle((stage2_full + stage2_inter) * {N}) = {s2_len} 样本")
    print(f"                              ├─ stage2_full * {N} = {len(stage2_full) * N}")
    print(f"                              └─ stage2_inter * {N} = {len(stage2_inter) * N}")
    print(f"   [{s1_len+s2_len}:{len(train_data)}]     Stage 3: shuffle(stage3_inter * {N}) = {s3_len} 样本")
    print()

    # 5. 生成 val/test 数据 (全压缩，含正负样本)
    print("🔄 生成验证/测试数据 (全压缩 tokens，含正负样本)...")

    val_data = []
    for sample in tqdm(val_raw, desc="   val", leave=False):
        pairs = generate_samples_from_gold(sample)
        for events, feedback in pairs:
            val_data.append(convert_to_sft(sample, events, feedback, full_prompt=False))

    test_data = []
    for sample in tqdm(test_raw, desc="   test", leave=False):
        pairs = generate_samples_from_gold(sample)
        for events, feedback in pairs:
            test_data.append(convert_to_sft(sample, events, feedback, full_prompt=False))

    # val/test 内部 shuffle
    random.shuffle(val_data)
    random.shuffle(test_data)

    print(f"✅ 验证数据: {len(val_data)} 样本")
    print(f"✅ 测试数据: {len(test_data)} 样本")
    print()

    # 6. 保存
    train_file = f"{output_prefix}_train.jsonl"
    val_file = f"{output_prefix}_val.jsonl"
    test_file = f"{output_prefix}_test.jsonl"

    print(f"💾 保存...")
    save_jsonl(train_data, train_file)
    save_jsonl(val_data, val_file)
    save_jsonl(test_data, test_file)

    # 打印统计
    print()
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始样本: {total}")
    print(f"   训练样本: {len(train_data)} (含正负样本，{simulate_epochs} epochs)")
    print(f"   验证样本: {len(val_data)} (含正负样本)")
    print(f"   测试样本: {len(test_data)} (含正负样本)")
    print()
    print(f"📂 输出文件:")
    print(f"   {train_file}")
    print(f"   {val_file}")
    print(f"   {test_file}")
    print()
    print(f"📝 V6 特点:")
    print(f"   - 特殊 token 数量: 50 (1 main + 49 auxiliary)")
    print(f"   - 阶段分布: 25% / 50% / 25%")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成 V6 数据集 (50 个特殊 token + XML 格式 + 多数据集融合)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.naive.step09_make_v6_dataset \\
      --samples a.json,b.json,c.json \\
      --simulate-epoch-num 3 \\
      --output-prefix dataset/NAIVE/v6

输出文件:
  - {prefix}_train.jsonl: 三阶段渐进式数据，含正负样本，重复 N epochs
  - {prefix}_val.jsonl:   全压缩 tokens，含正负样本
  - {prefix}_test.jsonl:  全压缩 tokens，含正负样本

与 V5 的区别:
  - 使用 50 个特殊 token (vs V5 的 17 个)
  - 阶段分布: 25%/50%/25% (vs V5 的 30%/40%/30%)
        """
    )

    parser.add_argument('--samples', type=str, required=True,
                        help='逗号分隔的样本文件路径 (如 a.json,b.json,c.json)')
    parser.add_argument('--simulate-epoch-num', type=int, default=3,
                        help='模拟 epoch 数量 (默认 3)')
    parser.add_argument('--output-prefix', type=str, default='dataset/NAIVE/v6',
                        help='输出文件前缀 (默认 dataset/NAIVE/v6 -> v6_train.jsonl 等)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='训练集比例 (默认 0.8)')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='验证集比例 (默认 0.1)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认 42)')

    args = parser.parse_args()

    # 解析样本文件列表
    sample_files = args.samples.split(',')

    # 验证文件存在
    for filepath in sample_files:
        filepath = filepath.strip()
        if filepath and not Path(filepath).exists():
            print(f"❌ 错误: 文件不存在: {filepath}")
            sys.exit(1)

    output_prefix = args.output_prefix

    try:
        make_v6_dataset(
            sample_files=sample_files,
            output_prefix=output_prefix,
            simulate_epochs=args.simulate_epoch_num,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
