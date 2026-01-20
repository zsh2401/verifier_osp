#!/usr/bin/env python3
"""
将标注数据转换为 Swift 训练格式 (V2: 纯 JSON 输出，无 Analysis)

同时生成两种格式:
1. V2 SFT 格式: train_v2.jsonl (messages 包含 system/user/assistant)
2. RL 格式: train_rl.jsonl (messages 只含 system/user, solution 存放答案)

V2 版本特点:
- 模型输出为纯 JSON 格式，直接描述验证结果
- 不包含 Analysis 分析过程，只输出结构化结果

使用方法:
    python -m src.dataset_factory.nytimes.step06_to_swift_v2 \
        --index-db /path/to/label/index.db \
        --out-dir /path/to/swift_data
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import sqlite3
import json
import argparse
import sys
import random
import copy
from tqdm import tqdm
from PIL import Image

# 导入事件 Schema 定义
from src.common.event_schema import (
    EventAnnotation,
    Event,
    Trigger,
    Argument,
    VisualGrounding
)
from src.common.prompts import get_verifier_system_prompt_v2


# ============================================================================
# Tokenizer 初始化（全局变量，懒加载）
# ============================================================================

_tokenizer = None

def get_tokenizer():
    """懒加载 Qwen3-VL tokenizer"""
    global _tokenizer
    if _tokenizer is None:
        try:
            from transformers import AutoTokenizer
            print("⏳ 加载 Qwen3-VL tokenizer...")
            _tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen3-VL-2B-Instruct",
                trust_remote_code=True
            )
            print("✅ Tokenizer 加载完成")
        except Exception as e:
            print(f"⚠️  Tokenizer 加载失败: {e}")
            print("   将跳过 token 统计")
            _tokenizer = False  # 标记为加载失败
    return _tokenizer if _tokenizer is not False else None


def count_tokens(text: str, tokenizer=None) -> int:
    """
    计算文本的 token 数量

    Args:
        text: 文本内容
        tokenizer: Qwen3-VL tokenizer（可选）

    Returns:
        token 数量，如果 tokenizer 不可用则返回 0
    """
    if tokenizer is None:
        tokenizer = get_tokenizer()

    if tokenizer is None:
        return 0

    try:
        tokens = tokenizer.encode(text, add_special_tokens=True)
        return len(tokens)
    except Exception:
        return 0


# ============================================================================
# Gemini Bounding Box 坐标转换
# ============================================================================

def transform_gemini_bbox(bbox: List[int], image_width: int, image_height: int) -> List[int]:
    """
    将 Gemini 2.0+ 的 bbox 坐标转换为标准像素坐标

    Gemini 格式: [y_min, x_min, y_max, x_max]，缩放到 [0, 1000]
    标准格式: [x1, y1, x2, y2]，实际像素坐标
    """
    if len(bbox) != 4:
        return bbox

    y_min, x_min, y_max, x_max = bbox
    x1 = int(x_min * image_width / 1000)
    y1 = int(y_min * image_height / 1000)
    x2 = int(x_max * image_width / 1000)
    y2 = int(y_max * image_height / 1000)

    return [x1, y1, x2, y2]


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """获取图片尺寸，返回 (width, height)"""
    try:
        with Image.open(image_path) as img:
            return img.size
    except Exception:
        return (0, 0)


def normalize_events(
    events: List[Dict],
    with_offset: bool = False,
    with_bbox: bool = False,
    model_name: str = None,
    image_path: str = None
) -> List[Dict]:
    """
    规范化事件列表：保留所有事件（包括视觉触发的），可选是否包含定位信息
    """
    normalized = copy.deepcopy(events)

    # 如果需要保留 bbox 且是 Gemini 模型，先进行 bbox 坐标转换
    if with_bbox and model_name and 'gemini' in model_name.lower() and image_path:
        width, height = get_image_dimensions(image_path)
        if width > 0 and height > 0:
            for event in normalized:
                for arg in event.get('arguments', []):
                    vg = arg.get('visual_grounding')
                    if vg and 'bbox' in vg:
                        vg['bbox'] = transform_gemini_bbox(vg['bbox'], width, height)

    for event in normalized:
        # 处理 trigger 的 offset
        trigger = event.get('trigger', {})
        if isinstance(trigger, dict) and not with_offset:
            trigger.pop('offset', None)

        # 处理 arguments
        for arg in event.get('arguments', []):
            if not with_offset:
                arg.pop('offset', None)
            if not with_bbox:
                arg.pop('visual_grounding', None)

    return normalized


# ============================================================================
# V2 Verifier 数据集生成（纯 JSON 输出）
# ============================================================================

def to_swift_chat_v2(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    将单个标注条目转换为 Verifier 训练样本 (V2: 纯 JSON 输出)

    策略：
    - 每个样本生成 4-8 个对话（1 正 + 3-7 负，数量随机）
    - 输出为纯 JSON，无 Analysis

    Args:
        row: 数据库行

    Returns:
        4-8 个 Verifier 训练样本（包含 messages 和 images）
    """
    swift_samples = []

    # 1. 获取文本内容
    abstract = row.get('abstract', '')
    lead_paragraph = row.get('lead_paragraph', '')

    if lead_paragraph:
        text_content = f"{abstract}\n\n{lead_paragraph}"
    else:
        text_content = abstract

    # 2. 获取图片路径
    image_path = row.get('image_path') or row.get('image_paths', '')
    if not image_path:
        return []

    # 3. 解析标注结果
    label_json = row.get('label_ab_and_lede') or row.get('label')
    if not label_json:
        return []

    try:
        annotation = json.loads(label_json)
    except json.JSONDecodeError:
        return []

    events = annotation.get('events', [])
    if not events:
        return []

    # 4. 生成 1 个正样本
    positive_sample = generate_positive_sample_v2(text_content, events)
    swift_samples.append({"messages": positive_sample, "images": [image_path]})

    # 5. 生成 3-7 个负样本
    negative_strategies = [
        'missing_event',
        'missing_argument',
        'wrong_event_type',
        'wrong_argument_role'
    ]

    num_negatives = random.randint(3, 7)
    selected_strategies = random.choices(negative_strategies, k=num_negatives)

    for strategy in selected_strategies:
        negative_sample = None

        if strategy == 'missing_event' and len(events) > 1:
            negative_sample = generate_missing_event_sample_v2(text_content, events)
        elif strategy == 'missing_argument':
            negative_sample = generate_missing_argument_sample_v2(text_content, events)
        elif strategy == 'wrong_event_type':
            negative_sample = generate_wrong_event_type_sample_v2(text_content, events)
        elif strategy == 'wrong_argument_role':
            negative_sample = generate_wrong_argument_role_sample_v2(text_content, events)

        if negative_sample:
            swift_samples.append({"messages": negative_sample, "images": [image_path]})

    return swift_samples


def make_feedback(
    correct: bool,
    missing_events: List[Dict] = None,
    wrong_types: List[Dict] = None,
    missing_arguments: List[Dict] = None,
    wrong_roles: List[Dict] = None
) -> Dict:
    """构建统一的反馈结构（所有字段必须存在）"""
    return {
        "correct": correct,
        "missing_events": missing_events or [],
        "wrong_types": wrong_types or [],
        "missing_arguments": missing_arguments or [],
        "wrong_roles": wrong_roles or []
    }


def generate_positive_sample_v2(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成正样本：所有事件都正确"""
    # deepcopy -> normalize
    events_copy = copy.deepcopy(events)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(normalized_events, ensure_ascii=False)}
</candidate-event-extraction>

Verify this extraction."""

    feedback = make_feedback(correct=True)
    assistant_content = json.dumps(feedback, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt_v2()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_missing_event_sample_v2(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成缺失事件样本：随机删除一个事件"""
    if len(events) < 2:
        return None

    # deepcopy -> 删除随机事件 -> normalize
    events_copy = copy.deepcopy(events)
    removed_idx = random.randint(0, len(events_copy) - 1)
    removed_event = events_copy.pop(removed_idx)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(normalized_events, ensure_ascii=False)}
</candidate-event-extraction>

Verify this extraction."""

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        missing_events=[{
            "event_class": removed_event.get('event_class', ''),
            "event_subtype": removed_event.get('event_subtype', ''),
            "trigger": removed_event.get('trigger', {}).get('text', '')
        }]
    )
    assistant_content = json.dumps(feedback, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt_v2()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_missing_argument_sample_v2(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成缺失论元样本：随机删除某个事件的某个论元"""
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    # deepcopy -> 删除随机论元 -> normalize
    events_copy = copy.deepcopy(events)
    target_idx, target_event_orig = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])

    num_to_remove = min(random.randint(1, 2), len(arguments))
    removed_indices = random.sample(range(len(arguments)), num_to_remove)
    removed_args = [arguments[i] for i in removed_indices]

    events_copy[target_idx]['arguments'] = [
        arg for i, arg in enumerate(arguments) if i not in removed_indices
    ]
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(normalized_events, ensure_ascii=False)}
</candidate-event-extraction>

Verify this extraction."""

    # 构建 JSON 反馈
    event_trigger = target_event_orig.get('trigger', {}).get('text', '')
    feedback = make_feedback(
        correct=False,
        missing_arguments=[
            {
                "event_trigger": event_trigger,
                "role": arg.get('role', ''),
                "entity": arg.get('entity', '')
            }
            for arg in removed_args
        ]
    )
    assistant_content = json.dumps(feedback, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt_v2()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_wrong_event_type_sample_v2(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成错误事件类型样本：随机修改一个事件的类型"""
    # deepcopy -> 修改事件类型 -> normalize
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
    ]

    wrong_type = random.choice([t for t in event_types if t != (original_class, original_subtype)])
    events_copy[target_idx]['event_class'] = wrong_type[0]
    events_copy[target_idx]['event_subtype'] = wrong_type[1]
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(normalized_events, ensure_ascii=False)}
</candidate-event-extraction>

Verify this extraction."""

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        wrong_types=[{
            "trigger": trigger_text,
            "current": f"{wrong_type[0]}:{wrong_type[1]}",
            "correct": f"{original_class}:{original_subtype}"
        }]
    )
    assistant_content = json.dumps(feedback, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt_v2()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_wrong_argument_role_sample_v2(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成错误论元角色样本：随机修改某个事件的某个论元角色"""
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    # deepcopy -> 修改论元角色 -> normalize
    events_copy = copy.deepcopy(events)
    target_idx, _ = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])
    target_arg_idx = random.randint(0, len(arguments) - 1)

    original_role = arguments[target_arg_idx].get('role', '')
    entity = arguments[target_arg_idx].get('entity', '')

    common_roles = ['Agent', 'Patient', 'Victim', 'Place', 'Time', 'Instrument', 'Attacker', 'Target']
    wrong_role = random.choice([r for r in common_roles if r != original_role])

    events_copy[target_idx]['arguments'][target_arg_idx]['role'] = wrong_role
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(normalized_events, ensure_ascii=False)}
</candidate-event-extraction>

Verify this extraction."""

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        wrong_roles=[{
            "entity": entity,
            "current_role": wrong_role,
            "correct_role": original_role
        }]
    )
    assistant_content = json.dumps(feedback, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt_v2()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


# ============================================================================
# 数据库读取函数（供外部复用）
# ============================================================================

def load_samples_from_db(db_path: Path) -> List[Dict[str, Any]]:
    """
    从数据库读取所有已标注样本

    Args:
        db_path: 数据库路径

    Returns:
        已标注样本列表
    """
    import sqlite3

    print("📊 读取所有已标注样本...")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM images WHERE status = 'labeled' ORDER BY id ASC")
    all_samples = [dict(row) for row in cursor.fetchall()]
    conn.close()

    return all_samples


# ============================================================================
# 数据集转换主函数
# ============================================================================

def convert_to_swift_v2(
    db_path: Path,
    out_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    将标注数据转换为 Swift V2 SFT 训练格式

    输出文件: train_v2.jsonl / val_v2.jsonl / test_v2.jsonl

    注意：RL 格式请使用 step06_to_swift_rl.py
    """
    random.seed(seed)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为 1.0"

    print("=" * 80)
    print("📦 数据转换：标注数据 → Swift V2 SFT 训练格式")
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

    # 输出文件 (V2 SFT)
    v2_files = {
        "Train": out_dir / "train_v2.jsonl",
        "Val": out_dir / "val_v2.jsonl",
        "Test": out_dir / "test_v2.jsonl"
    }

    # 删除旧文件
    for file_path in v2_files.values():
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

    total_v2_conversations = 0
    split_v2_counts = {}

    # Token 统计
    tokenizer = get_tokenizer()
    all_token_counts = {
        "system": [],
        "user": [],
        "assistant": [],
        "total": []
    }

    for split_name, samples in splits:
        print(f"📝 处理 {split_name} 数据集...")
        v2_count = 0

        v2_file = v2_files[split_name]

        with open(v2_file, 'w', encoding='utf-8') as f_v2:
            for sample in tqdm(samples, desc=f"  {split_name}", unit="sample", ncols=100):
                swift_samples = to_swift_chat_v2(sample)

                if swift_samples:
                    for swift_sample in swift_samples:
                        if swift_sample and swift_sample.get('messages'):
                            # 写入 V2 SFT 格式
                            f_v2.write(json.dumps(swift_sample, ensure_ascii=False) + '\n')
                            v2_count += 1

                            # 统计 token 数量
                            if tokenizer is not None:
                                messages = swift_sample.get('messages', [])
                                system_tokens = 0
                                user_tokens = 0
                                assistant_tokens = 0

                                for msg in messages:
                                    role = msg.get('role', '')
                                    content = msg.get('content', '')
                                    token_count = count_tokens(content, tokenizer)

                                    if role == 'system':
                                        system_tokens = token_count
                                    elif role == 'user':
                                        user_tokens = token_count
                                    elif role == 'assistant':
                                        assistant_tokens = token_count

                                all_token_counts["system"].append(system_tokens)
                                all_token_counts["user"].append(user_tokens)
                                all_token_counts["assistant"].append(assistant_tokens)
                                all_token_counts["total"].append(system_tokens + user_tokens + assistant_tokens)

        split_v2_counts[split_name] = v2_count
        total_v2_conversations += v2_count

        print(f"   ✅ V2: {v2_file.name}: {v2_count:,} 个对话")
        print()

    # 打印总结
    print("=" * 80)
    print("✅ 转换完成 (V2 SFT)")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始样本: {total_count:,}")
    print(f"   V2 对话数: {total_v2_conversations:,}")
    print(f"   扩充倍率: {total_v2_conversations / total_count:.2f}x")
    print()
    print(f"📂 V2 SFT 输出文件 (messages 含 assistant):")
    for split_name, file_path in v2_files.items():
        print(f"   {file_path.name}: {split_v2_counts[split_name]:,} 个对话")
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
        assistant_stats = calc_stats(all_token_counts["assistant"])
        total_stats = calc_stats(all_token_counts["total"])

        print(f"System Prompt:")
        print(f"   平均: {system_stats['avg']:.1f} tokens")
        print(f"   范围: [{system_stats['min']}, {system_stats['max']}]")
        print()
        print(f"User Message (含图片、文本、候选抽取):")
        print(f"   平均: {user_stats['avg']:.1f} tokens")
        print(f"   中位数: {user_stats['median']} tokens")
        print(f"   范围: [{user_stats['min']}, {user_stats['max']}]")
        print()
        print(f"Assistant Response (JSON 反馈):")
        print(f"   平均: {assistant_stats['avg']:.1f} tokens")
        print(f"   中位数: {assistant_stats['median']} tokens")
        print(f"   范围: [{assistant_stats['min']}, {assistant_stats['max']}]")
        print()
        print(f"Total (System + User + Assistant):")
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

    print("💡 提示: RL 格式请运行 step06_to_swift_rl.py")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='将标注数据转换为 Swift V2 SFT 训练格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.nytimes.step06_to_swift_v2 \\
      --index-db /path/to/label/index.db \\
      --out-dir /path/to/swift_data

输出格式 (V2 SFT):
  {"messages": [system, user, assistant], "images": [...]}

输出文件: train_v2.jsonl / val_v2.jsonl / test_v2.jsonl

注意: RL 格式请使用 step06_to_swift_rl.py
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
        convert_to_swift_v2(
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
