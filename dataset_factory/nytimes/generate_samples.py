#!/usr/bin/env python3
"""
生成 FeedbackSample 数据集

从标注数据库生成正负样本，用于验证器训练。
每个样本包含：
- id: 样本唯一标识
- article_id: 文章 ID
- truth_id: 连接到 in-label-table 的标注 ID
- input: 正样本或经过扰动的 event list (JSON 字符串)
- gold: 对应的标准输出 (JSON 字符串，VerifierFeedbackV2 格式)

使用方法:
    python -m src.dataset_factory.nytimes.generate_samples \
        --index-db /path/to/index.db \
        --in-label-table mml_jumbo_even_picked_washed_labeled \
        --out-table feedback_samples
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import argparse
import sys
import random
import copy
from tqdm import tqdm

from sqlalchemy import Column, String, Text, Integer, ForeignKey
from sqlalchemy.orm import Session

from src.dataset_factory.nytimes.db import (
    Base,
    get_engine,
    get_session,
    create_mml_table_class,
    create_feedback_sample_table_class
)


# ============================================================================
# 工具函数（从 step06_to_swift_v2.py 迁移）
# ============================================================================

def normalize_events(
    events: List[Dict],
    with_offset: bool = False,
    with_bbox: bool = False
) -> List[Dict]:
    """
    规范化事件列表：保留所有事件（包括视觉触发的），可选是否包含定位信息

    Args:
        events: 事件列表
        with_offset: 是否保留 offset 信息
        with_bbox: 是否保留 visual_grounding 信息

    Returns:
        规范化后的事件列表
    """
    normalized = copy.deepcopy(events)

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


def make_feedback(
    correct: bool,
    missing_events: List[Dict] = None,
    wrong_types: List[Dict] = None,
    missing_arguments: List[Dict] = None,
    wrong_roles: List[Dict] = None
) -> Dict:
    """
    构建统一的反馈结构（所有字段必须存在）

    Args:
        correct: 是否正确
        missing_events: 缺失的事件列表
        wrong_types: 错误的事件类型列表
        missing_arguments: 缺失的论元列表
        wrong_roles: 错误的论元角色列表

    Returns:
        VerifierFeedbackV2 格式的字典
    """
    return {
        "correct": correct,
        "missing_events": missing_events or [],
        "wrong_types": wrong_types or [],
        "missing_arguments": missing_arguments or [],
        "wrong_roles": wrong_roles or []
    }


# ============================================================================
# 扰动策略（照抄 step06_to_swift_v2.py 的逻辑）
# ============================================================================

def generate_positive_sample(events: List[Dict]) -> tuple[str, str]:
    """
    生成正样本：所有事件都正确

    Returns:
        (input_json, gold_json) 元组
    """
    # deepcopy -> normalize
    events_copy = copy.deepcopy(events)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    input_json = json.dumps(normalized_events, ensure_ascii=False)

    feedback = make_feedback(correct=True)
    gold_json = json.dumps(feedback, ensure_ascii=False)

    return input_json, gold_json


def generate_missing_event_sample(events: List[Dict]) -> Optional[tuple[str, str]]:
    """
    生成缺失事件样本：随机删除一个事件

    Returns:
        (input_json, gold_json) 元组，如果无法生成则返回 None
    """
    if len(events) < 2:
        return None

    # deepcopy -> 删除随机事件 -> normalize
    events_copy = copy.deepcopy(events)
    removed_idx = random.randint(0, len(events_copy) - 1)
    removed_event = events_copy.pop(removed_idx)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    input_json = json.dumps(normalized_events, ensure_ascii=False)

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        missing_events=[{
            "event_class": removed_event.get('event_class', ''),
            "event_subtype": removed_event.get('event_subtype', ''),
            "trigger": removed_event.get('trigger', {}).get('text', '')
        }]
    )
    gold_json = json.dumps(feedback, ensure_ascii=False)

    return input_json, gold_json


def generate_missing_argument_sample(events: List[Dict]) -> Optional[tuple[str, str]]:
    """
    生成缺失论元样本：随机删除某个事件的某个论元

    Returns:
        (input_json, gold_json) 元组，如果无法生成则返回 None
    """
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

    input_json = json.dumps(normalized_events, ensure_ascii=False)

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
    gold_json = json.dumps(feedback, ensure_ascii=False)

    return input_json, gold_json


def generate_wrong_event_type_sample(events: List[Dict]) -> tuple[str, str]:
    """
    生成错误事件类型样本：随机修改一个事件的类型

    Returns:
        (input_json, gold_json) 元组
    """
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

    input_json = json.dumps(normalized_events, ensure_ascii=False)

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        wrong_types=[{
            "trigger": trigger_text,
            "current": f"{wrong_type[0]}:{wrong_type[1]}",
            "correct": f"{original_class}:{original_subtype}"
        }]
    )
    gold_json = json.dumps(feedback, ensure_ascii=False)

    return input_json, gold_json


def generate_wrong_argument_role_sample(events: List[Dict]) -> Optional[tuple[str, str]]:
    """
    生成错误论元角色样本：随机修改某个事件的某个论元角色

    Returns:
        (input_json, gold_json) 元组，如果无法生成则返回 None
    """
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

    input_json = json.dumps(normalized_events, ensure_ascii=False)

    # 构建 JSON 反馈
    feedback = make_feedback(
        correct=False,
        wrong_roles=[{
            "entity": entity,
            "current_role": wrong_role,
            "correct_role": original_role
        }]
    )
    gold_json = json.dumps(feedback, ensure_ascii=False)

    return input_json, gold_json


# ============================================================================
# 样本生成主函数
# ============================================================================

def generate_samples_from_label(
    label_row,
    truth_table: str,
    FeedbackSampleClass
) -> List:
    """
    从单个标注条目生成 FeedbackSample 列表

    策略：
    - 每个样本生成 4-8 个样本（1 正 + 3-7 负，数量随机）

    Args:
        label_row: MMLLabel ORM 对象
        truth_table: 来源表名
        FeedbackSampleClass: FeedbackSample ORM 类

    Returns:
        FeedbackSample ORM 对象列表
    """
    samples = []

    # 获取基本信息
    truth_id = label_row.id
    article_id = label_row.article_id

    # 解析标注结果
    label_json = label_row.label
    if not label_json:
        return []

    try:
        annotation = json.loads(label_json)
    except json.JSONDecodeError:
        return []

    events = annotation.get('events', [])
    if not events:
        return []

    # 1. 生成 1 个正样本
    input_json, gold_json = generate_positive_sample(events)
    samples.append(FeedbackSampleClass(
        article_id=article_id,
        truth_table=truth_table,
        truth_id=truth_id,
        input=input_json,
        gold=gold_json
    ))

    # 2. 生成 3-7 个负样本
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
            result = generate_missing_event_sample(events)
        elif strategy == 'missing_argument':
            result = generate_missing_argument_sample(events)
        elif strategy == 'wrong_event_type':
            result = generate_wrong_event_type_sample(events)
        elif strategy == 'wrong_argument_role':
            result = generate_wrong_argument_role_sample(events)

        if result:
            input_json, gold_json = result
            samples.append(FeedbackSampleClass(
                article_id=article_id,
                truth_table=truth_table,
                truth_id=truth_id,
                input=input_json,
                gold=gold_json
            ))

    return samples


# ============================================================================
# 主函数
# ============================================================================

def generate_samples(
    db_path: Path,
    in_label_table: str,
    out_table: str,
    seed: int = 42
) -> None:
    """
    生成 FeedbackSample 数据集

    Args:
        db_path: 数据库路径
        in_label_table: 输入标注表名（如 mml_jumbo_even_picked_washed_labeled）
        out_table: 输出样本表名
        seed: 随机种子
    """
    random.seed(seed)

    print("=" * 80)
    print("📦 生成 FeedbackSample 数据集")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📊 输入表: {in_label_table}")
    print(f"📊 输出表: {out_table}")
    print(f"🎲 随机种子: {seed}")
    print()

    # 创建数据库引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建输入表的 ORM 类
    if not in_label_table.startswith('mml_'):
        print(f"❌ 错误: 输入表名必须以 'mml_' 开头: {in_label_table}")
        sys.exit(1)

    MMLabelClass = create_mml_table_class(in_label_table)

    # 动态创建输出表的 ORM 类
    FeedbackSampleClass = create_feedback_sample_table_class(out_table)

    # 创建输出表
    print(f"📝 创建输出表: {out_table}")
    Base.metadata.create_all(engine, tables=[FeedbackSampleClass.__table__])
    print("✅ 完成")
    print()

    # 读取所有已标注样本
    print("📊 读取已标注样本...")
    all_labels = session.query(MMLabelClass).filter(
        MMLabelClass.task_status == 'labeled'
    ).order_by(MMLabelClass.id).all()
    total_count = len(all_labels)

    if total_count == 0:
        print("⚠️  未找到已标注样本（task_status='labeled'）")
        session.close()
        return

    print(f"✅ 找到 {total_count:,} 个已标注样本")
    print()

    # 生成样本
    print("🔄 开始生成样本...")
    print()

    all_samples = []
    for label_row in tqdm(all_labels, desc="  生成样本", unit="row", ncols=100):
        samples = generate_samples_from_label(label_row, in_label_table, FeedbackSampleClass)
        all_samples.extend(samples)

    print()
    print(f"✅ 生成 {len(all_samples):,} 个样本")
    print()

    # 批量插入数据库
    print(f"💾 插入数据到表: {out_table}")
    session.bulk_save_objects(all_samples)
    session.commit()
    print("✅ 完成")
    print()

    # 统计信息
    total_samples = session.query(FeedbackSampleClass).count()

    # 统计正负样本数量
    positive_count = 0
    negative_count = 0
    for sample in session.query(FeedbackSampleClass).all():
        try:
            gold_dict = json.loads(sample.gold)
            if gold_dict.get('correct'):
                positive_count += 1
            else:
                negative_count += 1
        except:
            pass

    session.close()

    # 打印总结
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始标注: {total_count:,}")
    print(f"   生成样本: {total_samples:,}")
    print(f"   扩充倍率: {total_samples / total_count:.2f}x")
    print()
    print(f"   正样本: {positive_count:,} ({positive_count / total_samples * 100:.1f}%)")
    print(f"   负样本: {negative_count:,} ({negative_count / total_samples * 100:.1f}%)")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='生成 FeedbackSample 数据集',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.nytimes.generate_samples \\
      --index-db /path/to/index.db \\
      --in-label-table mml_jumbo_even_picked_washed_labeled \\
      --out-table feedback_samples

输出表结构:
  - id: 样本唯一标识 (自增)
  - article_id: 文章 ID (外键到 raw._id)
  - truth_table: 来源表名 (如 mml_jumbo_even_picked_washed_labeled)
  - truth_id: 连接到 truth_table 的标注 ID
  - input: 正样本或经过扰动的 event list (JSON 字符串)
  - gold: 对应的标准输出 (JSON 字符串，VerifierFeedbackV2 格式)

注意:
  - 输入表名必须以 'mml_' 开头（如 mml_jumbo_even_picked_washed_labeled）
  - 只处理 task_status='labeled' 的记录
        """
    )

    parser.add_argument('--index-db', type=str, required=True, help='数据库路径')
    parser.add_argument('--in-label-table', type=str, required=True,
                       help='输入标注表名（必须以 mml_ 开头）')
    parser.add_argument('--out-table', type=str, required=True, help='输出样本表名')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')

    args = parser.parse_args()

    db_path = Path(args.index_db)

    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    try:
        generate_samples(
            db_path,
            args.in_label_table,
            args.out_table,
            seed=args.seed
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
