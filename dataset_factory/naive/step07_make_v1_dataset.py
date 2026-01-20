#!/usr/bin/env python3
"""
生成 V1 格式数据集（XML 输出）

从 feedback_samples 表读取数据，将 VerifierFeedbackV2 JSON 转换为 V1 XML 格式。
与 step07_make_v2_dataset.py 的区别：
- 使用 VERIFIER_SYSTEM_PROMPT_V1（XML 格式输出）
- 将 JSON 格式的 gold 转换为 XML 格式

使用方法:
    python -m src.dataset_factory.naive.step07_make_v1_dataset \
        --index-db .cache/NAIVE/index.db \
        --in-table feedback_samples
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import argparse
import sys
import random
from tqdm import tqdm
from PIL import Image

from src.dataset_factory.naive.db import (
    get_session,
    RawArticle,
    create_mml_table_class,
    create_feedback_sample_table_class
)
from src.common.system_prompts import VERIFIER_SYSTEM_PROMPT_V1
from src.common.question4generator import build_question
from src.common.question4verifier import build_verifier_question


# 图片验证缓存
_image_validation_cache: Dict[str, bool] = {}


def validate_image(image_path: str) -> bool:
    """验证图片是否有效（带缓存）"""
    if not image_path:
        return False

    # 检查缓存
    if image_path in _image_validation_cache:
        return _image_validation_cache[image_path]

    try:
        path = Path(image_path)
        if not path.exists():
            _image_validation_cache[image_path] = False
            return False
        with Image.open(path) as img:
            img.verify()
        # 再次打开确保可以读取
        with Image.open(path) as img:
            img.load()
        _image_validation_cache[image_path] = True
        return True
    except Exception:
        _image_validation_cache[image_path] = False
        return False


def get_article(session, article_id: str) -> Dict:
    """从数据库获取文章信息"""
    article = session.query(RawArticle).filter(RawArticle._id == article_id).first()
    if not article:
        return {'abstract': '', 'lead_paragraph': ''}
    return {
        'abstract': article.abstract or '',
        'lead_paragraph': article.lead_paragraph or ''
    }


def get_image_path_from_truth(session, truth_table: str, truth_id: int) -> str:
    """从 truth_table 获取图片路径"""
    MMLabelClass = create_mml_table_class(truth_table)
    label_row = session.query(MMLabelClass).filter(MMLabelClass.id == truth_id).first()
    if label_row and label_row.image_path:
        return label_row.image_path
    return ''


def convert_json_to_xml(gold_json: str) -> str:
    """
    将 VerifierFeedbackV2 JSON 转换为 V1 XML 格式

    输入 JSON 格式:
    {
        "correct": true/false,
        "missing_events": [{"event_class": "...", "event_subtype": "...", "trigger": "..."}],
        "wrong_types": [{"trigger": "...", "current": "...", "correct": "..."}],
        "missing_arguments": [{"event_trigger": "...", "role": "...", "entity": "..."}],
        "wrong_roles": [{"entity": "...", "current_role": "...", "correct_role": "..."}]
    }

    输出 XML 格式:
    <Analysis>
    [分析文本]
    </Analysis>

    <Feedback>
    [反馈文本]
    </Feedback>
    """
    feedback = json.loads(gold_json)

    # 构建 Analysis
    analysis_parts = []
    if feedback.get('correct'):
        analysis_parts.append("I have checked the candidate extraction against the text and image.")
        analysis_parts.append("- All event types match the scene")
        analysis_parts.append("- All arguments are correctly identified")
        analysis_parts.append("- No significant information is missing")
    else:
        analysis_parts.append("I have checked the candidate extraction and found issues:")

        # 根据错误类型添加分析
        missing_events = feedback.get('missing_events', [])
        wrong_types = feedback.get('wrong_types', [])
        missing_arguments = feedback.get('missing_arguments', [])
        wrong_roles = feedback.get('wrong_roles', [])

        if missing_events:
            analysis_parts.append(f"- Found {len(missing_events)} missing event(s)")
        if wrong_types:
            analysis_parts.append(f"- Found {len(wrong_types)} event(s) with wrong type classification")
        if missing_arguments:
            analysis_parts.append(f"- Found {len(missing_arguments)} missing argument(s)")
        if wrong_roles:
            analysis_parts.append(f"- Found {len(wrong_roles)} argument(s) with wrong role assignment")

    # 构建 Feedback
    if feedback.get('correct'):
        feedback_text = "Correct."
    else:
        feedback_parts = []

        # 处理缺失事件
        for me in feedback.get('missing_events', []):
            event_type = f"{me['event_class']}:{me['event_subtype']}"
            trigger = me.get('trigger', 'unknown')
            feedback_parts.append(f"You missed an event: {event_type} (trigger: \"{trigger}\"). Please add it to the extraction.")

        # 处理错误事件类型
        for wt in feedback.get('wrong_types', []):
            trigger = wt.get('trigger', 'unknown')
            current = wt.get('current', 'unknown')
            correct = wt.get('correct', 'unknown')
            feedback_parts.append(f"One event is misclassified as {current}, but it should be {correct} based on the context.")

        # 处理缺失论元
        for ma in feedback.get('missing_arguments', []):
            event_trigger = ma.get('event_trigger', 'unknown')
            role = ma.get('role', 'unknown')
            entity = ma.get('entity', 'unknown')
            feedback_parts.append(f"For the event (trigger: \"{event_trigger}\"), you missed the following argument: {role}: \"{entity}\". Please add it to the extraction.")

        # 处理错误论元角色
        for wr in feedback.get('wrong_roles', []):
            entity = wr.get('entity', 'unknown')
            current_role = wr.get('current_role', 'unknown')
            correct_role = wr.get('correct_role', 'unknown')
            feedback_parts.append(f"The role for \"{entity}\" is incorrect. It should be \"{correct_role}\" instead of \"{current_role}\" based on the context.")

        feedback_text = " ".join(feedback_parts) if feedback_parts else "Issues found but no specific feedback available."

    return f"""<Analysis>
{chr(10).join(analysis_parts)}
</Analysis>

<Feedback>
{feedback_text}
</Feedback>"""


def convert_to_sft_v1(sample_row, article: Dict, image_path: str) -> Dict:
    """转换为 V1 SFT 格式（XML 输出）"""
    abstract = article.get('abstract', '')
    lede = article.get('lead_paragraph', '')
    text = build_question(abstract, lede if lede else None)

    events = json.loads(sample_row.input)
    user_content = build_verifier_question(text, events, normalize=False)

    # 转换 gold 为 XML 格式
    xml_gold = convert_json_to_xml(sample_row.gold)

    return {
        "messages": [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT_V1},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": xml_gold}
        ],
        "images": [image_path] if image_path else []
    }


def make_v1_dataset(
    db_path: Path,
    in_table: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    生成 V1 格式数据集（XML 输出）

    输出文件（与 index.db 同级目录）:
    - v1_train.jsonl: 训练集
    - v1_val.jsonl: 验证集
    - v1_test.jsonl: 测试集
    """
    random.seed(seed)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    print("=" * 80)
    print("📦 生成 V1 格式数据集（XML 输出）")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📊 输入表: {in_table}")
    print(f"🎲 随机种子: {seed}")
    print()

    out_dir = db_path.parent

    # 读取数据
    session = get_session(str(db_path))
    FeedbackSampleClass = create_feedback_sample_table_class(in_table)
    all_samples = session.query(FeedbackSampleClass).all()

    total = len(all_samples)
    if total == 0:
        print("⚠️  未找到样本")
        session.close()
        return

    print(f"✅ 找到 {total:,} 个样本")
    print()

    # 按 truth_id 分组（确保同一条目的正负样本在同一集合）
    print("📦 按 truth_id 分组...")
    truth_id_to_samples = {}
    for sample in all_samples:
        key = (sample.truth_table, sample.truth_id)
        if key not in truth_id_to_samples:
            truth_id_to_samples[key] = []
        truth_id_to_samples[key].append(sample)

    unique_entries = list(truth_id_to_samples.keys())
    print(f"   唯一条目数: {len(unique_entries):,}")
    print(f"   平均样本/条目: {total / len(unique_entries):.1f}")
    print()

    # 随机打乱条目（不是样本）
    print("🔀 随机打乱条目...")
    random.shuffle(unique_entries)
    print("✅ 完成")
    print()

    # 按条目划分数据集
    print("✂️  划分数据集（按条目）...")
    n_entries = len(unique_entries)
    train_end = int(n_entries * train_ratio)
    val_end = train_end + int(n_entries * val_ratio)

    train_entries = unique_entries[:train_end]
    val_entries = unique_entries[train_end:val_end]
    test_entries = unique_entries[val_end:]

    # 展开为样本列表
    train_samples = [s for key in train_entries for s in truth_id_to_samples[key]]
    val_samples = [s for key in val_entries for s in truth_id_to_samples[key]]
    test_samples = [s for key in test_entries for s in truth_id_to_samples[key]]

    print(f"   Train: {len(train_samples):,} 样本 / {len(train_entries):,} 条目 ({train_ratio:.0%})")
    print(f"   Val:   {len(val_samples):,} 样本 / {len(val_entries):,} 条目 ({val_ratio:.0%})")
    print(f"   Test:  {len(test_samples):,} 样本 / {len(test_entries):,} 条目 ({test_ratio:.0%})")
    print()

    # 转换并输出
    print("🔄 开始转换...")
    print()

    splits = [
        ("v1_train", train_samples),
        ("v1_val", val_samples),
        ("v1_test", test_samples)
    ]

    total_written = {"v1_train": 0, "v1_val": 0, "v1_test": 0}
    total_skipped = {"v1_train": 0, "v1_val": 0, "v1_test": 0}

    for split_name, samples in splits:
        out_file = out_dir / f"{split_name}.jsonl"
        print(f"📝 生成 {split_name}.jsonl...")

        with open(out_file, 'w', encoding='utf-8') as f:
            for sample in tqdm(samples, desc=f"  {split_name}", unit="sample", ncols=100):
                article = get_article(session, sample.article_id)
                image_path = get_image_path_from_truth(session, sample.truth_table, sample.truth_id)

                # 验证图片
                if image_path and not validate_image(image_path):
                    total_skipped[split_name] += 1
                    continue

                sft_sample = convert_to_sft_v1(sample, article, image_path)
                f.write(json.dumps(sft_sample, ensure_ascii=False) + '\n')
                total_written[split_name] += 1

        print(f"✅ 完成 (写入: {total_written[split_name]:,}, 跳过损坏图片: {total_skipped[split_name]:,})")
        print()

    session.close()

    # 打印统计
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   总样本数: {total:,}")
    print(f"   跳过损坏图片: {sum(total_skipped.values()):,}")
    print()
    print(f"📂 输出文件 (位于 {out_dir}):")
    print(f"   v1_train.jsonl: {total_written['v1_train']:,}")
    print(f"   v1_val.jsonl:   {total_written['v1_val']:,}")
    print(f"   v1_test.jsonl:  {total_written['v1_test']:,}")
    print()
    print("💡 提示: 这些数据集使用 VERIFIER_SYSTEM_PROMPT_V1 (XML 格式输出)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成 V1 格式数据集（XML 输出）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.naive.step07_make_v1_dataset \\
      --index-db .cache/NAIVE/index.db \\
      --in-table feedback_samples

输出文件（与 index.db 同级目录）:
  - v1_train.jsonl: 训练集（XML 格式输出）
  - v1_val.jsonl: 验证集
  - v1_test.jsonl: 测试集

与 V2 的区别:
  - V1 使用 XML 格式输出 (<Analysis> + <Feedback>)
  - V2 使用纯 JSON 格式输出 (VerifierFeedbackV2)
        """
    )

    parser.add_argument('--index-db', type=str, required=True, help='数据库路径')
    parser.add_argument('--in-table', type=str, required=True, help='输入表名')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='训练集比例（默认 0.8）')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='验证集比例（默认 0.1）')
    parser.add_argument('--test-ratio', type=float, default=0.1, help='测试集比例（默认 0.1）')

    args = parser.parse_args()

    db_path = Path(args.index_db)

    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"❌ 错误: 比例之和必须为 1.0")
        sys.exit(1)

    try:
        make_v1_dataset(
            db_path,
            args.in_table,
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
