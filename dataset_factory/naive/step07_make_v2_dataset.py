#!/usr/bin/env python3
"""
生成带完整提示词的纯 JSON 数据集 (V2)

从 feedback_samples 表读取数据，生成使用完整 V2 系统提示词的训练数据集。
与 step07_make_mixed_dataset.py 的区别：
- 使用完整的 VERIFIER_SYSTEM_PROMPT_V2（而非极简的 [VERIFY_MODE]）
- 适用于需要完整上下文的训练场景

使用方法:
    python -m src.dataset_factory.naive.step07_make_pure_json \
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
import io

from src.dataset_factory.naive.db import (
    get_session,
    RawArticle,
    create_mml_table_class,
    create_feedback_sample_table_class
)
from src.common.system_prompts import VERIFIER_SYSTEM_PROMPT_V2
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


def convert_to_sft_v2(sample_row, article: Dict, image_path: str) -> Dict:
    """转换为 V2 SFT 格式（完整系统提示词）"""
    abstract = article.get('abstract', '')
    lede = article.get('lead_paragraph', '')
    text = build_question(abstract, lede if lede else None)

    events = json.loads(sample_row.input)
    user_content = build_verifier_question(text, events, normalize=False)
    assistant_content = sample_row.gold

    return {
        "messages": [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ],
        "images": [image_path] if image_path else []
    }


def make_pure_json_dataset(
    db_path: Path,
    in_table: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    生成带完整提示词的纯 JSON 数据集 (V2)

    输出文件（与 index.db 同级目录）:
    - v2_train.jsonl: 训练集
    - v2_val.jsonl: 验证集
    - v2_test.jsonl: 测试集
    """
    random.seed(seed)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    print("=" * 80)
    print("📦 生成纯 JSON 数据集（V2 完整提示词）")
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
        ("v2_train", train_samples),
        ("v2_val", val_samples),
        ("v2_test", test_samples)
    ]

    total_written = {"v2_train": 0, "v2_val": 0, "v2_test": 0}
    total_skipped = {"v2_train": 0, "v2_val": 0, "v2_test": 0}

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

                sft_sample = convert_to_sft_v2(sample, article, image_path)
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
    print(f"   v2_train.jsonl: {total_written['v2_train']:,}")
    print(f"   v2_val.jsonl:   {total_written['v2_val']:,}")
    print(f"   v2_test.jsonl:  {total_written['v2_test']:,}")
    print()
    print("💡 提示: 这些数据集使用完整的 VERIFIER_SYSTEM_PROMPT_V2")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成带完整提示词的纯 JSON 数据集 (V2)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.naive.step07_make_pure_json \\
      --index-db .cache/NAIVE/index.db \\
      --in-table feedback_samples

输出文件（与 index.db 同级目录）:
  - v2_train.jsonl: 训练集（含完整系统提示词）
  - v2_val.jsonl: 验证集
  - v2_test.jsonl: 测试集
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
        make_pure_json_dataset(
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
