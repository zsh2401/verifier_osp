#!/usr/bin/env python3
"""
生成 Generator V1 训练数据集

从 ORM 数据库读取标注数据，生成 Generator 训练格式（完整事件抽取，无扰动）
输出到 train_v1.jsonl / val_v1.jsonl / test_v1.jsonl

与 step06_to_swift.py 的区别：
- step06_to_swift.py: 生成 Verifier 数据（1正+3负样本，带扰动）
- generate_v1_dataset.py: 生成 Generator 数据（纯净完整抽取，无扰动）

用法:
    python -m src.dataset_factory.nytimes.generate_v1_dataset \
        --index-db nytimes.db \
        --in-table mml_labeled
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import argparse
import sys
import random
from tqdm import tqdm

from .db import get_engine, get_session, create_mml_table_class, RawArticle
from src.common.prompts import get_labeling_system_prompt
from src.common.question4generator import build_question


def to_generator_sample(row: Dict[str, Any], media_dir: Path) -> Dict[str, Any]:
    """
    将单个标注条目转换为 Generator 训练样本（纯净完整抽取）

    Generator 任务：给定图片+文本，输出完整的事件抽取结果
    - 输入：<image> + abstract + lede
    - 输出：{"events": [...]}（完整的 GT，无扰动）

    Args:
        row: 包含 article_id, image_path, label, model, abstract, lead_paragraph 的字典
        media_dir: 图片目录

    Returns:
        Generator 训练样本 {"messages": [...], "images": [...]}
        如果数据无效则返回 None
    """
    # 1. 获取文本内容
    abstract = row.get('abstract', '')
    lead_paragraph = row.get('lead_paragraph', '')

    # 使用统一的 question 构建函数
    text_content = build_question(abstract, lead_paragraph if lead_paragraph else None)

    # 2. 获取图片路径
    image_path = row.get('image_path', '')
    if not image_path:
        return None

    # 构建完整图片路径
    if image_path.startswith('http'):
        relative_path = image_path.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
    else:
        relative_path = image_path
    full_image_path = str(media_dir / relative_path)

    # 3. 解析标注结果（Ground Truth）
    label_json = row.get('label')
    if not label_json:
        return None

    try:
        annotation = json.loads(label_json)
    except json.JSONDecodeError:
        return None

    # 4. 构建训练样本
    user_content = f"<image>\n\n{text_content}"
    assistant_content = json.dumps(annotation, ensure_ascii=False)

    # 判断是否使用了 lede
    used_lede = lead_paragraph is not None and lead_paragraph.strip() != ''

    return {
        "messages": [
            {"role": "system", "content": get_labeling_system_prompt(with_schema_definition=False, with_lede_schema=used_lede)},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ],
        "images": [full_image_path]
    }


def generate_dataset(
    db_path: Path,
    in_table: str,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    生成 Generator V1 数据集

    工作流程：
    1. 读取所有 task_status='labeled' 的样本
    2. 随机打乱样本顺序
    3. 按比例划分 train/val/test (默认 8:1:1)
    4. 对每个样本生成 1 个纯净的完整抽取样本（无扰动）
    5. 分别保存到 train_v1.jsonl / val_v1.jsonl / test_v1.jsonl

    Args:
        db_path: 数据库路径
        in_table: 输入表名（mml_* 表）
        seed: 随机种子
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    # 设置随机种子
    random.seed(seed)

    # 验证比例
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为 1.0"

    print("=" * 80)
    print("📦 生成 Generator V1 数据集（纯净完整抽取）")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📂 输入表: {in_table}")
    print(f"📊 数据集划分: Train={train_ratio:.1%} / Val={val_ratio:.1%} / Test={test_ratio:.1%}")
    print(f"🎲 随机种子: {seed}")
    print()

    # 图片目录
    media_dir = db_path.parent / 'media'

    # 输出目录（与数据库同级）
    out_dir = db_path.parent

    # 获取会话
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    InTableClass = create_mml_table_class(in_table)

    # 读取所有 task_status='labeled' 的记录
    print("📊 读取已标注样本...")
    labeled_records = session.query(InTableClass).filter(
        InTableClass.task_status == 'labeled'
    ).all()

    if len(labeled_records) == 0:
        print("⚠️  未找到已标注样本（task_status='labeled'）")
        print("   请先运行 step06_label.py 进行标注")
        session.close()
        return

    print(f"✅ 找到 {len(labeled_records):,} 个已标注样本")
    print()

    # 构建样本列表（包含 article 信息）
    print("🔄 加载文章信息...")
    all_samples = []
    for record in tqdm(labeled_records, desc="加载中"):
        article = session.query(RawArticle).filter(
            RawArticle._id == record.article_id
        ).first()

        if not article:
            continue

        all_samples.append({
            'article_id': record.article_id,
            'image_path': record.image_path,
            'label': record.label,
            'model': record.model,
            'abstract': article.abstract,
            'lead_paragraph': article.lead_paragraph,
        })

    session.close()

    total_count = len(all_samples)
    print(f"✅ 加载了 {total_count:,} 个样本")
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

    # 准备输出文件
    train_file = out_dir / "train_v1.jsonl"
    val_file = out_dir / "val_v1.jsonl"
    test_file = out_dir / "test_v1.jsonl"

    # 删除旧文件
    for file_path in [train_file, val_file, test_file]:
        if file_path.exists():
            print(f"   🗑️  删除旧文件: {file_path.name}")
            file_path.unlink()

    # 转换并保存数据
    print()
    print("🔄 开始转换...")
    print()

    splits = [
        ("Train", train_samples, train_file),
        ("Val", val_samples, val_file),
        ("Test", test_samples, test_file)
    ]

    total_conversations = 0
    split_conv_counts = {}

    for split_name, samples, output_file in splits:
        print(f"📝 处理 {split_name} 数据集...")
        conv_count = 0

        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in tqdm(samples, desc=f"  {split_name}", unit="sample", ncols=100):
                # 生成训练样本（每个样本生成 1 个纯净样本）
                training_sample = to_generator_sample(sample, media_dir)

                # 保存到文件
                if training_sample and training_sample.get('messages'):
                    f.write(json.dumps(training_sample, ensure_ascii=False) + '\n')
                    conv_count += 1

        split_conv_counts[split_name] = conv_count
        total_conversations += conv_count
        print(f"   ✅ {output_file.name}: {conv_count:,} 个对话")
        print()

    # 打印总结
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始样本: {total_count:,}")
    print(f"   生成对话: {total_conversations:,}")
    print(f"   扩充倍率: 1.0x（每个样本生成 1 个纯净样本）")
    print()
    print(f"📂 输出文件:")
    print(f"   {train_file}: {split_conv_counts['Train']:,} 个对话 ({len(train_samples):,} 样本)")
    print(f"   {val_file}: {split_conv_counts['Val']:,} 个对话 ({len(val_samples):,} 样本)")
    print(f"   {test_file}: {split_conv_counts['Test']:,} 个对话 ({len(test_samples):,} 样本)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成 Generator V1 训练数据集（纯净完整抽取）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.nytimes.generate_v1_dataset \\
      --index-db nytimes.db \\
      --in-table mml_labeled

输入: ORM 数据库 + mml_* 表（task_status='labeled'）
输出: train_v1.jsonl / val_v1.jsonl / test_v1.jsonl（与数据库同级目录）

数据集类型对比:
  - step06_to_swift.py: Verifier 数据（1正+3负样本，带扰动）
  - generate_v1_dataset.py: Generator 数据（纯净完整抽取，无扰动）

输出格式 (JSONL):
  {"messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "<image>\\n\\nabstract\\n\\nlede"},
    {"role": "assistant", "content": "{\\"events\\": [...]}"}
  ], "images": ["path/to/image.jpg"]}
        """
    )

    parser.add_argument(
        '--index-db',
        type=str,
        required=True,
        help='数据库路径'
    )
    parser.add_argument(
        '--in-table',
        type=str,
        required=True,
        help='输入表名（如 mml_labeled）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子（默认 42）'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='训练集比例（默认 0.8）'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='验证集比例（默认 0.1）'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='测试集比例（默认 0.1）'
    )

    args = parser.parse_args()

    # 解析路径
    db_path = Path(args.index_db)

    # 检查输入
    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    if not args.in_table.startswith('mml_'):
        print(f"❌ 错误: 输入表名必须以 'mml_' 开头: {args.in_table}")
        sys.exit(1)

    # 验证比例
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"❌ 错误: 比例之和必须为 1.0，当前为 {args.train_ratio + args.val_ratio + args.test_ratio}")
        sys.exit(1)

    # 执行生成
    try:
        generate_dataset(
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
