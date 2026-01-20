#!/usr/bin/env python3
"""
生成渐进式 System Prompt 数据集 (V4)

基于 V2 数据集，通过三阶段训练逐步从完整 system prompt 过渡到特殊 token：
- Stage 1 (v4_stage1_full.jsonl): 10% 数据，100% 完整 system prompt
- Stage 2 (v4_stage2_mixed.jsonl): 50% 数据，50% 完整 + 50% 特殊 token
- Stage 3 (v4_stage3_special.jsonl): 30% 数据，10% 完整 + 90% 特殊 token
- Test (v4_test.jsonl): 10% 数据，100% 特殊 token

使用方法:
    python -m src.dataset_factory.naive.step07_make_v4_dataset \
        --index-db .cache/NAIVE/index.db \
        --in-table feedback_samples
"""

from pathlib import Path
from typing import List, Dict, Tuple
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
from src.common.system_prompts import (
    VERIFIER_SYSTEM_PROMPT_V2,
    get_verifier_system_prompt_v4,
)
from src.common.question4generator import build_question
from src.common.question4verifier import build_verifier_question


# ============================================================================
# 配置
# ============================================================================

# 阶段配置: (数据比例, 完整prompt比例, 特殊token比例)
STAGE_CONFIG = {
    "stage1": (0.10, 1.0, 0.0),   # 10% 数据, 100% 完整
    "stage2": (0.50, 0.5, 0.5),   # 50% 数据, 50% 完整 + 50% 特殊
    "stage3": (0.30, 0.1, 0.9),   # 30% 数据, 10% 完整 + 90% 特殊
    "test":   (0.10, 0.0, 1.0),   # 10% 数据, 100% 特殊
}


# ============================================================================
# 工具函数
# ============================================================================

# 图片验证缓存
_image_validation_cache: Dict[str, bool] = {}


def validate_image(image_path: str) -> bool:
    """验证图片是否有效（带缓存）"""
    if not image_path:
        return False

    if image_path in _image_validation_cache:
        return _image_validation_cache[image_path]

    try:
        path = Path(image_path)
        if not path.exists():
            _image_validation_cache[image_path] = False
            return False
        with Image.open(path) as img:
            img.verify()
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


def convert_to_sft_v4(
    sample_row,
    article: Dict,
    image_path: str,
    system_prompt: str
) -> Dict:
    """转换为 V4 SFT 格式"""
    abstract = article.get('abstract', '')
    lede = article.get('lead_paragraph', '')
    text = build_question(abstract, lede if lede else None)

    events = json.loads(sample_row.input)
    user_content = build_verifier_question(text, events, normalize=False)
    assistant_content = sample_row.gold

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ],
        "images": [image_path] if image_path else []
    }


def select_system_prompt(full_ratio: float) -> str:
    """
    根据比例选择 system prompt

    Args:
        full_ratio: 使用完整 prompt 的概率

    Returns:
        选中的 system prompt
    """
    if random.random() < full_ratio:
        return VERIFIER_SYSTEM_PROMPT_V2
    else:
        return get_verifier_system_prompt_v4()


# ============================================================================
# 主函数
# ============================================================================

def make_v4_dataset(
    db_path: Path,
    in_table: str,
    seed: int = 42
) -> None:
    """
    生成渐进式 System Prompt 数据集 (V4)

    Args:
        db_path: 数据库路径
        in_table: 输入表名
        seed: 随机种子
    """
    random.seed(seed)

    print("=" * 80)
    print("📦 生成渐进式 System Prompt 数据集 (V4)")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📊 输入表: {in_table}")
    print(f"🎲 随机种子: {seed}")
    print()

    # 加载特殊 tokens (使用统一函数)
    special_tokens_prompt = get_verifier_system_prompt_v4()
    print(f"🔤 特殊 tokens prompt: {special_tokens_prompt}")
    print(f"   长度: {len(special_tokens_prompt)} 字符")
    print()

    # 打印阶段配置
    print("📋 阶段配置:")
    for stage, (data_ratio, full_ratio, special_ratio) in STAGE_CONFIG.items():
        print(f"   {stage}: {data_ratio:.0%} 数据, {full_ratio:.0%} 完整 + {special_ratio:.0%} 特殊")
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

    # 按 truth_id 分组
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

    # 随机打乱条目
    print("🔀 随机打乱条目...")
    random.shuffle(unique_entries)
    print("✅ 完成")
    print()

    # 按条目划分数据集
    print("✂️  划分数据集（按条目）...")
    n_entries = len(unique_entries)

    stage1_ratio = STAGE_CONFIG["stage1"][0]
    stage2_ratio = STAGE_CONFIG["stage2"][0]
    stage3_ratio = STAGE_CONFIG["stage3"][0]
    test_ratio = STAGE_CONFIG["test"][0]

    stage1_end = int(n_entries * stage1_ratio)
    stage2_end = stage1_end + int(n_entries * stage2_ratio)
    stage3_end = stage2_end + int(n_entries * stage3_ratio)

    stage1_entries = unique_entries[:stage1_end]
    stage2_entries = unique_entries[stage1_end:stage2_end]
    stage3_entries = unique_entries[stage2_end:stage3_end]
    test_entries = unique_entries[stage3_end:]

    # 展开为样本列表
    stage1_samples = [s for key in stage1_entries for s in truth_id_to_samples[key]]
    stage2_samples = [s for key in stage2_entries for s in truth_id_to_samples[key]]
    stage3_samples = [s for key in stage3_entries for s in truth_id_to_samples[key]]
    test_samples = [s for key in test_entries for s in truth_id_to_samples[key]]

    print(f"   Stage 1: {len(stage1_samples):,} 样本 / {len(stage1_entries):,} 条目 ({stage1_ratio:.0%})")
    print(f"   Stage 2: {len(stage2_samples):,} 样本 / {len(stage2_entries):,} 条目 ({stage2_ratio:.0%})")
    print(f"   Stage 3: {len(stage3_samples):,} 样本 / {len(stage3_entries):,} 条目 ({stage3_ratio:.0%})")
    print(f"   Test:    {len(test_samples):,} 样本 / {len(test_entries):,} 条目 ({test_ratio:.0%})")
    print()

    # 转换并输出
    print("🔄 开始转换...")
    print()

    stages = [
        ("v4_stage1_full", stage1_samples, STAGE_CONFIG["stage1"][1]),
        ("v4_stage2_mixed", stage2_samples, STAGE_CONFIG["stage2"][1]),
        ("v4_stage3_special", stage3_samples, STAGE_CONFIG["stage3"][1]),
        ("v4_test", test_samples, STAGE_CONFIG["test"][1]),
    ]

    stats = {}

    for stage_name, samples, full_ratio in stages:
        out_file = out_dir / f"{stage_name}.jsonl"
        print(f"📝 生成 {stage_name}.jsonl (完整 prompt 比例: {full_ratio:.0%})...")

        written = 0
        skipped = 0
        full_count = 0
        special_count = 0

        with open(out_file, 'w', encoding='utf-8') as f:
            for sample in tqdm(samples, desc=f"  {stage_name}", unit="sample", ncols=100):
                article = get_article(session, sample.article_id)
                image_path = get_image_path_from_truth(session, sample.truth_table, sample.truth_id)

                # 验证图片
                if image_path and not validate_image(image_path):
                    skipped += 1
                    continue

                # 选择 system prompt
                system_prompt = select_system_prompt(full_ratio)

                if system_prompt == VERIFIER_SYSTEM_PROMPT_V2:
                    full_count += 1
                else:
                    special_count += 1

                sft_sample = convert_to_sft_v4(sample, article, image_path, system_prompt)
                f.write(json.dumps(sft_sample, ensure_ascii=False) + '\n')
                written += 1

        actual_full_ratio = full_count / written if written > 0 else 0
        print(f"✅ 完成 (写入: {written:,}, 跳过: {skipped:,})")
        print(f"   实际比例: 完整 {full_count:,} ({actual_full_ratio:.1%}) / 特殊 {special_count:,} ({1-actual_full_ratio:.1%})")
        print()

        stats[stage_name] = {
            "written": written,
            "skipped": skipped,
            "full_count": full_count,
            "special_count": special_count
        }

    session.close()

    # 打印统计
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   总样本数: {total:,}")
    total_skipped = sum(s["skipped"] for s in stats.values())
    print(f"   跳过损坏图片: {total_skipped:,}")
    print()
    print(f"📂 输出文件 (位于 {out_dir}):")
    for stage_name, s in stats.items():
        full_pct = s["full_count"] / s["written"] * 100 if s["written"] > 0 else 0
        print(f"   {stage_name}.jsonl: {s['written']:,} (完整: {s['full_count']:,} / 特殊: {s['special_count']:,})")
    print()
    print("💡 训练顺序: stage1 → stage2 → stage3")
    print("💡 测试时使用: v4_test.jsonl (100% 特殊 token)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成渐进式 System Prompt 数据集 (V4)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.naive.step07_make_v4_dataset \\
      --index-db .cache/NAIVE/index.db \\
      --in-table feedback_samples

输出文件（与 index.db 同级目录）:
  - v4_stage1_full.jsonl:    Stage 1 (10% 数据, 100% 完整 prompt)
  - v4_stage2_mixed.jsonl:   Stage 2 (50% 数据, 50% 完整 + 50% 特殊)
  - v4_stage3_special.jsonl: Stage 3 (30% 数据, 10% 完整 + 90% 特殊)
  - v4_test.jsonl:           测试集 (10% 数据, 100% 特殊 token)

训练策略:
  1. 先用 v4_stage1_full.jsonl 训练，让模型学习完整任务
  2. 再用 v4_stage2_mixed.jsonl 继续训练，逐步引入特殊 token
  3. 最后用 v4_stage3_special.jsonl 训练，强化特殊 token 响应
  4. 使用 v4_test.jsonl 评估模型对特殊 token 的响应能力
        """
    )

    parser.add_argument('--index-db', type=str, required=True, help='数据库路径')
    parser.add_argument('--in-table', type=str, required=True, help='输入表名')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')

    args = parser.parse_args()

    db_path = Path(args.index_db)

    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    try:
        make_v4_dataset(
            db_path,
            args.in_table,
            seed=args.seed
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
