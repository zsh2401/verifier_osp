#!/usr/bin/env python3
"""
步骤 1: 筛选多模态数据

从 CSV 中筛选出包含指定类型图片的文章
"""

import ast
import pandas as pd
from pathlib import Path
from typing import List
from tqdm import tqdm


def filter_multimodal(
    input_csv: Path,
    output_dir: Path,
    image_types: List[str] = None
) -> Path:
    """
    筛选多模态数据

    Args:
        input_csv: 输入 CSV 文件路径
        output_dir: 输出目录
        image_types: 需要的图片类型（如 ['jumbo']）

    Returns:
        Path: 输出 CSV 文件路径 (output_dir/tmp/only-multi-modal/index.csv)
    """

    if image_types is None:
        image_types = ['jumbo']

    # 输出路径
    tmp_dir = output_dir / 'tmp'
    filter_dir = tmp_dir / 'only-multi-modal'
    filter_dir.mkdir(parents=True, exist_ok=True)
    output_csv = filter_dir / 'index.csv'

    # 检查缓存
    if output_csv.exists():
        print("=" * 80)
        print("📋 步骤 1: 筛选多模态数据")
        print("=" * 80)
        print(f"✅ 缓存已存在，跳过执行")
        print(f"📂 输出: {output_csv}")
        print("=" * 80)
        print()
        return output_csv

    print("=" * 80)
    print("📋 步骤 1: 筛选多模态数据")
    print("=" * 80)
    print(f"📂 输入: {input_csv}")
    print(f"📂 输出: {output_csv}")
    print(f"🎯 图片类型: {', '.join(image_types)}")
    print()

    # 读取 CSV
    print("📖 读取 CSV...")
    df = pd.read_csv(input_csv, low_memory=False)
    total_records = len(df)
    print(f"✅ 共读取 {total_records:,} 条记录\n")

    # 解析 multimedia 字段并筛选
    print("🔍 开始筛选多模态数据...")

    def has_required_image_type(multimedia_str):
        """检查 multimedia 字段是否包含指定类型的图片"""
        if pd.isna(multimedia_str) or not multimedia_str or multimedia_str == '[]':
            return False

        try:
            # 尝试解析 Python 字面量格式
            multimedia = ast.literal_eval(str(multimedia_str))
            if not isinstance(multimedia, list):
                return False

            # 检查是否有指定类型的图片
            for item in multimedia:
                if isinstance(item, dict) and item.get('type') == 'image':
                    subtype = item.get('subtype', '')
                    if subtype in image_types:
                        return True
            return False
        except (ValueError, SyntaxError):
            return False

    # 应用筛选
    tqdm.pandas(desc="筛选", unit="条")
    mask = df['multimedia'].progress_apply(has_required_image_type)

    filtered_df = df[mask].copy()

    # 保存结果
    print(f"\n💾 保存筛选结果...")
    filtered_df.to_csv(output_csv, index=False)

    # 打印统计
    print()
    print("=" * 80)
    print("📊 筛选统计")
    print("=" * 80)
    print(f"  总记录数:       {total_records:>10,}")
    if total_records > 0:
        print(f"  多模态记录:     {len(filtered_df):>10,} ({len(filtered_df)/total_records*100:>5.2f}%)")
        print(f"  过滤记录:       {total_records - len(filtered_df):>10,} ({(total_records - len(filtered_df))/total_records*100:>5.2f}%)")
    else:
        print(f"  ⚠️  警告: 输入文件为空")
    print("=" * 80)
    print()

    return output_csv
