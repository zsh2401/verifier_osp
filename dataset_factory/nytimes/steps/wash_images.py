#!/usr/bin/env python3
"""
步骤 4: 清洗图片

使用 SigLIP2 验证图片与文章的相关性并清洗数据（批量处理优化）
"""

import ast
import pandas as pd
import torch
import shutil
from pathlib import Path
from typing import List, Dict, Union
from tqdm import tqdm
from transformers import pipeline as create_pipeline
from concurrent.futures import ThreadPoolExecutor, as_completed


def wash_images(
    input_csv: Path,
    input_images_dir: Path,
    output_dir: Path,
    batch_size: int = 32,
    pipelines_per_gpu: int = 1
) -> Path:
    """
    清洗图片（自动检测GPU并行处理）

    Args:
        input_csv: 输入 CSV 文件路径
        input_images_dir: 输入图片目录
        output_dir: 输出目录（应该是 tmp/washed）
        batch_size: 批处理大小
        pipelines_per_gpu: 每个 GPU 上的 pipeline 数量

    Returns:
        Path: 输出目录路径 (tmp/washed)
    """

    # 输出路径
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / 'index.csv'
    output_images = output_dir / 'images'

    # 检查缓存
    if output_csv.exists():
        print("=" * 80)
        print("🧹 步骤 4: 清洗图片")
        print("=" * 80)
        print(f"✅ 缓存已存在，跳过执行")
        print(f"📂 输出: {output_dir}")
        print("=" * 80)
        print()
        return output_dir

    print("=" * 80)
    print(f"🧹 步骤 4: 清洗图片")
    print("=" * 80)
    print(f"📂 输入 CSV: {input_csv}")
    print(f"📂 输入图片: {input_images_dir}")
    print(f"📂 输出: {output_dir}")
    print(f"📦 批大小: {batch_size} | 每GPU的Pipeline数: {pipelines_per_gpu}")
    print()

    # 读取 CSV
    print("📖 读取 CSV...")
    df = pd.read_csv(input_csv, low_memory=False)
    print(f"✅ 共读取 {len(df):,} 条记录\n")

    # 准备批量处理的数据
    print("🔍 准备批量清洗数据...")
    all_articles = []
    all_image_paths = []
    article_image_map = {}  # 记录每篇文章的图片索引范围

    for idx, row in df.iterrows():
        image_paths_str = row.get('image_paths', '')
        if pd.isna(image_paths_str) or not image_paths_str:
            continue

        image_paths = [p.strip() for p in image_paths_str.split(',')]

        start_idx = len(all_image_paths)
        for image_path in image_paths:
            all_articles.append(row)
            # 转换为完整路径
            full_path = str(input_images_dir / image_path)
            all_image_paths.append(full_path)
        end_idx = len(all_image_paths)

        article_image_map[idx] = (start_idx, end_idx)

    total_images = len(all_image_paths)
    print(f"✅ 共 {total_images:,} 张图片需要清洗\n")

    # 批量清洗 - 使用 wash_images_2 的 wash 函数
    from .wash_images_2 import wash
    all_results = wash(
        articles=all_articles,
        image_paths=all_image_paths,
        batch_size=batch_size,
        pipelines_per_gpu=pipelines_per_gpu,
        verbose=True
    )

    # 统计
    stats = {
        'total_articles': len(df),
        'total_images': total_images,
        'kept_articles': 0,
        'kept_images': sum(all_results),
        'removed_articles': 0,
        'removed_images': total_images - sum(all_results)
    }

    # 根据结果构建新的 DataFrame
    print(f"\n📝 构建清洗后的数据...")
    kept_rows = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="构建", unit="条"):
        if idx not in article_image_map:
            stats['removed_articles'] += 1
            continue

        start_idx, end_idx = article_image_map[idx]
        image_results = all_results[start_idx:end_idx]
        original_paths = [p.strip() for p in row['image_paths'].split(',')]

        # 保留通过验证的图片
        kept_paths = [path for path, keep in zip(original_paths, image_results) if keep]

        if kept_paths:
            row_copy = row.copy()
            row_copy['image_paths'] = ','.join(kept_paths)
            kept_rows.append(row_copy)
            stats['kept_articles'] += 1
        else:
            stats['removed_articles'] += 1

    # 创建清洗后的 DataFrame
    cleaned_df = pd.DataFrame(kept_rows)

    # 写入 CSV
    print(f"\n💾 保存清洗结果...")
    cleaned_df.to_csv(output_csv, index=False)

    # 复制需要的图片
    print(f"\n📦 复制图片...")
    copied_count = 0

    for _, row in tqdm(cleaned_df.iterrows(), total=len(cleaned_df), desc="复制", unit="条"):
        image_paths_str = row.get('image_paths', '')
        if not image_paths_str:
            continue

        for image_path in image_paths_str.split(','):
            image_path = image_path.strip()
            src_path = input_images_dir / image_path
            dst_path = output_images / image_path

            if src_path.exists():
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)
                copied_count += 1

    # 打印统计
    print()
    print("=" * 80)
    print("📊 清洗统计")
    print("=" * 80)
    print(f"\n【文章】")
    print(f"  总数:       {stats['total_articles']:>10,}")
    if stats['total_articles'] > 0:
        print(f"  保留:       {stats['kept_articles']:>10,} ({stats['kept_articles']/stats['total_articles']*100:>5.2f}%)")
        print(f"  删除:       {stats['removed_articles']:>10,} ({stats['removed_articles']/stats['total_articles']*100:>5.2f}%)")
    else:
        print(f"  ⚠️  警告: 没有文章需要清洗")

    print(f"\n【图片】")
    print(f"  总数:       {stats['total_images']:>10,}")
    if stats['total_images'] > 0:
        print(f"  保留:       {stats['kept_images']:>10,} ({stats['kept_images']/stats['total_images']*100:>5.2f}%)")
        print(f"  删除:       {stats['removed_images']:>10,} ({stats['removed_images']/stats['total_images']*100:>5.2f}%)")
        print(f"  已复制:     {copied_count:>10,}")
    else:
        print(f"  ⚠️  警告: 没有图片需要清洗")
    print("=" * 80)
    print()

    return output_dir


