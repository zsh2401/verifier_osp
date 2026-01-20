#!/usr/bin/env python3
"""
步骤 2: 时间均匀采样

从 CSV 中进行时间均匀采样
"""

import pandas as pd
from pathlib import Path


def even_pick(
    input_csv: Path,
    output_dir: Path,
    n: int
) -> Path:
    """
    时间均匀采样

    Args:
        input_csv: 输入 CSV 文件路径
        output_dir: 输出根目录
        n: 采样数量

    Returns:
        Path: 输出 CSV 文件路径 (output_dir/tmp/even_picked/index.csv)
    """

    # 输出路径
    tmp_dir = output_dir / 'tmp'
    pick_dir = tmp_dir / 'even_picked'
    pick_dir.mkdir(parents=True, exist_ok=True)
    output_csv = pick_dir / 'index.csv'

    # 检查缓存
    if output_csv.exists():
        print("=" * 80)
        print("🎲 步骤 2: 时间均匀采样")
        print("=" * 80)
        print(f"✅ 缓存已存在，跳过执行")
        print(f"📂 输出: {output_csv}")
        print("=" * 80)
        print()
        return output_csv

    print("=" * 80)
    print("🎲 步骤 2: 时间均匀采样")
    print("=" * 80)
    print(f"📂 输入: {input_csv}")
    print(f"📂 输出: {output_csv}")
    print(f"🎯 采样数量: {n:,}")
    print()

    # 读取 CSV
    print("📖 读取 CSV...")
    df = pd.read_csv(input_csv, low_memory=False)
    total_records = len(df)
    print(f"✅ 共读取 {total_records:,} 条记录")

    if n >= total_records:
        print(f"⚠️  请求采样数 ({n:,}) >= 总记录数 ({total_records:,})，使用全部数据")
        sampled_df = df
    else:
        # 转换时间字段并排序
        print(f"\n🔄 解析时间字段...")
        df['pub_date'] = pd.to_datetime(df['pub_date'], errors='coerce')
        df = df.dropna(subset=['pub_date']).sort_values('pub_date')

        # 均匀采样索引
        print(f"🎲 时间均匀采样 {n:,} 条...")
        indices = [int(i * (len(df) - 1) / (n - 1)) for i in range(n)]
        sampled_df = df.iloc[indices].reset_index(drop=True)

        # 打印时间分布
        print(f"\n📅 采样时间范围:")
        print(f"  最早: {sampled_df['pub_date'].min()}")
        print(f"  最晚: {sampled_df['pub_date'].max()}")

        # 统计年份分布
        print(f"\n📊 年份分布:")
        year_counts = sampled_df['pub_date'].dt.year.value_counts().sort_index()
        for year, count in year_counts.items():
            bar = "█" * int(count / n * 100)
            print(f"  {year}: {count:>4} ({count/n*100:>5.2f}%) {bar}")

    # 保存结果
    print(f"\n💾 保存采样结果...")
    sampled_df.to_csv(output_csv, index=False)

    print()
    print("=" * 80)
    print("📊 采样统计")
    print("=" * 80)
    print(f"  输入记录数:     {total_records:>10,}")
    print(f"  输出记录数:     {len(sampled_df):>10,}")
    if total_records > 0:
        print(f"  采样率:         {len(sampled_df)/total_records*100:>10.2f}%")
    else:
        print(f"  ⚠️  警告: 输入文件为空")
    print(f"  输出文件:       {output_csv}")
    print("=" * 80)
    print()

    return output_csv


if __name__ == "__main__":
    # 测试
    input_csv = Path(".cache/nytimes/only-multi-modal/index.csv")
    output = even_pick(input_csv, Path(".cache/nytimes"), n=1000)
    print(f"✅ 输出: {output}")
