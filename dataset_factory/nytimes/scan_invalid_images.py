#!/usr/bin/env python3
"""
扫描 NYT 数据集中的无效图像文件

功能:
1. 检测空文件（0字节）
2. 验证图像完整性（PIL.Image.verify）
3. 统计 CSV 中受影响的文章
4. 生成详细报告
"""

import argparse
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict


def scan_images(images_dir: Path) -> dict:
    """
    扫描图像目录，检测所有无效文件

    Returns:
        dict: {
            'total': int,
            'empty': List[Path],
            'corrupted': List[Tuple[Path, str]]
        }
    """

    print("=" * 80)
    print("🔍 第一步: 扫描图像文件")
    print("=" * 80)
    print(f"📂 目录: {images_dir}\n")

    # 收集所有图像文件
    print("📝 收集文件列表...")
    all_files = list(images_dir.rglob("*"))
    image_files = [f for f in all_files if f.is_file() and not f.name.startswith('.')]

    print(f"✅ 找到 {len(image_files):,} 个文件\n")

    # 扫描文件
    results = {
        'total': len(image_files),
        'empty': [],
        'corrupted': []
    }

    print("🔍 检查文件完整性...")
    for filepath in tqdm(image_files, desc="扫描进度", unit="文件"):
        # 检查文件大小
        try:
            size = filepath.stat().st_size
            if size == 0:
                results['empty'].append(filepath)
                continue
        except Exception as e:
            results['corrupted'].append((filepath, f"无法读取文件属性: {str(e)[:50]}"))
            continue

        # 验证图像完整性
        try:
            with Image.open(filepath) as img:
                img.verify()  # 验证图像格式
        except Exception as e:
            results['corrupted'].append((filepath, str(e)[:100]))

    # 打印结果
    print("\n" + "=" * 80)
    print("📊 扫描结果")
    print("=" * 80)
    print(f"总文件数:     {results['total']:>10,}")
    print(f"空文件:       {len(results['empty']):>10,} ({len(results['empty'])/results['total']*100:>5.2f}%)")
    print(f"损坏文件:     {len(results['corrupted']):>10,} ({len(results['corrupted'])/results['total']*100:>5.2f}%)")
    print(f"有效文件:     {results['total']-len(results['empty'])-len(results['corrupted']):>10,}")
    print("=" * 80)
    print()

    return results


def analyze_csv_impact(csv_path: Path, images_dir: Path, invalid_files: list) -> dict:
    """
    分析无效文件对 CSV 数据的影响

    Args:
        csv_path: CSV 文件路径
        images_dir: 图像目录
        invalid_files: 无效文件路径列表

    Returns:
        dict: 影响统计
    """

    print("=" * 80)
    print("📋 第二步: 分析 CSV 影响")
    print("=" * 80)
    print(f"📄 CSV: {csv_path}\n")

    # 读取 CSV
    print("📖 读取 CSV...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"✅ 共 {len(df):,} 条记录\n")

    # 转换为相对路径（用于匹配 CSV）
    invalid_relative_paths = set()
    for filepath in invalid_files:
        try:
            rel_path = filepath.relative_to(images_dir)
            invalid_relative_paths.add(str(rel_path))
        except ValueError:
            # 文件不在 images_dir 下，跳过
            pass

    # 分析影响
    stats = {
        'total_articles': len(df),
        'affected_articles': 0,
        'removed_articles': 0,
        'kept_articles': 0,
        'article_details': []
    }

    print("🔍 分析受影响的文章...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="分析进度", unit="条"):
        image_paths_str = row.get('image_paths', '')
        if pd.isna(image_paths_str) or not image_paths_str:
            continue

        # 解析图片路径
        image_paths = [p.strip() for p in str(image_paths_str).split(',')]

        # 检查是否有无效图片
        invalid_count = 0
        for img_path in image_paths:
            if img_path in invalid_relative_paths:
                invalid_count += 1

        if invalid_count > 0:
            stats['affected_articles'] += 1

            # 判断文章是否会被删除
            if invalid_count >= len(image_paths):
                # 所有图片都无效，文章会被删除
                stats['removed_articles'] += 1
                stats['article_details'].append({
                    'headline': str(row.get('headline', 'N/A'))[:80],
                    'pub_date': str(row.get('pub_date', 'N/A')),
                    'total_images': len(image_paths),
                    'invalid_images': invalid_count,
                    'status': '删除'
                })
            else:
                # 有其他有效图片，文章保留
                stats['kept_articles'] += 1
                stats['article_details'].append({
                    'headline': str(row.get('headline', 'N/A'))[:80],
                    'pub_date': str(row.get('pub_date', 'N/A')),
                    'total_images': len(image_paths),
                    'invalid_images': invalid_count,
                    'status': '保留'
                })

    # 打印统计
    print("\n" + "=" * 80)
    print("📊 影响分析")
    print("=" * 80)
    print(f"总文章数:           {stats['total_articles']:>10,}")
    print(f"受影响文章:         {stats['affected_articles']:>10,} ({stats['affected_articles']/stats['total_articles']*100:>5.2f}%)")
    print(f"  - 将被删除:       {stats['removed_articles']:>10,}")
    print(f"  - 将被保留:       {stats['kept_articles']:>10,}")
    print(f"最终保留文章:       {stats['total_articles']-stats['removed_articles']:>10,} ({(stats['total_articles']-stats['removed_articles'])/stats['total_articles']*100:>5.2f}%)")
    print("=" * 80)
    print()

    return stats


def generate_report(results: dict, stats: dict, output_file: Path):
    """生成详细报告"""

    print("=" * 80)
    print("📝 第三步: 生成报告")
    print("=" * 80)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# NYT 数据集无效图像扫描报告\n\n")

        # 图像扫描结果
        f.write("## 1. 图像扫描结果\n\n")
        f.write(f"- 总文件数: {results['total']:,}\n")
        f.write(f"- 空文件: {len(results['empty']):,}\n")
        f.write(f"- 损坏文件: {len(results['corrupted']):,}\n")
        f.write(f"- 有效文件: {results['total']-len(results['empty'])-len(results['corrupted']):,}\n\n")

        # 空文件列表
        if results['empty']:
            f.write("### 空文件列表\n\n")
            for filepath in results['empty']:
                f.write(f"- `{filepath}`\n")
            f.write("\n")

        # 损坏文件列表
        if results['corrupted']:
            f.write("### 损坏文件列表\n\n")
            for filepath, error in results['corrupted'][:20]:  # 最多显示20个
                f.write(f"- `{filepath}`\n")
                f.write(f"  - 错误: {error}\n")
            if len(results['corrupted']) > 20:
                f.write(f"\n... 还有 {len(results['corrupted']) - 20} 个损坏文件\n")
            f.write("\n")

        # CSV 影响分析
        if stats:
            f.write("## 2. CSV 影响分析\n\n")
            f.write(f"- 总文章数: {stats['total_articles']:,}\n")
            f.write(f"- 受影响文章: {stats['affected_articles']:,}\n")
            f.write(f"- 将被删除: {stats['removed_articles']:,}\n")
            f.write(f"- 将被保留: {stats['kept_articles']:,}\n")
            f.write(f"- 最终保留: {stats['total_articles']-stats['removed_articles']:,}\n\n")

            # 受影响文章详情
            if stats['article_details']:
                f.write("### 受影响文章详情\n\n")
                f.write("| 标题 | 日期 | 总图片 | 无效图片 | 状态 |\n")
                f.write("|------|------|--------|----------|------|\n")

                for detail in stats['article_details'][:50]:  # 最多显示50条
                    f.write(f"| {detail['headline']} | {detail['pub_date']} | "
                           f"{detail['total_images']} | {detail['invalid_images']} | "
                           f"{detail['status']} |\n")

                if len(stats['article_details']) > 50:
                    f.write(f"\n... 还有 {len(stats['article_details']) - 50} 条记录\n")

    print(f"✅ 报告已保存: {output_file}\n")


def main():
    parser = argparse.ArgumentParser(
        description='扫描 NYT 数据集中的无效图像',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--images-dir', type=str, required=True,
                       help='图像目录路径 (如 dataset/nytimes20k/tmp/with_images_downloaded/images)')
    parser.add_argument('--csv', type=str, default=None,
                       help='CSV 文件路径 (如 dataset/nytimes20k/tmp/with_images_downloaded/index.csv)')
    parser.add_argument('--output', type=str, default='scan_report.md',
                       help='报告输出路径 (默认: scan_report.md)')

    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    csv_path = Path(args.csv) if args.csv else None
    output_file = Path(args.output)

    # 验证路径
    if not images_dir.exists():
        print(f"❌ 错误: 图像目录不存在: {images_dir}")
        return 1

    if csv_path and not csv_path.exists():
        print(f"❌ 错误: CSV 文件不存在: {csv_path}")
        return 1

    print()
    print("=" * 80)
    print("🚀 NYT 数据集无效图像扫描工具")
    print("=" * 80)
    print(f"📂 图像目录: {images_dir}")
    if csv_path:
        print(f"📄 CSV 文件: {csv_path}")
    print(f"📝 输出报告: {output_file}")
    print("=" * 80)
    print()

    # 扫描图像
    results = scan_images(images_dir)

    # 分析 CSV 影响
    stats = None
    if csv_path:
        invalid_files = results['empty'] + [f for f, _ in results['corrupted']]
        stats = analyze_csv_impact(csv_path, images_dir, invalid_files)

    # 生成报告
    generate_report(results, stats, output_file)

    print("=" * 80)
    print("✅ 扫描完成！")
    print("=" * 80)
    print()

    return 0


if __name__ == "__main__":
    exit(main())
