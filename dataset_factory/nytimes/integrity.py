#!/usr/bin/env python3
"""
NYT 数据集完整性验证工具

功能：
1. 验证 JSONL 中引用的所有图片文件是否存在
2. 检测损坏的记录（缺少图片）
3. 生成完整性报告

作者：Verifier Project
日期：2025-12-10
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm


def load_dataset(jsonl_path: Path) -> List[Dict]:
    """
    加载 JSONL 数据集

    Args:
        jsonl_path: JSONL 文件路径

    Returns:
        List[Dict]: 数据集记录列表
    """
    print(f"📖 读取数据集: {jsonl_path}")

    records = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))

    print(f"✅ 共读取 {len(records):,} 条记录\n")
    return records


def verify_images(
    records: List[Dict],
    dataset_root: Path,
    show_progress: bool = True
) -> Tuple[Dict, List[Dict]]:
    """
    验证所有图片文件是否存在

    Args:
        records: 数据集记录列表
        dataset_root: 数据集根目录
        show_progress: 是否显示进度条

    Returns:
        Tuple[Dict, List[Dict]]:
            - 统计信息字典
            - 损坏记录列表（缺少图片的记录）
    """
    print("🔍 验证图片完整性...")

    stats = {
        'total_records': len(records),
        'total_images': 0,
        'existing_images': 0,
        'missing_images': 0,
        'broken_records': 0,
        'perfect_records': 0
    }

    broken_records = []

    iterator = tqdm(records, desc="验证", unit="条") if show_progress else records

    for idx, record in enumerate(iterator):
        images = record.get('images', [])

        if not images:
            # 没有图片的记录（理论上不应该出现）
            stats['broken_records'] += 1
            broken_records.append({
                'index': idx,
                'reason': 'no_images',
                'web_url': record.get('web_url', 'N/A'),
                'missing_images': []
            })
            continue

        missing_in_record = []

        for image_info in images:
            stats['total_images'] += 1

            image_path = dataset_root / image_info['path']

            if image_path.exists():
                stats['existing_images'] += 1
            else:
                stats['missing_images'] += 1
                missing_in_record.append(image_info['path'])

        # 如果这条记录有缺失的图片
        if missing_in_record:
            stats['broken_records'] += 1
            broken_records.append({
                'index': idx,
                'reason': 'missing_files',
                'web_url': record.get('web_url', 'N/A'),
                'pub_date': record.get('pub_date', 'N/A'),
                'total_images': len(images),
                'missing_images': missing_in_record
            })
        else:
            stats['perfect_records'] += 1

    print(f"\n✅ 验证完成")
    return stats, broken_records


def print_stats(stats: Dict):
    """
    打印统计信息

    Args:
        stats: 统计信息字典
    """
    print("\n" + "="*60)
    print("📊 完整性验证报告")
    print("="*60)

    print(f"\n【记录统计】")
    print(f"  总记录数:       {stats['total_records']:>8,}")
    print(f"  完整记录:       {stats['perfect_records']:>8,}")
    print(f"  损坏记录:       {stats['broken_records']:>8,}")

    if stats['total_records'] > 0:
        perfect_rate = stats['perfect_records'] / stats['total_records'] * 100
        print(f"  完整率:         {perfect_rate:>8.2f}%")

    print(f"\n【图片统计】")
    print(f"  总图片引用数:   {stats['total_images']:>8,}")
    print(f"  存在的图片:     {stats['existing_images']:>8,}")
    print(f"  缺失的图片:     {stats['missing_images']:>8,}")

    if stats['total_images'] > 0:
        existing_rate = stats['existing_images'] / stats['total_images'] * 100
        print(f"  图片完整率:     {existing_rate:>8.2f}%")

    print("="*60)


def print_broken_records(broken_records: List[Dict], max_display: int = 10):
    """
    打印损坏记录的详细信息

    Args:
        broken_records: 损坏记录列表
        max_display: 最多显示的记录数
    """
    if not broken_records:
        print("\n🎉 恭喜！所有记录完整无缺失！")
        return

    print(f"\n⚠️  发现 {len(broken_records)} 条损坏记录")

    if len(broken_records) <= max_display:
        display_count = len(broken_records)
        print(f"\n详细信息（共 {display_count} 条）：")
    else:
        display_count = max_display
        print(f"\n详细信息（显示前 {display_count} 条，共 {len(broken_records)} 条）：")

    print("-" * 60)

    for i, broken in enumerate(broken_records[:display_count], 1):
        print(f"\n[{i}] 记录索引: {broken['index']}")
        print(f"    URL: {broken['web_url']}")

        if broken['reason'] == 'no_images':
            print(f"    问题: 该记录没有图片数据")
        else:
            print(f"    发布日期: {broken.get('pub_date', 'N/A')}")
            print(f"    总图片数: {broken.get('total_images', 0)}")
            print(f"    缺失图片数: {len(broken['missing_images'])}")
            print(f"    缺失路径:")
            for path in broken['missing_images']:
                print(f"      - {path}")

    if len(broken_records) > max_display:
        print(f"\n... 还有 {len(broken_records) - max_display} 条损坏记录未显示")
        print(f"    使用 --max-display 参数查看更多")


def save_broken_records(
    broken_records: List[Dict],
    output_path: Path
):
    """
    保存损坏记录到 JSON 文件

    Args:
        broken_records: 损坏记录列表
        output_path: 输出文件路径
    """
    if not broken_records:
        return

    print(f"\n💾 保存损坏记录到: {output_path}")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(broken_records, f, ensure_ascii=False, indent=2)

    print(f"✅ 已保存 {len(broken_records)} 条损坏记录")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='NYT 数据集完整性验证工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 验证数据集
  python integrity.py --dataset dataset/nytimes/nytimes50000

  # 显示更多损坏记录
  python integrity.py --dataset dataset/nytimes/nytimes50000 --max-display 50

  # 保存损坏记录到文件
  python integrity.py --dataset dataset/nytimes/nytimes50000 --save-broken broken.json
        """
    )

    # 必需参数
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        help='数据集目录路径（包含 dataset.jsonl 和 images/）'
    )

    # 可选参数
    parser.add_argument(
        '--jsonl-name',
        type=str,
        default='dataset.jsonl',
        help='JSONL 文件名（默认：dataset.jsonl）'
    )

    parser.add_argument(
        '--max-display',
        type=int,
        default=10,
        help='最多显示的损坏记录数（默认：10）'
    )

    parser.add_argument(
        '--save-broken',
        type=str,
        default=None,
        help='保存损坏记录到指定文件（JSON 格式）'
    )

    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='不显示进度条'
    )

    args = parser.parse_args()

    # 路径处理
    dataset_root = Path(args.dataset)
    jsonl_path = dataset_root / args.jsonl_name

    # 检查输入
    if not dataset_root.exists():
        print(f"❌ 错误: 找不到数据集目录 {dataset_root}")
        return 1

    if not jsonl_path.exists():
        print(f"❌ 错误: 找不到 JSONL 文件 {jsonl_path}")
        return 1

    # 打印总览
    print("\n" + "="*60)
    print("🔍 NYT 数据集完整性验证")
    print("="*60)
    print(f"📂 数据集目录: {dataset_root}")
    print(f"📝 JSONL 文件: {jsonl_path.name}")
    print("="*60 + "\n")

    try:
        # 加载数据集
        records = load_dataset(jsonl_path)

        # 验证图片
        show_progress = not args.no_progress
        stats, broken_records = verify_images(
            records=records,
            dataset_root=dataset_root,
            show_progress=show_progress
        )

        # 打印统计
        print_stats(stats)

        # 打印损坏记录
        print_broken_records(broken_records, max_display=args.max_display)

        # 保存损坏记录
        if args.save_broken and broken_records:
            output_path = Path(args.save_broken)
            save_broken_records(broken_records, output_path)

        # 返回状态码
        if broken_records:
            print(f"\n⚠️  验证完成，发现 {len(broken_records)} 条损坏记录")
            return 1
        else:
            print(f"\n✅ 验证完成，数据集完整！")
            return 0

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
