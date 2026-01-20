#!/usr/bin/env python3
"""
NYT 数据集构建编排器

纯 CSV + pandas 设计，自动缓存，断点续传
"""

import argparse
from pathlib import Path
from .steps import filter_multimodal, even_pick, download_images, wash_images


def build_nyt_dataset(
    input_csv: Path,
    output_dir: Path,
    n_samples: int,
    image_types: list,
    workers: int,
    timeout: int,
    wash_batch_size: int,
    pipelines_per_gpu: int = 1,
    proxy: str = None
):
    """构建 NYT 数据集（纯 CSV 流程）"""

    output_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 80)
    print("🚀 NYT 数据集构建管道 (CSV)")
    print("=" * 80)
    print(f"📂 输入: {input_csv}")
    print(f"📂 输出: {output_dir}")
    print(f"🎯 采样: {n_samples:,} | 图片类型: {', '.join(image_types)}")
    print(f"⚙️  下载: {workers} 线程 | 清洗批大小: {wash_batch_size} | 每GPU的Pipeline数: {pipelines_per_gpu}")
    if proxy:
        print(f"🌐 代理: {proxy}")
    print("=" * 80)
    print()

    # 执行管道
    filtered_csv = filter_multimodal(input_csv, output_dir, image_types)
    sampled_csv = even_pick(filtered_csv, output_dir, n_samples)
    downloaded_dir = download_images(sampled_csv, output_dir, image_types, workers, timeout, proxy)
    downloaded_csv = downloaded_dir / 'index.csv'
    downloaded_images = downloaded_dir / 'images'

    # 清洗步骤（输出到 tmp/washed，自动检测GPU）
    tmp_dir = output_dir / 'tmp'
    washed_dir = tmp_dir / 'washed'
    washed_result_dir = wash_images(downloaded_csv, downloaded_images, washed_dir, wash_batch_size, pipelines_per_gpu)

    print()
    print("=" * 80)
    print("🎉 管道执行完成！")
    print("=" * 80)
    print(f"\n📂 输出目录: {washed_result_dir}")
    print(f"📄 CSV: {washed_result_dir / 'index.csv'}")
    print(f"🖼️  图片: {washed_result_dir / 'images'}")
    print()
    print("💡 下一步: 使用 step5_optional_init_db.py 将 CSV 转换为数据库")
    print(f"   python -m src.dataset_factory.nytimes.step5_optional_init_db \\")
    print(f"       --input-washed-dir {washed_result_dir} \\")
    print(f"       --out-dir {output_dir / 'tmp' / 'label'}")
    print()

    return washed_result_dir


def main():
    parser = argparse.ArgumentParser(
        description='NYT 数据集构建工具（纯 CSV）',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--input', type=str, required=True, help='输入 CSV 文件')
    parser.add_argument('--out-dir', type=str, required=True, help='输出目录')
    parser.add_argument('--n-samples', type=int, required=True, help='采样数量')
    parser.add_argument('--image-types', nargs='+', default=['jumbo'], help='图片类型')
    parser.add_argument('--workers', type=int, default=20, help='下载线程数')
    parser.add_argument('--timeout', type=int, default=30, help='下载超时（秒）')
    parser.add_argument('--proxy', type=str, default=None, help='代理地址 (如 socks5://user:pass@host:port)')
    parser.add_argument('--wash-batch-size', type=int, default=32, help='清洗批大小')
    parser.add_argument('--pipelines-per-gpu', type=int, default=1, help='每个 GPU 上的 pipeline 数量（影响并行度）')

    args = parser.parse_args()

    try:
        build_nyt_dataset(
            input_csv=Path(args.input),
            output_dir=Path(args.out_dir),
            n_samples=args.n_samples,
            image_types=args.image_types,
            workers=args.workers,
            timeout=args.timeout,
            proxy=args.proxy,
            wash_batch_size=args.wash_batch_size,
            pipelines_per_gpu=args.pipelines_per_gpu
        )
        return 0
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
