#!/usr/bin/env python3
"""
步骤 3: 下载图片

从 CSV 中提取图片 URL 并并发下载
"""

import ast
import pandas as pd
import requests
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


def download_single_image(url: str, save_path: Path, timeout: int = 30, max_retries: int = 3, proxy: str = None) -> Dict:
    """
    下载单张图片

    Args:
        url: 图片 URL
        save_path: 保存路径
        timeout: 超时时间（秒）
        max_retries: 最大重试次数
        proxy: 代理地址（如 socks5://user:pass@host:port）

    Returns:
        Dict: 下载结果 {'success': bool, 'size': int, 'error': str}
    """

    # 如果文件已存在，跳过
    if save_path.exists():
        return {'success': True, 'size': save_path.stat().st_size, 'skipped': True}

    # 创建目录
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 配置代理
    proxies = None
    if proxy:
        proxies = {
            'http': proxy,
            'https': proxy
        }

    # 重试下载
    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.get(url, proxies=proxies, timeout=timeout, stream=True)
            response.raise_for_status()

            # 写入文件
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            file_size = save_path.stat().st_size
            return {'success': True, 'size': file_size, 'skipped': False}

        except Exception as e:
            last_error = str(e)
            if attempt == max_retries - 1:
                # 最后一次失败，打印错误
                print(f"\n⚠️  下载失败: {url}")
                print(f"   错误: {last_error}")
                return {'success': False, 'size': 0, 'error': last_error, 'url': url}
            time.sleep(1)  # 重试前等待

    return {'success': False, 'size': 0, 'error': last_error or 'Max retries exceeded', 'url': url}


def download_images(
    input_csv: Path,
    output_dir: Path,
    image_types: List[str] = None,
    workers: int = 20,
    timeout: int = 30,
    proxy: str = None
) -> Path:
    """
    下载图片

    Args:
        input_csv: 输入 CSV 文件路径
        output_dir: 输出根目录
        image_types: 需要下载的图片类型（如 ['jumbo']）
        workers: 并发线程数
        timeout: 下载超时时间（秒）
        proxy: 代理地址（如 socks5://user:pass@host:port）

    Returns:
        Path: 输出目录路径 (output_dir/tmp/with_images_downloaded/)
    """

    if image_types is None:
        image_types = ['jumbo']

    # 输出路径
    tmp_dir = output_dir / 'tmp'
    dl_dir = tmp_dir / 'with_images_downloaded'
    dl_dir.mkdir(parents=True, exist_ok=True)
    output_csv = dl_dir / 'index.csv'
    images_dir = dl_dir / 'images'

    # 检查缓存
    if output_csv.exists():
        print("=" * 80)
        print("⬇️  步骤 3: 下载图片")
        print("=" * 80)
        print(f"✅ 缓存已存在，跳过执行")
        print(f"📂 输出: {dl_dir}")
        print("=" * 80)
        print()
        return dl_dir

    print("=" * 80)
    print("⬇️  步骤 3: 下载图片")
    print("=" * 80)
    print(f"📂 输入: {input_csv}")
    print(f"📂 输出: {dl_dir}")
    print(f"🎯 图片类型: {', '.join(image_types)}")
    print(f"⚙️  并发数: {workers}")
    print(f"⏱️  超时: {timeout}秒")
    if proxy:
        print(f"🌐 代理: {proxy}")
    print()

    # 读取 CSV
    print("📖 读取 CSV...")
    df = pd.read_csv(input_csv, low_memory=False)
    print(f"✅ 共读取 {len(df):,} 条记录\n")

    # 提取下载任务
    print("🔍 提取图片 URL...")
    download_tasks = []
    image_paths_map = {}  # 记录索引 -> 图片路径列表映射

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取", unit="条"):
        multimedia_str = row.get('multimedia', '')
        if pd.isna(multimedia_str) or not multimedia_str or multimedia_str == '[]':
            continue

        try:
            multimedia = ast.literal_eval(str(multimedia_str))
            if not isinstance(multimedia, list):
                continue

            # 收集指定类型的图片
            image_paths = []
            for item in multimedia:
                if isinstance(item, dict) and item.get('type') == 'image':
                    subtype = item.get('subtype', '')
                    if subtype in image_types:
                        url = item.get('url', '')
                        if url:
                            # 确保是完整 URL
                            if not url.startswith('http'):
                                full_url = f'https://www.nytimes.com/{url}'
                            else:
                                full_url = url

                            # 构造保存路径（使用相对路径）
                            relative_url = url.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
                            url_parts = relative_url.split('/')
                            relative_path = Path(*url_parts)
                            save_path = images_dir / relative_path

                            download_tasks.append({
                                'url': full_url,  # 使用完整 URL
                                'save_path': save_path,
                                'record_idx': idx
                            })

                            image_paths.append(str(relative_path))

            if image_paths:
                image_paths_map[idx] = ','.join(image_paths)

        except (ValueError, SyntaxError) as e:
            print(f"\n⚠️  解析 multimedia 失败 (行 {idx}): {e}")
            print(f"   multimedia 内容: {str(multimedia_str)[:200]}...")
            continue

    print(f"✅ 共提取 {len(download_tasks):,} 个下载任务\n")

    # 并发下载
    print(f"⬇️  开始下载...")
    stats = {
        'total': len(download_tasks),
        'success': 0,
        'skipped': 0,
        'failed': 0,
        'total_size': 0
    }

    failed_urls = []  # 记录失败的 URL

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(download_single_image, task['url'], task['save_path'], timeout, 3, proxy): task
            for task in download_tasks
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="下载", unit="张"):
            result = future.result()
            if result['success']:
                stats['success'] += 1
                stats['total_size'] += result['size']
                if result.get('skipped'):
                    stats['skipped'] += 1
            else:
                stats['failed'] += 1
                if 'url' in result:
                    failed_urls.append(result['url'])

    # 添加 image_paths 列
    df['image_paths'] = df.index.map(lambda idx: image_paths_map.get(idx, ''))

    # 只保留有图片的记录
    df_with_images = df[df['image_paths'] != ''].copy()

    # 保存结果
    print(f"\n💾 保存下载结果...")
    df_with_images.to_csv(output_csv, index=False)

    # 打印统计
    print()
    print("=" * 80)
    print("📊 下载统计")
    print("=" * 80)
    print(f"  总任务数:       {stats['total']:>10,}")
    if stats['total'] > 0:
        print(f"  下载成功:       {stats['success']:>10,} ({stats['success']/stats['total']*100:>5.2f}%)")
        print(f"  跳过(已存在):   {stats['skipped']:>10,}")
        print(f"  下载失败:       {stats['failed']:>10,} ({stats['failed']/stats['total']*100:>5.2f}%)")
        print(f"  总下载大小:     {stats['total_size']/1024/1024/1024:>10.2f} GB")
    else:
        print(f"  ⚠️  警告: 没有找到需要下载的图片")
    print(f"\n  保留文章数:     {len(df_with_images):>10,} / {len(df):,}")

    # 打印失败的 URL 示例
    if failed_urls:
        print(f"\n❌ 失败的 URL 示例 (前5个):")
        for url in failed_urls[:5]:
            print(f"   - {url}")

    print("=" * 80)
    print()

    return dl_dir


if __name__ == "__main__":
    # 测试
    input_csv = Path(".cache/nytimes/even_picked/index.csv")
    output = download_images(input_csv, Path(".cache/nytimes"), image_types=['jumbo'], workers=20)
    print(f"✅ 输出: {output}")
