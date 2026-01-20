#!/usr/bin/env python3
"""
Step 03: 下载图片

从 mm_* 表读取图片 URL 并并发下载到 --index-db 同级目录下的 images/ 文件夹

用法:
    python -m src.dataset_factory.nytimes.step03_dl_images \
        --index-db nytimes.db \
        --input-mm-articles mm_jumbo \
        --workers 20
"""

import argparse
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm
from sqlalchemy import text

from .db import get_engine, get_session, create_mm_table_class


def download_single_image(
    url: str,
    save_path: Path,
    timeout: int = 30,
    max_retries: int = 3
) -> dict:
    """
    下载单张图片

    Args:
        url: 图片 URL
        save_path: 保存路径
        timeout: 超时时间（秒）
        max_retries: 最大重试次数

    Returns:
        Dict: 下载结果 {'success': bool, 'size': int, 'error': str, 'skipped': bool}
    """
    # 如果文件已存在且不为空，跳过
    if save_path.exists() and save_path.stat().st_size > 0:
        return {'success': True, 'size': save_path.stat().st_size, 'skipped': True}

    # 创建目录
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 重试下载
    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            # 先下载到内存，再一次性写入文件，避免下载中断导致文件损坏
            content = response.content
            if len(content) == 0:
                raise ValueError("下载内容为空")

            save_path.write_bytes(content)

            return {'success': True, 'size': len(content), 'skipped': False}

        except Exception as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                time.sleep(1)  # 重试前等待

    return {'success': False, 'size': 0, 'error': last_error or 'Max retries exceeded'}


def main():
    parser = argparse.ArgumentParser(
        description='下载图片'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--input-mm-articles', '-i',
        required=True,
        help='多模态文章索引表名 (如 mm_jumbo)'
    )
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=20,
        help='并发下载线程数 (默认: 20)'
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=30,
        help='下载超时时间秒 (默认: 30)'
    )
    parser.add_argument(
        '--random',
        action='store_true',
        help='随机顺序下载'
    )

    args = parser.parse_args()

    db_path = Path(args.index_db)
    table_name = args.input_mm_articles

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    # 图片保存到 db 同级目录下的 media/
    media_dir = db_path.parent / 'media'
    media_dir.mkdir(parents=True, exist_ok=True)

    print(f"数据库: {db_path}")
    print(f"表: {table_name}")
    print(f"图片目录: {media_dir}")
    print(f"并发数: {args.workers}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    MMArticleClass = create_mm_table_class(table_name)

    # 统计总数
    total_images = session.query(MMArticleClass).count()
    print(f"共 {total_images:,} 张图片待处理")
    print()

    # 准备下载任务
    print("准备下载任务...")
    download_tasks = []

    for record in tqdm(session.query(MMArticleClass).all(), desc="读取记录"):
        try:
            url = record.image_path

            # 确保是完整 URL
            if not url.startswith('http'):
                full_url = f'https://static01.nyt.com/{url}'
            else:
                full_url = url

            # 构造保存路径（保留原有路径结构到 media/ 下）
            # 如 images/2025/11/25/abc.jpg → media/images/2025/11/25/abc.jpg
            relative_url = url.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
            url_parts = relative_url.split('/')
            relative_path = Path(*url_parts)
            save_path = media_dir / relative_path

            download_tasks.append({
                'id': record.id,
                'url': full_url,
                'save_path': save_path
            })
        except Exception as e:
            tqdm.write(f"跳过记录 {record.id}: {str(e)[:100]}")

    # 随机打乱任务顺序
    if args.random:
        import random
        random.shuffle(download_tasks)
        print("已随机打乱下载顺序")

    print(f"共 {len(download_tasks):,} 个下载任务")
    print()

    # 并发下载
    print("开始下载...")
    stats = {
        'success': 0,
        'skipped': 0,
        'failed': 0,
        'total_size': 0
    }

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_single_image,
                task['url'],
                task['save_path'],
                args.timeout
            ): task
            for task in download_tasks
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="下载中"):
            task = futures[future]
            try:
                result = future.result()

                if result['success']:
                    stats['success'] += 1
                    stats['total_size'] += result['size']
                    if result.get('skipped'):
                        stats['skipped'] += 1
                        tqdm.write(f"跳过(已存在): {task['url']} -> {task['save_path'].absolute()}")
                    else:
                        tqdm.write(f"下载成功: {task['url']} -> {task['save_path'].absolute()}")
                else:
                    stats['failed'] += 1
                    tqdm.write(f"下载失败: {task['url']} -> {task['save_path'].absolute()} - {result.get('error', '未知错误')[:50]}")
            except Exception as e:
                stats['failed'] += 1
                tqdm.write(f"下载异常: {task['url']} -> {task['save_path'].absolute()} - {str(e)[:50]}")

    session.commit()
    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  总任务数:       {len(download_tasks):>10,}")
    print(f"  下载成功:       {stats['success']:>10,} ({stats['success']/len(download_tasks)*100:.2f}%)")
    print(f"  跳过(已存在):   {stats['skipped']:>10,}")
    print(f"  下载失败:       {stats['failed']:>10,} ({stats['failed']/len(download_tasks)*100:.2f}%)")
    print(f"  总下载大小:     {stats['total_size']/1024/1024/1024:>10.2f} GB")
    print("=" * 60)


if __name__ == '__main__':
    main()
