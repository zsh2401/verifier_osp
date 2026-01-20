#!/usr/bin/env python3
"""
Step 02: 筛选多模态文章，建立图片索引表

从 raw 表中筛选包含指定类型图片的文章，建立 mm_[image_type] 表

用法:
    python -m src.dataset_factory.nytimes.step02_pick_multimodal \
        --index-db nytimes.db \
        --image-type jumbo

    # 自定义表名
    python -m src.dataset_factory.nytimes.step02_pick_multimodal \
        --index-db nytimes.db \
        --image-type jumbo \
        --table-name mm_custom
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm
from sqlalchemy import text

from .db import Base, get_engine, get_session, RawArticle, create_mm_table_class


def extract_images_from_multimedia(multimedia_json: str, image_type: str) -> list[str]:
    """
    从 multimedia JSON 中提取指定类型的图片路径

    Args:
        multimedia_json: JSON 字符串
        image_type: 图片类型 (如 'jumbo', 'xlarge' 等)

    Returns:
        图片 URL 列表
    """
    if not multimedia_json:
        return []

    try:
        multimedia = json.loads(multimedia_json)
        if not isinstance(multimedia, list):
            return []

        image_paths = []
        for item in multimedia:
            if isinstance(item, dict) and item.get('type') == 'image':
                subtype = item.get('subtype', '')
                if subtype == image_type:
                    url = item.get('url', '')
                    if url:
                        image_paths.append(url)

        return image_paths
    except (json.JSONDecodeError, TypeError):
        return []


def main():
    parser = argparse.ArgumentParser(
        description='筛选多模态文章，建立图片索引表'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--image-type', '-t',
        default='jumbo',
        help='图片类型 (默认: jumbo)'
    )
    parser.add_argument(
        '--table-name',
        default=None,
        help='自定义表名 (必须以 mm_ 开头，默认: mm_{image_type})'
    )

    args = parser.parse_args()

    db_path = Path(args.index_db)
    image_type = args.image_type

    # 确定表名
    if args.table_name:
        table_name = args.table_name
        if not table_name.startswith('mm_'):
            raise ValueError(f"表名必须以 'mm_' 开头: {table_name}")
    else:
        table_name = f"mm_{image_type}"

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    print(f"数据库: {db_path}")
    print(f"图片类型: {image_type}")
    print(f"目标表: {table_name}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    MMArticleClass = create_mm_table_class(table_name)

    # 删除旧表（如果存在）并创建新表
    print(f"创建表 {table_name}...")
    with engine.connect() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {table_name}"))
        conn.commit()
    MMArticleClass.__table__.create(engine)

    # 统计 raw 表总数
    total_articles = session.query(RawArticle).count()
    print(f"raw 表共 {total_articles:,} 条记录")
    print()

    # 遍历 raw 表，筛选并插入
    print("筛选多模态文章...")

    articles_with_images = 0
    total_images = 0
    records = []

    for article in tqdm(session.query(RawArticle).yield_per(1000), total=total_articles, desc="处理中"):
        image_paths = extract_images_from_multimedia(article.multimedia, image_type)

        if image_paths:
            articles_with_images += 1
            for path in image_paths:
                records.append(MMArticleClass(
                    article_id=article._id,
                    image_path=path
                ))
                total_images += 1

    # 批量插入所有数据
    if records:
        session.bulk_save_objects(records)
        session.commit()

    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  总文章数:           {total_articles:>10,}")
    print(f"  含 {image_type} 图片文章:  {articles_with_images:>10,} ({articles_with_images/total_articles*100:.2f}%)")
    print(f"  图片总数:           {total_images:>10,}")
    print("=" * 60)


if __name__ == '__main__':
    main()
