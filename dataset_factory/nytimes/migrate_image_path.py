#!/usr/bin/env python3
"""
Migrate Image Path: 从源表迁移 image_path 到目标表

根据 article_id 匹配，将源表的 image_path 复制到目标表

用法:
    python -m src.dataset_factory.nytimes.migrate_image_path \
        --index-db nytimes.db \
        --src-table mm_jumbo \
        --dest-table mml_labeled
"""

import argparse
from pathlib import Path

from tqdm import tqdm
from sqlalchemy import text

from .db import get_engine, get_session


def main():
    parser = argparse.ArgumentParser(
        description='从源表迁移 image_path 到目标表'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--src-table', '-s',
        required=True,
        help='源表名 (如 mm_jumbo)'
    )
    parser.add_argument(
        '--dest-table', '-t',
        required=True,
        help='目标表名 (如 mml_labeled)'
    )

    args = parser.parse_args()

    db_path = Path(args.index_db)
    src_table = args.src_table
    dest_table = args.dest_table

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    print(f"数据库: {db_path}")
    print(f"源表: {src_table}")
    print(f"目标表: {dest_table}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 验证表存在
    with engine.connect() as conn:
        # 检查源表
        result = conn.execute(text(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{src_table}'"))
        if not result.fetchone():
            raise ValueError(f"源表不存在: {src_table}")

        # 检查目标表
        result = conn.execute(text(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{dest_table}'"))
        if not result.fetchone():
            raise ValueError(f"目标表不存在: {dest_table}")

    # 读取目标表的所有记录
    print("读取目标表...")
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT id, article_id FROM {dest_table}"))
        dest_records = result.fetchall()

    total = len(dest_records)
    print(f"目标表共 {total:,} 条记录")
    print()

    # 构建源表的 article_id -> image_path 映射
    print("构建源表映射...")
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT article_id, image_path FROM {src_table}"))
        src_mapping = {row[0]: row[1] for row in result.fetchall()}

    print(f"源表共 {len(src_mapping):,} 条记录")
    print()

    # 更新目标表
    print("更新目标表...")
    updated = 0
    not_found = 0

    with engine.connect() as conn:
        for record in tqdm(dest_records, desc="处理中"):
            record_id = record[0]
            article_id = record[1]

            # 在源表映射中查找
            if article_id in src_mapping:
                image_path = src_mapping[article_id]
                conn.execute(
                    text(f"UPDATE {dest_table} SET image_path = :image_path WHERE id = :id"),
                    {'image_path': image_path, 'id': record_id}
                )
                updated += 1
            else:
                not_found += 1

        conn.commit()

    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  目标表记录数:       {total:>10,}")
    print(f"  成功更新:           {updated:>10,} ({updated/total*100:.2f}%)")
    print(f"  未找到匹配:         {not_found:>10,} ({not_found/total*100:.2f}%)")
    print("=" * 60)


if __name__ == '__main__':
    main()
