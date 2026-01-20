#!/usr/bin/env python3
"""
Migrate Label: 从旧数据库迁移标注结果到新数据库

从 step5_label.py 生成的数据库中提取 status='labeled' 的记录，迁移到新的 MMLLabel 表

用法:
    python -m src.dataset_factory.nytimes.migrate_label \
        --index-db nytimes.db \
        --old-db old_label/index.db \
        --out-table mml_migrated
"""

import argparse
import sqlite3
from pathlib import Path

from tqdm import tqdm
from sqlalchemy import text

from .db import get_engine, get_session, create_mml_table_class


def main():
    parser = argparse.ArgumentParser(
        description='从旧数据库迁移标注结果到新数据库'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='新数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--old-db', '-o',
        required=True,
        help='旧数据库文件路径 (step5_label.py 生成的 index.db)'
    )
    parser.add_argument(
        '--out-table', '-t',
        required=True,
        help='输出表名 (必须以 mml_ 开头)'
    )

    args = parser.parse_args()

    new_db_path = Path(args.index_db)
    old_db_path = Path(args.old_db)
    out_table = args.out_table

    if not new_db_path.exists():
        raise FileNotFoundError(f"新数据库文件不存在: {new_db_path}")

    if not old_db_path.exists():
        raise FileNotFoundError(f"旧数据库文件不存在: {old_db_path}")

    if not out_table.startswith('mml_'):
        raise ValueError(f"输出表名必须以 'mml_' 开头: {out_table}")

    print(f"新数据库: {new_db_path}")
    print(f"旧数据库: {old_db_path}")
    print(f"输出表: {out_table}")
    print()

    # 连接旧数据库
    print("读取旧数据库...")
    old_conn = sqlite3.connect(str(old_db_path))
    old_conn.row_factory = sqlite3.Row
    old_cursor = old_conn.cursor()

    # 查询 status='labeled' 的记录
    old_cursor.execute("""
        SELECT _id, label_ab_and_lede, labeled_llm_model
        FROM images
        WHERE status = 'labeled' AND label_ab_and_lede IS NOT NULL
    """)

    old_records = old_cursor.fetchall()
    total_old = len(old_records)
    print(f"旧数据库中找到 {total_old:,} 条 status='labeled' 的记录")
    old_conn.close()

    if total_old == 0:
        print("没有可迁移的记录")
        return

    # 连接新数据库
    engine = get_engine(str(new_db_path))
    session = get_session(str(new_db_path))

    # 动态创建 ORM 类
    MMLLabelClass = create_mml_table_class(out_table)

    # 删除旧表（如果存在）并创建新表
    print(f"\n创建表 {out_table}...")
    with engine.connect() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {out_table}"))
        conn.commit()
    MMLLabelClass.__table__.create(engine)

    # 迁移数据
    print("\n迁移数据...")
    migrated = 0
    skipped = 0
    records = []

    for row in tqdm(old_records, desc="处理中"):
        try:
            article_id = row['_id']
            label = row['label_ab_and_lede']
            model = row['labeled_llm_model']

            if not article_id or not label:
                skipped += 1
                continue

            # 创建新记录（image_path 留空）
            records.append(MMLLabelClass(
                article_id=article_id,
                image_path=None,
                label=label,
                model=model,
                task_status='labeled'
            ))
            migrated += 1

        except Exception as e:
            skipped += 1
            tqdm.write(f"跳过记录: {str(e)[:100]}")

    # 批量插入
    if records:
        print(f"\n插入 {len(records):,} 条记录到 {out_table}...")
        session.bulk_save_objects(records)
        session.commit()

    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  旧数据库记录数:     {total_old:>10,}")
    print(f"  成功迁移:           {migrated:>10,} ({migrated/total_old*100:.2f}%)")
    print(f"  跳过:               {skipped:>10,}")
    print("=" * 60)


if __name__ == '__main__':
    main()
