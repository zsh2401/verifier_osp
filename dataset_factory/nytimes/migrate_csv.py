#!/usr/bin/env python3
"""
Migrate CSV: 从 CSV 子集迁移到 MMArticle 表

从 nyt-metadata 的子集 CSV 中读取 _id，验证其在 raw 表中存在，然后插入到 mm_* 表

用法:
    python -m src.dataset_factory.nytimes.migrate_csv \
        --index-db nytimes.db \
        --input-partial-csv dataset/nytimes20k/tmp/even_picked/index.csv \
        --out-table mm_migrated
"""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm
from sqlalchemy import text

from .db import get_engine, get_session, create_mm_table_class, RawArticle

# 增加 CSV 字段大小限制
csv.field_size_limit(sys.maxsize)


def main():
    parser = argparse.ArgumentParser(
        description='从 CSV 子集迁移到 MMArticle 表'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--input-partial-csv', '-i',
        required=True,
        help='输入 CSV 文件路径 (nyt-metadata 子集)'
    )
    parser.add_argument(
        '--out-table', '-o',
        required=True,
        help='输出表名 (必须以 mm_ 开头)'
    )

    args = parser.parse_args()

    db_path = Path(args.index_db)
    csv_path = Path(args.input_partial_csv)
    out_table = args.out_table

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 文件不存在: {csv_path}")

    if not out_table.startswith('mm_'):
        raise ValueError(f"输出表名必须以 'mm_' 开头: {out_table}")

    print(f"数据库: {db_path}")
    print(f"CSV: {csv_path}")
    print(f"输出表: {out_table}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    MMArticleClass = create_mm_table_class(out_table)

    # 删除旧表（如果存在）并创建新表
    print(f"创建表 {out_table}...")
    with engine.connect() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {out_table}"))
        conn.commit()
    MMArticleClass.__table__.create(engine)

    # 统计 CSV 总行数
    print("统计 CSV 行数...")
    with open(csv_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f) - 1  # 减去 header

    print(f"CSV 共 {total_lines:,} 条记录")
    print()

    # 读取 CSV 并验证 article_id
    print("处理 CSV...")
    found_in_db = 0
    not_found = 0
    records = []

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in tqdm(reader, total=total_lines, desc="处理中"):
            try:
                article_id = row.get('_id', '').strip()

                if not article_id:
                    not_found += 1
                    tqdm.write(f"跳过: 空 _id")
                    continue

                # 验证 article_id 是否在 raw 表中存在
                exists = session.query(RawArticle).filter(RawArticle._id == article_id).first()

                if exists:
                    found_in_db += 1
                    # 创建 MMArticle 记录（image_path 暂时为空）
                    records.append(MMArticleClass(
                        article_id=article_id,
                        image_path=''  # 占位，后续可通过其他步骤填充
                    ))
                else:
                    not_found += 1
                    tqdm.write(f"跳过: {article_id} 不在 raw 表中")

            except Exception as e:
                not_found += 1
                tqdm.write(f"跳过记录: {str(e)[:100]}")

    # 批量插入所有数据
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
    print(f"  CSV 总记录数:       {total_lines:>10,}")
    print(f"  在 raw 表中找到:    {found_in_db:>10,} ({found_in_db/total_lines*100:.2f}%)")
    print(f"  未找到/跳过:        {not_found:>10,} ({not_found/total_lines*100:.2f}%)")
    print("=" * 60)


if __name__ == '__main__':
    main()
