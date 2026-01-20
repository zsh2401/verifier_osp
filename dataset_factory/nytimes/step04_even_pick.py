#!/usr/bin/env python3
"""
Step 04: 时间均匀采样

从 --in-table 中按时间均匀采样 N 条记录，放入 --out-table

用法:
    python -m src.dataset_factory.nytimes.step04_even_pick \
        --index-db nytimes.db \
        --in-table mm_jumbo \
        --num 1000 \
        --out-table mm_sampled
"""

import argparse
from pathlib import Path

from tqdm import tqdm
from sqlalchemy import text

from .db import get_engine, get_session, create_mm_table_class, RawArticle


def main():
    parser = argparse.ArgumentParser(
        description='时间均匀采样'
    )
    parser.add_argument(
        '--index-db', '-d',
        required=True,
        help='数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--in-table', '-i',
        required=True,
        help='输入表名 (如 mm_jumbo)'
    )
    parser.add_argument(
        '--num', '-n',
        type=int,
        required=True,
        help='采样数量'
    )
    parser.add_argument(
        '--out-table', '-o',
        default=None,
        help='输出表名 (必须以 mm_ 开头，默认: {in_table}_sampled)'
    )

    args = parser.parse_args()

    db_path = Path(args.index_db)
    in_table = args.in_table
    n = args.num

    # 确定输出表名
    if args.out_table:
        out_table = args.out_table
    else:
        out_table = f"{in_table}_sampled"

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    if not out_table.startswith('mm_'):
        raise ValueError(f"输出表名必须以 'mm_' 开头: {out_table}")

    print(f"数据库: {db_path}")
    print(f"输入表: {in_table}")
    print(f"输出表: {out_table}")
    print(f"采样数量: {n:,}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    InTableClass = create_mm_table_class(in_table)
    OutTableClass = create_mm_table_class(out_table)

    # 统计输入表总数
    total_records = session.query(InTableClass).count()
    print(f"输入表共 {total_records:,} 条记录")

    if total_records == 0:
        print("输入表为空，无法采样")
        return

    if n >= total_records:
        print(f"请求采样数 ({n:,}) >= 总记录数 ({total_records:,})，使用全部数据")
        n = total_records

    # 读取所有记录并关联 pub_date
    print("\n读取记录并解析时间...")
    records_with_date = []

    for record in tqdm(session.query(InTableClass).all(), desc="读取中"):
        # 获取关联文章的 pub_date
        article = session.query(RawArticle).filter(RawArticle._id == record.article_id).first()
        if article and article.pub_date:
            records_with_date.append({
                'record': record,
                'pub_date': article.pub_date
            })

    print(f"有效记录: {len(records_with_date):,}")

    if len(records_with_date) == 0:
        print("没有有效记录，无法采样")
        return

    # 按时间排序
    print("\n按时间排序...")
    records_with_date.sort(key=lambda x: x['pub_date'])

    # 均匀采样
    print(f"时间均匀采样 {n:,} 条...")
    if n >= len(records_with_date):
        sampled = records_with_date
    else:
        indices = [int(i * (len(records_with_date) - 1) / (n - 1)) for i in range(n)]
        sampled = [records_with_date[i] for i in indices]

    # 打印时间分布
    print(f"\n采样时间范围:")
    print(f"  最早: {sampled[0]['pub_date']}")
    print(f"  最晚: {sampled[-1]['pub_date']}")

    # 统计年份分布
    from collections import Counter
    year_counts = Counter()
    for item in sampled:
        try:
            year = item['pub_date'][:4]  # 提取年份
            year_counts[year] += 1
        except:
            pass

    print(f"\n年份分布:")
    for year in sorted(year_counts.keys()):
        count = year_counts[year]
        bar = "█" * int(count / len(sampled) * 50)
        print(f"  {year}: {count:>4} ({count/len(sampled)*100:>5.2f}%) {bar}")

    # 创建输出表
    print(f"\n创建表 {out_table}...")
    with engine.connect() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {out_table}"))
        conn.commit()
    OutTableClass.__table__.create(engine)

    # 插入采样数据
    print("插入采样数据...")
    new_records = []
    for item in tqdm(sampled, desc="插入中"):
        record = item['record']
        new_records.append(OutTableClass(
            article_id=record.article_id,
            image_path=record.image_path,
            local_path=record.local_path
        ))

    session.bulk_save_objects(new_records)
    session.commit()
    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  输入记录数:     {total_records:>10,}")
    print(f"  输出记录数:     {len(sampled):>10,}")
    print(f"  采样率:         {len(sampled)/total_records*100:>10.2f}%")
    print("=" * 60)


if __name__ == '__main__':
    main()
