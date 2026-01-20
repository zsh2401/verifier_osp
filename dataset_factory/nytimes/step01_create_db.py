#!/usr/bin/env python3
"""
Step 01: 将 NYTimes metadata CSV 导入 SQLite 数据库

用法:
    python -m src.dataset_factory.nytimes.step01_create_db \
        --input nyt-metadata.csv \
        --out nytimes.db
"""

import argparse
import ast
import json
import csv
import sys
from pathlib import Path

from tqdm import tqdm

from .db import RawArticle, init_db, get_session

# 增加 CSV 字段大小限制
csv.field_size_limit(sys.maxsize)


def parse_python_literal_to_json(value: str) -> str:
    """
    将 Python 字面量字符串转换为 JSON 字符串

    例如: "{'main': 'Title'}" -> '{"main": "Title"}'
    """
    if not value or value.strip() == '':
        return json.dumps(None)

    try:
        # 使用 ast.literal_eval 解析 Python 字面量
        parsed = ast.literal_eval(value)
        # 转换为 JSON 字符串
        return json.dumps(parsed, ensure_ascii=False)
    except (ValueError, SyntaxError) as e:
        # 解析失败，返回原始值包装为 JSON 字符串
        print(f"Warning: Failed to parse value: {value[:100]}... Error: {e}")
        return json.dumps(value)


def process_csv_row(row: dict) -> dict:
    """处理单行 CSV 数据，转换需要的字段"""
    # 需要转换的字段
    fields_to_convert = ['multimedia', 'headline', 'keywords', 'byline']
    # 数值字段
    float_fields = ['print_page', 'word_count']

    processed = {}
    for key, value in row.items():
        if key in fields_to_convert:
            processed[key] = parse_python_literal_to_json(value)
        elif key in float_fields:
            # 尝试转换为浮点数，失败则设为 None
            if value and value.strip():
                try:
                    processed[key] = float(value)
                except (ValueError, TypeError):
                    processed[key] = None
            else:
                processed[key] = None
        else:
            processed[key] = value if value != '' else None

    return processed


def main():
    parser = argparse.ArgumentParser(
        description='将 NYTimes metadata CSV 导入 SQLite 数据库'
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='输入 CSV 文件路径 (如 nyt-metadata.csv)'
    )
    parser.add_argument(
        '--out', '-o',
        required=True,
        help='输出数据库文件路径 (如 nytimes.db)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1000,
        help='批量提交大小 (默认: 1000)'
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.out)

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 检查输出文件是否已存在
    if output_path.exists():
        raise FileExistsError(f"数据库文件已存在: {output_path}")

    # 初始化数据库
    init_db(str(output_path))
    session = get_session(str(output_path))

    print(f"正在读取: {input_path}")
    print(f"输出到: {output_path}")

    # 先统计总行数用于进度条
    with open(input_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f) - 1  # 减去 header

    # 读取 CSV 并插入数据库
    with open(input_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        batch = []
        total_count = 0
        skip_count = 0

        for row in tqdm(reader, total=total_lines, desc="导入中"):
            try:
                processed = process_csv_row(row)
                article = RawArticle(**processed)
                batch.append(article)
                total_count += 1

                if len(batch) >= args.batch_size:
                    try:
                        session.bulk_save_objects(batch)
                        session.commit()
                    except Exception as e:
                        # 批量插入失败，尝试逐条插入
                        session.rollback()
                        for item in batch:
                            try:
                                session.add(item)
                                session.commit()
                            except Exception:
                                session.rollback()
                                skip_count += 1
                    batch = []
            except Exception as e:
                skip_count += 1
                tqdm.write(f"跳过记录: {str(e)[:100]}")

        # 处理剩余的记录
        if batch:
            try:
                session.bulk_save_objects(batch)
                session.commit()
            except Exception:
                session.rollback()
                for item in batch:
                    try:
                        session.add(item)
                        session.commit()
                    except Exception:
                        session.rollback()
                        skip_count += 1

    session.close()
    print(f"完成! 共导入 {total_count - skip_count} 条记录到 {output_path}")
    if skip_count > 0:
        print(f"跳过 {skip_count} 条记录")


if __name__ == '__main__':
    main()
