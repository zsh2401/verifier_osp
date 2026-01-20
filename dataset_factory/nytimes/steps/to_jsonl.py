#!/usr/bin/env python3
"""
步骤 1: 转换为 JSONL 格式

从 CSV 转换为 JSONL 格式（不做采样，全量转换）
"""

import csv
import json
import ast
from pathlib import Path
from tqdm import tqdm


def to_jsonl(
    input_csv: Path,
    output_dir: Path
) -> Path:
    """
    转换 CSV 为 JSONL 格式

    Args:
        input_csv: 输入 CSV 文件路径
        output_dir: 输出根目录

    Returns:
        Path: 输出 JSONL 文件路径 (output_dir/tmp/as_jsonl/index.jsonl)
    """

    # 输出路径
    tmp_dir = output_dir / 'tmp'
    jsonl_dir = tmp_dir / 'as_jsonl'
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = jsonl_dir / 'index.jsonl'

    # 检查缓存
    if output_jsonl.exists():
        print("=" * 80)
        print("📝 步骤 1: 转换为 JSONL 格式")
        print("=" * 80)
        print(f"✅ 缓存已存在，跳过执行")
        print(f"📂 输出: {output_jsonl}")
        print("=" * 80)
        print()
        return output_jsonl

    print("=" * 80)
    print("📝 步骤 1: 转换为 JSONL 格式")
    print("=" * 80)
    print(f"📂 输入: {input_csv}")
    print(f"📂 输出: {output_jsonl}")
    print()

    # 设置 CSV 字段大小限制
    csv.field_size_limit(10 * 1024 * 1024)

    # 读取全部数据
    print("📖 读取 CSV...")
    records = []
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, desc="读取", unit="条"):
            records.append(row)

    print(f"✅ 共读取 {len(records):,} 条记录")

    # 写入 JSONL
    print(f"\n💾 写入 JSONL...")
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for record in tqdm(records, desc="写入", unit="条"):
            # 解析 multimedia 字段（使用 ast.literal_eval 支持 Python 字典格式）
            multimedia_str = record.get('multimedia', '').strip()
            if multimedia_str and multimedia_str != '[]':
                try:
                    # 先尝试 JSON 格式
                    record['multimedia'] = json.loads(multimedia_str)
                except json.JSONDecodeError:
                    try:
                        # 如果失败，尝试 Python 字面量格式（单引号）
                        record['multimedia'] = ast.literal_eval(multimedia_str)
                    except (ValueError, SyntaxError):
                        record['multimedia'] = []
            else:
                record['multimedia'] = []

            # 解析其他 JSON 字段
            for field in ['headline', 'byline', 'keywords']:
                field_str = record.get(field, '').strip()
                if field_str:
                    try:
                        # 先尝试 JSON
                        record[field] = json.loads(field_str)
                    except json.JSONDecodeError:
                        try:
                            # 再尝试 Python 字面量
                            record[field] = ast.literal_eval(field_str)
                        except (ValueError, SyntaxError):
                            pass

            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print()
    print("=" * 80)
    print("📊 转换统计")
    print("=" * 80)
    print(f"  输出记录数:     {len(records):>10,}")
    print(f"  输出文件:       {output_jsonl}")
    print("=" * 80)
    print()

    return output_jsonl


if __name__ == "__main__":
    # 测试
    input_csv = Path(".cache/nytimes/only-multi-modal.csv")
    output = to_jsonl(input_csv)
    print(f"✅ 输出: {output}")
