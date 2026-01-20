#!/usr/bin/env python3
"""
数据库初始化工具（将清洗后的数据转换为标注数据库）

将 wash 步骤的输出（CSV + 图片）转换为 LLM 标注程序需要的格式：
- index.csv → index.db（SQLite 数据库，包含 status 状态机）
- images/ → images/（复制图片文件夹）

使用方法:
    python -m src.dataset_factory.nytimes.step5_optional_init_db \\
        --input-washed-dir /path/to/washed \\
        --out-dir /path/to/label
"""

from pathlib import Path
from typing import Tuple, Any, Optional
import pandas as pd
import sqlite3
import ast
import json
import argparse
import sys
import shutil


def convert_ast_to_json(value: Any) -> Optional[str]:
    """
    尝试将 AST 字符串格式转换为 JSON 格式

    Args:
        value: 原始值

    Returns:
        str: JSON 字符串，如果转换失败则返回原始字符串
    """
    # 如果是 NaN 或不是字符串，直接返回
    if pd.isna(value) or not isinstance(value, str):
        return None if pd.isna(value) else str(value)

    # 尝试解析 AST 格式
    try:
        # 使用 ast.literal_eval 安全地解析 Python 字面量
        parsed = ast.literal_eval(value)
        # 转换为 JSON 字符串
        return json.dumps(parsed, ensure_ascii=False)
    except (ValueError, SyntaxError, TypeError):
        # 如果解析失败，返回原始字符串
        return value


def init_database(db_path: Path, csv_path: Path) -> Tuple[int, int]:
    """
    初始化 SQLite 数据库，从 CSV 导入数据（保留所有原始列）

    数据库结构：
    - id: 主键（自增）
    - [原始 CSV 的所有列]: TEXT 类型
    - label: TEXT（标注结果，初始为 NULL）
    - status: TEXT（任务状态，默认 'washed'）

    状态机：
    - 'washed': 待标注（初始状态）
    - 'labeling': 正在标注
    - 'labeled': 标注成功
    - 'label_failed': 标注失败

    Args:
        db_path: 数据库文件路径
        csv_path: CSV 文件路径

    Returns:
        Tuple[int, int]: (总记录数, 待处理数)
    """
    # 读取 CSV
    print(f"📖 读取 CSV: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"   记录数: {len(df):,}")
    print()

    # 获取 CSV 的所有列名
    csv_columns = df.columns.tolist()

    # 连接数据库
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # 动态构建 CREATE TABLE 语句
    # 保留所有原始列（TEXT 类型），然后添加 label, label_ab_and_lede, status, labeled_llm_model
    column_defs = ['id INTEGER PRIMARY KEY AUTOINCREMENT']
    column_defs.extend([f'"{col}" TEXT' for col in csv_columns])
    column_defs.append('label TEXT')  # 仅摘要模式的标注结果
    column_defs.append('label_ab_and_lede TEXT')  # 摘要+导语模式的标注结果
    column_defs.append("status TEXT DEFAULT 'washed'")
    column_defs.append('labeled_llm_model TEXT')  # 记录使用的模型

    create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS images (
            {', '.join(column_defs)}
        )
    """

    print("🏗️  创建数据库表...")
    cursor.execute(create_table_sql)
    print(f"   表结构: images")
    print(f"   原始列数: {len(csv_columns)}")
    print(f"   列名: {', '.join(csv_columns[:5])}{'...' if len(csv_columns) > 5 else ''}")
    print(f"   扩展列:")
    print(f"     - label (TEXT): 仅摘要模式的标注结果")
    print(f"     - label_ab_and_lede (TEXT): 摘要+导语模式的标注结果")
    print(f"     - status (TEXT DEFAULT 'washed'): 任务状态")
    print(f"     - labeled_llm_model (TEXT): 使用的模型名称")
    print()

    # 检查是否已有数据
    cursor.execute("SELECT COUNT(*) FROM images")
    existing_count = cursor.fetchone()[0]

    if existing_count > 0:
        print(f"⚠️  数据库已包含 {existing_count:,} 条记录")
        print("   跳过导入（如需重新导入，请删除数据库文件）")
        print()

        # 统计待处理数量
        cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'washed'")
        pending_count = cursor.fetchone()[0]

        conn.close()
        return existing_count, pending_count

    # 导入 CSV 数据
    print(f"📥 导入数据到数据库...")

    # 构建插入语句
    columns_str = ', '.join([f'"{col}"' for col in csv_columns] + ['label', 'label_ab_and_lede', 'status', 'labeled_llm_model'])
    placeholders = ', '.join(['?'] * (len(csv_columns) + 4))
    insert_sql = f"INSERT INTO images ({columns_str}) VALUES ({placeholders})"

    # 批量插入
    for _, row in df.iterrows():
        # 提取所有原始列的值，并尝试转换 AST 格式为 JSON
        values = []
        for col in csv_columns:
            value = row[col]
            # 尝试将 AST 格式转换为 JSON
            converted_value = convert_ast_to_json(value)
            values.append(converted_value)

        # 添加扩展字段（初始值）
        # label（初始为 NULL）、label_ab_and_lede（初始为 NULL）、status（初始为 'washed'）、labeled_llm_model（初始为 NULL）
        values.extend([None, None, 'washed', None])

        cursor.execute(insert_sql, values)

    conn.commit()
    print(f"✅ 已导入 {len(df):,} 条记录到数据库")
    print()

    # 统计待处理数量（status='washed' 表示待标注）
    cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'washed'")
    pending_count = cursor.fetchone()[0]

    # 统计总数
    cursor.execute("SELECT COUNT(*) FROM images")
    total_count = cursor.fetchone()[0]

    conn.close()
    return total_count, pending_count


def copy_images_directory(src_dir: Path, dst_dir: Path) -> int:
    """
    复制图片目录

    Args:
        src_dir: 源图片目录
        dst_dir: 目标图片目录

    Returns:
        int: 复制的文件数量
    """
    if not src_dir.exists():
        print(f"⚠️  源图片目录不存在: {src_dir}")
        return 0

    print(f"📦 复制图片目录...")
    print(f"   源: {src_dir}")
    print(f"   目标: {dst_dir}")

    # 如果目标已存在，先删除
    if dst_dir.exists():
        print(f"   目标已存在，覆盖")
        shutil.rmtree(dst_dir)

    # 复制整个目录
    shutil.copytree(src_dir, dst_dir)

    # 统计文件数量
    file_count = sum(1 for _ in dst_dir.rglob('*') if _.is_file())
    print(f"✅ 已复制 {file_count:,} 个文件")
    print()

    return file_count


def main():
    parser = argparse.ArgumentParser(
        description='数据库初始化工具（将清洗后的数据转换为标注数据库）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本用法
  python -m src.dataset_factory.nytimes.step5_optional_init_db \\
      --input-washed-dir /path/to/output/tmp/washed \\
      --out-dir /path/to/output/tmp/label

  # 输入目录结构（wash 步骤的输出）:
  /path/to/output/tmp/washed/
  ├── index.csv       # 清洗后的数据
  └── images/         # 清洗后的图片

  # 输出目录结构（label 步骤的输入）:
  /path/to/output/tmp/label/
  ├── index.db        # SQLite 数据库（包含 status 状态机）
  └── images/         # 图片（从输入复制）

  # 之后可以使用 step5_label.py 进行标注:
  python -m src.dataset_factory.nytimes.step5_label \\
      --index-db /path/to/output/tmp/label/index.db \\
      --images-dir /path/to/output/tmp/label/images \\
      --workers 4
        """
    )

    parser.add_argument(
        '--input-washed-dir',
        type=str,
        required=True,
        help='输入目录（wash 步骤的输出，包含 index.csv 和 images/）'
    )
    parser.add_argument(
        '--out-dir',
        type=str,
        required=True,
        help='输出目录（将创建 index.db 和 images/）'
    )

    args = parser.parse_args()

    # 解析路径
    input_washed_dir = Path(args.input_washed_dir)
    out_dir = Path(args.out_dir)

    # 检查输入目录
    if not input_washed_dir.exists():
        print(f"❌ 错误: 输入目录不存在: {input_washed_dir}")
        sys.exit(1)

    input_csv = input_washed_dir / 'index.csv'
    if not input_csv.exists():
        print(f"❌ 错误: 输入 CSV 不存在: {input_csv}")
        sys.exit(1)

    input_images = input_washed_dir / 'images'
    if not input_images.exists():
        print(f"⚠️  警告: 输入图片目录不存在: {input_images}")
        print("   将继续创建数据库，但不会复制图片")
        print()

    # 创建输出目录
    out_dir.mkdir(parents=True, exist_ok=True)
    out_db = out_dir / 'index.db'
    out_images = out_dir / 'images'

    print("=" * 80)
    print("🏗️  数据库初始化工具")
    print("=" * 80)
    print(f"📂 输入目录: {input_washed_dir}")
    print(f"   CSV: {input_csv}")
    print(f"   图片: {input_images}")
    print(f"📂 输出目录: {out_dir}")
    print(f"   数据库: {out_db}")
    print(f"   图片: {out_images}")
    print("=" * 80)
    print()

    # 1️⃣ 初始化数据库
    total_count, pending_count = init_database(out_db, input_csv)

    # 2️⃣ 复制图片目录
    if input_images.exists():
        file_count = copy_images_directory(input_images, out_images)
    else:
        file_count = 0
        print("⚠️  跳过图片复制（源目录不存在）")
        print()

    # 3️⃣ 打印总结
    print("=" * 80)
    print("✅ 初始化完成")
    print("=" * 80)
    print(f"📊 数据库统计")
    print(f"   总记录数: {total_count:,}")
    print(f"   待处理数: {pending_count:,}")
    print(f"   已处理数: {total_count - pending_count:,}")
    print()
    print(f"📂 输出目录: {out_dir}")
    print(f"   数据库: {out_db}")
    if file_count > 0:
        print(f"   图片: {out_images} ({file_count:,} 个文件)")
    print()
    print("🏷️  下一步: 运行 step5_label.py 进行标注")
    print(f"   python -m src.dataset_factory.nytimes.step5_label \\")
    print(f"       --index-db {out_db} \\")
    print(f"       --images-dir {out_images} \\")
    print(f"       --workers 4")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()
