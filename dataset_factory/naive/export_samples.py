#!/usr/bin/env python3
"""
从数据库导出样本到统一 Sample 格式

将 MML 标注表中的数据导出为 olbench/samples.py 定义的 Sample 格式，
用于后续的 V5 数据集生成等流程。

使用方法:
    python -m src.dataset_factory.naive.export_samples \
        --index-db dataset/NAIVE/index.db \
        --in-table mml_jumbo_labeled \
        --output samples.json

输出格式:
    [
      {
        "id": "mml_jumbo_labeled_1",
        "text": "Article abstract...\nLead paragraph...",
        "image": "dataset/NAIVE/media/images/xxx.jpg",
        "gold": [...]
      }
    ]
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from tqdm import tqdm

from src.dataset_factory.naive.db import (
    get_session,
    RawArticle,
    create_mml_table_class,
)
from src.olbench.samples import Sample, save_samples


def is_gemini_model(model_name: str) -> bool:
    """检查是否是 Gemini 模型"""
    if not model_name:
        return False
    return 'gemini' in model_name.lower()


def convert_gemini_bbox(bbox: List[int], img_width: int, img_height: int) -> List[int]:
    """将 Gemini 的 [0, 1000] 坐标转为实际像素"""
    x1, y1, x2, y2 = bbox
    return [
        int(x1 * img_width / 1000),
        int(y1 * img_height / 1000),
        int(x2 * img_width / 1000),
        int(y2 * img_height / 1000)
    ]


def convert_events_bbox(events: List[Dict], img_width: int, img_height: int) -> List[Dict]:
    """转换事件列表中所有 bbox 坐标 (Gemini [0,1000] -> 实际像素)"""
    events = copy.deepcopy(events)  # 避免修改原始数据

    for event in events:
        for arg in event.get("arguments", []):
            vg = arg.get("visual_grounding")
            if vg and "bbox" in vg:
                vg["bbox"] = convert_gemini_bbox(vg["bbox"], img_width, img_height)

    return events


def export_samples(
    db_path: str,
    table_name: str,
    output_path: str,
    limit: Optional[int] = None,
    image_prefix: str = "dataset/NAIVE/media"
) -> List[Sample]:
    """
    从数据库导出样本

    Args:
        db_path: 数据库路径
        table_name: MML 表名 (如 mml_jumbo_labeled)
        output_path: 输出文件路径
        limit: 限制导出数量
        image_prefix: 图片路径前缀

    Returns:
        导出的样本列表
    """
    session = get_session(db_path)
    MMLTable = create_mml_table_class(table_name)

    # 查询已标注的样本
    query = session.query(MMLTable, RawArticle).join(
        RawArticle, MMLTable.article_id == RawArticle._id
    ).filter(MMLTable.task_status == 'labeled')

    if limit:
        query = query.limit(limit)

    # 获取所有结果用于进度条
    results = query.all()

    samples = []
    skipped_no_image = 0
    skipped_image_not_found = 0
    skipped_invalid_json = 0

    for mml, raw in tqdm(results, desc="导出样本", unit="个"):
        # 跳过空图片
        if not mml.image_path:
            skipped_no_image += 1
            continue

        # 构建图片路径
        image_path = mml.image_path
        if not image_path.startswith(image_prefix):
            image_path = f"{image_prefix}/{image_path}"

        # 验证图片文件存在
        if not Path(image_path).exists():
            skipped_image_not_found += 1
            continue

        # 解析 label JSON
        try:
            label_data = json.loads(mml.label) if mml.label else {}
            events = label_data.get("events", [])
        except json.JSONDecodeError:
            skipped_invalid_json += 1
            continue  # 跳过无效 JSON

        # BBox 反归一化处理 (Gemini [0,1000] -> 实际像素)
        if is_gemini_model(mml.model) and events:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
            events = convert_events_bbox(events, img_width, img_height)

        # 构建文本
        text_parts = []
        if raw.abstract:
            text_parts.append(raw.abstract)
        if raw.lead_paragraph:
            text_parts.append(raw.lead_paragraph)
        text = "\n".join(text_parts)

        # 创建 Sample
        sample = Sample(
            id=f"{table_name}_{mml.id}",
            text=text,
            image=image_path,
            gold=events
        )
        samples.append(sample)

    # 输出统计
    print(f"跳过 {skipped_no_image} 个无图片样本")
    print(f"跳过 {skipped_image_not_found} 个图片不存在样本")
    print(f"跳过 {skipped_invalid_json} 个无效 JSON 样本")

    # 确定输出格式
    output_format = "jsonl" if output_path.endswith(".jsonl") else "json"

    # 保存
    save_samples(samples, output_path, format=output_format)
    session.close()

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="从数据库导出样本到 Sample 格式"
    )
    parser.add_argument(
        "--index-db", required=True,
        help="数据库路径"
    )
    parser.add_argument(
        "--in-table", required=True,
        help="MML 表名 (如 mml_jumbo_labeled)"
    )
    parser.add_argument(
        "--output", required=True,
        help="输出文件路径 (.json 或 .jsonl)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="限制导出数量"
    )
    parser.add_argument(
        "--image-prefix", default="dataset/NAIVE/media",
        help="图片路径前缀 (默认: dataset/NAIVE/media)"
    )

    args = parser.parse_args()

    # 验证表名
    if not args.in_table.startswith("mml_"):
        print(f"错误: 表名必须以 'mml_' 开头: {args.in_table}")
        return 1

    # 验证数据库存在
    if not Path(args.index_db).exists():
        print(f"错误: 数据库文件不存在: {args.index_db}")
        return 1

    # 导出
    samples = export_samples(
        db_path=args.index_db,
        table_name=args.in_table,
        output_path=args.output,
        limit=args.limit,
        image_prefix=args.image_prefix
    )

    print(f"导出完成: {len(samples)} 个样本 → {args.output}")
    return 0


if __name__ == "__main__":
    exit(main())
