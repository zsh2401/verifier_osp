"""
CMMEvents 数据集转换脚本

将 CMMEvents 中文多模态事件数据集转换为项目的 EventList 格式。

使用方法:
    python -m src.dataset_factory.cmmevents.convert \
        --text dataset/CMMEvents/annotation_text.json \
        --image dataset/CMMEvents/annotation_image.json \
        --output dataset/CMMEvents/converted.jsonl
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .mappings import get_event_type, get_role, IMAGE_ROLE_MAP


def extract_image_id(sample_id: str) -> str:
    """
    从样本 ID 提取图像 ID

    样本 ID 格式: "scoring_xxx.jpg"
    图像注解 ID 格式: "verb_xxx.jpg"

    Args:
        sample_id: 如 "scoring_5f640028e4b0241a38661adc.jpg"

    Returns:
        base_id: 如 "5f640028e4b0241a38661adc"
    """
    # 移除 "scoring_" 前缀和 ".jpg" 后缀
    match = re.match(r"scoring_(.+)\.jpg", sample_id)
    if match:
        return match.group(1)
    # 如果格式不匹配，返回原始 ID
    return sample_id.replace("scoring_", "").replace(".jpg", "")


def find_image_annotation(base_id: str, image_data: Dict) -> Optional[Dict]:
    """
    在图像注解数据中查找对应的标注

    Args:
        base_id: 图像 base ID
        image_data: annotation_image.json 的内容

    Returns:
        对应的图像注解字典，如果未找到则返回 None
    """
    # 尝试不同的键格式
    for key in image_data:
        if base_id in key:
            return image_data[key]
    return None


def compute_offset(
    text: str,
    arg_text: str,
    start_index: Any
) -> Optional[List[int]]:
    """
    计算论元在文本中的偏移量

    Args:
        text: 完整文本
        arg_text: 论元文本
        start_index: 起始索引，可能是 int 或 "des"

    Returns:
        [start, end] 偏移量，如果无法计算则返回 None
    """
    # "des" 表示来自 description 字段
    if start_index == "des" or start_index is None:
        return None

    try:
        start = int(start_index)
        end = start + len(arg_text)
        return [start, end]
    except (ValueError, TypeError):
        return None


def get_visual_grounding(
    image_annotation: Optional[Dict],
    role: str,
    chinese_role: str
) -> Optional[Dict]:
    """
    获取论元的视觉定位信息

    Args:
        image_annotation: 图像注解数据
        role: 英文角色名
        chinese_role: 中文角色名（用于调试）

    Returns:
        visual_grounding 字典，包含 bbox 和 confidence
    """
    if image_annotation is None:
        return None

    bb = image_annotation.get("bb", {})
    if not bb:
        return None

    # 尝试匹配角色到 bbox
    # 角色映射关系
    role_to_bb_key = {
        "Subject": ["agent"],
        "Person": ["agent"],
        "Performer": ["agent"],
        "Contestant": ["agent"],
        "Winner": ["agent"],
        "Celebrant": ["agent"],
        "Rescuer": ["agent"],
        "Pickers": ["agent"],
        "Grower": ["agent"],
        "Writer": ["agent"],
        "Painter": ["agent"],
        "Player": ["agent"],
        "Walker": ["agent"],
        "Driver": ["agent"],
        "Transporters": ["agent"],
        "Labourer": ["agent"],
        "Displayer": ["agent"],
        "Diner": ["agent"],
        "Purchaser/Seller": ["agent"],
        "Reader": ["agent"],
        "Introducer": ["agent"],
        "Queuers": ["agent"],
        "Waiter": ["agent"],
        "Extinguishers": ["agent"],
        "Vigilance Unit": ["agent"],
        "Participants": ["agent"],
        "Food": ["food"],
        "Item": ["goods", "item"],
        "Goods": ["goods"],
        "Object": ["item", "goods", "food"],
        "Object of Display": ["item"],
        "Place": ["place"],
        "Instrument": ["tool"],
        "Vehicle": ["vehicle", "tool"],
    }

    bb_keys = role_to_bb_key.get(role, [])

    for bb_key in bb_keys:
        if bb_key in bb:
            bbox = bb[bb_key]
            # 检查 bbox 是否有效（不是 [-1, -1, -1, -1]）
            if bbox and bbox != [-1, -1, -1, -1] and all(x >= 0 for x in bbox):
                return {
                    "bbox": bbox,
                    "confidence": 0.9  # 人工标注，设置较高置信度
                }

    return None


def get_image_path(sample: Dict, image_annotation: Optional[Dict]) -> Optional[str]:
    """
    构建图像文件路径

    Args:
        sample: 样本数据
        image_annotation: 图像注解

    Returns:
        图像相对路径
    """
    sample_id = sample.get("id", "")
    if not sample_id:
        return None

    # CMMEvents 图像目录结构: img/{中文目录}/scoring_{base_id}.jpg
    # 从事件类型推断目录
    event_list = sample.get("event_list", [])
    if event_list:
        event_type = event_list[0].get("event_type", "")
        # 提取子类型（如 "活动类-颁奖类" → "颁奖"）
        if "-" in event_type:
            subtype = event_type.split("-")[1].replace("类", "")
        else:
            subtype = event_type.replace("类", "")

        # 构建路径: img/{subtype}/scoring_{base_id}.jpg
        # 文件名使用原始 sample_id（已经是 scoring_xxx.jpg 格式）
        image_path = f"dataset/CMMEvents/img/{subtype}/{sample_id}"
        return image_path

    return None


def convert_sample(
    sample: Dict,
    image_data: Dict,
    sample_index: int
) -> Dict:
    """
    转换单个样本

    Args:
        sample: CMMEvents 样本数据
        image_data: 图像注解数据
        sample_index: 样本索引（用于生成 event_id）

    Returns:
        转换后的样本字典
    """
    text = sample.get("text", "")
    title = sample.get("title", "")
    sample_id = sample.get("id", f"sample_{sample_index}")

    # 查找对应的图像注解
    base_id = extract_image_id(sample_id)
    image_annotation = find_image_annotation(base_id, image_data)

    # 转换事件列表
    events = []
    for event_idx, event in enumerate(sample.get("event_list", [])):
        # 转换事件类型
        chinese_type = event.get("event_type", "")
        event_class, event_subtype = get_event_type(chinese_type)

        # 转换触发词
        trigger_text = event.get("trigger", "")
        trigger_start = event.get("trigger_start_index", 0)
        try:
            trigger_start = int(trigger_start)
            trigger_offset = [trigger_start, trigger_start + len(trigger_text)]
        except (ValueError, TypeError):
            trigger_offset = [0, len(trigger_text)]

        # 转换论元
        arguments = []
        for arg in event.get("arguments", []):
            chinese_role = arg.get("role", "")
            english_role = get_role(chinese_role)
            entity = arg.get("argument", "")
            arg_start = arg.get("argument_start_index")

            # 计算偏移量
            offset = compute_offset(text, entity, arg_start)

            # 获取视觉定位
            visual_grounding = get_visual_grounding(
                image_annotation,
                english_role,
                chinese_role
            )

            arguments.append({
                "role": english_role,
                "entity": entity,
                "offset": offset,
                "visual_grounding": visual_grounding
            })

        # 构建事件对象
        event_obj = {
            "event_id": f"E{event_idx + 1}",
            "event_class": event_class,
            "event_subtype": event_subtype,
            "trigger": {
                "text": trigger_text,
                "offset": trigger_offset
            },
            "arguments": arguments,
            "event_description": ""  # 可选：后续可用模板填充
        }
        events.append(event_obj)

    # 构建输出样本
    output = {
        "id": sample_id,
        "text": text,
        "title": title,
        "image_path": get_image_path(sample, image_annotation),
        "events": events,
        # 保留原始字段用于调试
        "meta": {
            "source": "CMMEvents",
            "original_id": sample_id,
            "imgcaption": sample.get("imgcaption", ""),
            "description": sample.get("description", "")
        }
    }

    return output


def convert_cmmevents_to_eventlist(
    text_annotation_path: str,
    image_annotation_path: str = None,
    output_path: str = None,
    verbose: bool = False
) -> List[Dict]:
    """
    将 CMMEvents 数据集转换为 EventList 格式

    Args:
        text_annotation_path: annotation_text.json 路径
        image_annotation_path: annotation_image.json 路径（可选）
        output_path: 输出 JSONL 文件路径（可选）
        verbose: 是否打印详细信息

    Returns:
        转换后的样本列表
    """
    # 加载文本注解
    if verbose:
        print(f"Loading text annotations from: {text_annotation_path}")

    with open(text_annotation_path, "r", encoding="utf-8") as f:
        text_data = json.load(f)

    if verbose:
        print(f"  Loaded {len(text_data)} samples")

    # 加载图像注解（可选）
    image_data = {}
    if image_annotation_path and os.path.exists(image_annotation_path):
        if verbose:
            print(f"Loading image annotations from: {image_annotation_path}")

        with open(image_annotation_path, "r", encoding="utf-8") as f:
            image_data = json.load(f)

        if verbose:
            print(f"  Loaded {len(image_data)} image annotations")

    # 转换所有样本
    converted = []
    for idx, sample in enumerate(text_data):
        try:
            converted_sample = convert_sample(sample, image_data, idx)
            converted.append(converted_sample)
        except Exception as e:
            if verbose:
                print(f"Warning: Failed to convert sample {idx}: {e}")

    if verbose:
        print(f"\nConverted {len(converted)} samples")

        # 统计信息
        total_events = sum(len(s["events"]) for s in converted)
        total_args = sum(
            len(e["arguments"])
            for s in converted
            for e in s["events"]
        )
        visual_grounding_count = sum(
            1 for s in converted
            for e in s["events"]
            for a in e["arguments"]
            if a.get("visual_grounding")
        )

        print(f"  Total events: {total_events}")
        print(f"  Total arguments: {total_args}")
        print(f"  Arguments with visual grounding: {visual_grounding_count}")

    # 输出到文件
    if output_path:
        if verbose:
            print(f"\nWriting to: {output_path}")

        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for sample in converted:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        if verbose:
            print(f"  Done!")

    return converted


def main():
    parser = argparse.ArgumentParser(
        description="Convert CMMEvents dataset to EventList format"
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Path to annotation_text.json"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to annotation_image.json (optional)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL file path"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print verbose output"
    )

    args = parser.parse_args()

    convert_cmmevents_to_eventlist(
        text_annotation_path=args.text,
        image_annotation_path=args.image,
        output_path=args.output,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
