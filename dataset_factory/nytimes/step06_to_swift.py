#!/usr/bin/env python3
"""
将标注数据转换为 Swift 训练格式，并自动划分 train/val/test 数据集

工作流程：
1. 读取所有 status='labeled' 的条目
2. 随机打乱并按比例划分 train/val/test (默认 8:1:1)
3. 对每个条目调用 to_swift_chat() 生成 Verifier 训练样本（1 正样本 + 3 负样本）
4. 分别写入 train.jsonl / val.jsonl / test.jsonl

使用方法:
    python -m src.dataset_factory.nytimes.step06_to_swift \
        --index-db /path/to/label/index.db \
        --out-dir /path/to/swift_data
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple
import sqlite3
import json
import argparse
import sys
import random
import copy
from collections import defaultdict
from tqdm import tqdm
from PIL import Image

# 导入事件 Schema 定义和提示词
from src.common.event_schema import (
    EventAnnotation,
    Event,
    Trigger,
    Argument,
    VisualGrounding
)
from src.common.prompts import get_labeling_system_prompt as get_system_prompt, get_verifier_system_prompt
from src.common.question4generator import build_question
from src.common.question4verifier import build_verifier_question


# ============================================================================
# Gemini Bounding Box 坐标转换
# ============================================================================

def transform_gemini_bbox(bbox: List[int], image_width: int, image_height: int) -> List[int]:
    """
    将 Gemini 2.0+ 的 bbox 坐标转换为标准像素坐标

    Gemini 格式: [y_min, x_min, y_max, x_max]，缩放到 [0, 1000]
    标准格式: [x1, y1, x2, y2]，实际像素坐标

    Args:
        bbox: Gemini 输出的 bbox [y_min, x_min, y_max, x_max]
        image_width: 原始图片宽度
        image_height: 原始图片高度

    Returns:
        标准格式的 bbox [x1, y1, x2, y2]
    """
    if len(bbox) != 4:
        return bbox

    y_min, x_min, y_max, x_max = bbox

    # 从 [0, 1000] 缩放到实际像素坐标，并转换顺序
    x1 = int(x_min * image_width / 1000)
    y1 = int(y_min * image_height / 1000)
    x2 = int(x_max * image_width / 1000)
    y2 = int(y_max * image_height / 1000)

    return [x1, y1, x2, y2]


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """获取图片尺寸，返回 (width, height)"""
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception:
        return (0, 0)


def normalize_events(
    events: List[Dict],
    with_offset: bool = False,
    with_bbox: bool = False,
    model_name: str = None,
    image_path: str = None
) -> List[Dict]:
    """
    规范化事件列表：保留所有事件（包括视觉触发的），可选是否包含定位信息

    Args:
        events: 原始事件列表
        with_offset: 是否包含文本 offset 定位（默认 False）
        with_bbox: 是否包含 visual_grounding/bbox 定位（默认 False）
        model_name: 标注模型名称（用于判断是否需要 Gemini bbox 转换）
        image_path: 图片路径（用于获取尺寸进行 bbox 转换）

    Returns:
        规范化后的事件列表（深拷贝）

    Note:
        视觉触发的事件本身会保留，只是根据参数决定是否包含 bbox/offset 定位信息
    """
    normalized = copy.deepcopy(events)

    # 如果需要保留 bbox 且是 Gemini 模型，先进行 bbox 坐标转换
    if with_bbox and model_name and 'gemini' in model_name.lower() and image_path:
        width, height = get_image_dimensions(image_path)
        if width > 0 and height > 0:
            for event in normalized:
                for arg in event.get('arguments', []):
                    vg = arg.get('visual_grounding')
                    if vg and 'bbox' in vg:
                        vg['bbox'] = transform_gemini_bbox(vg['bbox'], width, height)

    for event in normalized:
        # 处理 trigger 的 offset
        trigger = event.get('trigger', {})
        if isinstance(trigger, dict) and not with_offset:
            trigger.pop('offset', None)

        # 处理 arguments
        for arg in event.get('arguments', []):
            if not with_offset:
                arg.pop('offset', None)
            if not with_bbox:
                arg.pop('visual_grounding', None)

    return normalized


# ============================================================================
# 补充提示词（针对特定任务）
# ============================================================================

SYSTEM_PROMPT_TRIGGER = """You are a multimodal event extraction assistant. Your task is to identify the trigger word for a given event type.

**Trigger Rules**:
- Select core action words (verbs or nouns) that indicate the event
- The trigger should be a word or short phrase from the text
- Provide the text offset [start, end] for the trigger word

**18 Event Classes and Subtypes**:
Activity(Meeting,Performance,Competition,Parade,Awarded,Celebration,Memorial), Agriculture(Picking,Planting), Business(Start-Org,End-Org,Merge-Org,Declare-Bankruptcy), Communication(Conversation,Reading,Introduction,Meet,Phone-Write), Exhibition(Presenting,Bloom), Gathering(Gathering,Queuing,Waiting), Justice(Arrest-Jail,Trial,Sentence,Release-Parole,Charge-Indict,Sue,Convict,Execute,Fine,Appeal), Life(Be-Born,Marry,Divorce,Injure,Die), Lifestyle(Eating,Trading,Playing,Leisure), Mobile(Walking,Driving,Transport), Natural Disaster(Natural Disaster), Personnel(Start-Position,End-Position,Nominate,Elect), Public Security(Vigilance,Protest,Attack), Rescue(Rescue,Extinguishing), Transaction(Transfer-Money,Transfer-Ownership), Travel(Photography,Visit), Work(Labour), Writing(Writing,Painting)"""

SYSTEM_PROMPT_ARGUMENT = """You are a multimodal event extraction assistant. Your task is to extract event arguments from both text and image.

**Argument Rules**:
- Each argument has a role (e.g., Agent, Patient, Location, Time)
- Specify the entity text and its source (text offset [start, end] or visual bounding box [x1,y1,x2,y2])
- Visual grounding should include bbox and confidence score (0.0-1.0)
- Extract arguments from both modalities when applicable

IMPORTANT: Do NOT hallucinate information that does not exist in the image or text. Ensure stability and accuracy."""


# ============================================================================
# Verifier 数据集生成（基于 docs/2025-12-18-Verifier数据集构建方案.md）
# ============================================================================

def to_swift_chat(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    将单个标注条目转换为 Verifier 训练样本

    策略：
    - Verifier 接收输入：图片 + 摘要 + Lede + Generator生成的所有events
    - 每个样本生成 4-8 个对话（1 正 + 3-7 负，数量随机）
      1. 正样本：所有事件都正确 → "Correct"
      2+. 负样本：随机选择扰动策略（可重复）
         - 删除一个完整事件（Event Missing）
         - 删除某个事件的某个论元（Argument Missing）
         - 修改某个事件类型（Wrong Event Type）
         - 修改某个论元角色（Wrong Argument Role）

    流程: 每个样本生成函数内部执行 deepcopy -> 策略应用 -> normalize

    Args:
        row: 数据库行

    Returns:
        4-8 个 Verifier 训练样本（包含 messages 和 images）
    """
    swift_samples = []

    # 1. 获取文本内容（使用统一的 question 构建函数）
    abstract = row.get('abstract', '')
    lead_paragraph = row.get('lead_paragraph', '')
    text_content = build_question(abstract, lead_paragraph if lead_paragraph else None)

    # 2. 获取图片路径 (兼容 image_path 和 image_paths)
    image_path = row.get('image_path') or row.get('image_paths', '')
    if not image_path:
        return []

    # 3. 解析标注结果（Ground Truth）
    label_json = row.get('label_ab_and_lede') or row.get('label')
    if not label_json:
        return []

    try:
        annotation = json.loads(label_json)
    except json.JSONDecodeError:
        return []

    events = annotation.get('events', [])
    if not events:
        return []

    # 4. 生成 1 个正样本：所有事件都正确
    positive_sample = generate_all_events_positive_sample(text_content, events)
    swift_samples.append({"messages": positive_sample, "images": [image_path]})

    # 5. 生成 3-7 个负样本（总输出 4-8 条），随机选择扰动策略
    negative_strategies = [
        'missing_event',      # 删除一个事件
        'missing_argument',   # 删除一个论元
        'wrong_event_type',   # 修改事件类型
        'wrong_argument_role' # 修改论元角色
    ]

    # 随机决定负样本数量 (3-7)，使总输出为 4-8 条
    num_negatives = random.randint(3, 7)

    # 使用 choices 允许同一策略被多次选择
    selected_strategies = random.choices(negative_strategies, k=num_negatives)

    for strategy in selected_strategies:
        negative_sample = None

        if strategy == 'missing_event' and len(events) > 1:
            # 只有多个事件时才能删除事件
            negative_sample = generate_missing_event_sample(text_content, events)
        elif strategy == 'missing_argument':
            negative_sample = generate_missing_argument_sample(text_content, events)
        elif strategy == 'wrong_event_type':
            negative_sample = generate_wrong_event_type_sample(text_content, events)
        elif strategy == 'wrong_argument_role':
            negative_sample = generate_wrong_argument_role_sample(text_content, events)

        if negative_sample:
            swift_samples.append({"messages": negative_sample, "images": [image_path]})

    return swift_samples


def generate_all_events_positive_sample(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成正样本：所有事件都正确，输出 Correct

    流程: deepcopy -> normalize (移除 offset/visual_grounding)
    """
    # Step 1: deepcopy
    events_copy = copy.deepcopy(events)

    # Step 2: normalize (移除定位信息，Verifier 不需要这些)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    # 使用统一的 question 构建函数
    user_content = build_verifier_question(text, normalized_events, normalize=False)

    assistant_content = """<Analysis>
I have checked the candidate extraction against the text and image.
- All event types match the scene
- All arguments are correctly identified
- No significant information is missing
</Analysis>

<Feedback>
Correct.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_missing_event_sample(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成缺失事件样本：随机删除一个事件

    流程: deepcopy -> 删除随机事件 -> normalize
    """
    if len(events) < 2:
        return None

    # Step 1: deepcopy
    events_copy = copy.deepcopy(events)

    # Step 2: 随机选择一个事件删除
    removed_idx = random.randint(0, len(events_copy) - 1)
    removed_event = events_copy.pop(removed_idx)

    # Step 3: normalize (移除定位信息)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    # 使用统一的 question 构建函数
    user_content = build_verifier_question(text, normalized_events, normalize=False)

    # 构建反馈（从原始 removed_event 获取信息）
    removed_event_type = f"{removed_event.get('event_class', '')}:{removed_event.get('event_subtype', '')}"
    removed_trigger = removed_event.get('trigger', {}).get('text', 'unknown')

    assistant_content = f"""<Analysis>
The extracted events are correct, but the extraction is incomplete. The text/image contains an additional event that was missed.
</Analysis>

<Feedback>
You missed an event: {removed_event_type} (trigger: "{removed_trigger}"). Please add it to the extraction.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_missing_argument_sample(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成缺失论元样本：随机删除某个事件的某个论元

    流程: deepcopy -> 删除随机论元 -> normalize
    """
    # 找到有论元的事件
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    # Step 1: deepcopy
    events_copy = copy.deepcopy(events)

    # Step 2: 随机选择一个事件，删除其部分论元
    target_idx, target_event_orig = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])

    # 随机删除 1-2 个论元
    num_to_remove = min(random.randint(1, 2), len(arguments))
    removed_indices = random.sample(range(len(arguments)), num_to_remove)
    removed_args = [arguments[i] for i in removed_indices]

    # 保留未删除的论元
    events_copy[target_idx]['arguments'] = [
        arg for i, arg in enumerate(arguments) if i not in removed_indices
    ]

    # Step 3: normalize (移除定位信息)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    # 使用统一的 question 构建函数
    user_content = build_verifier_question(text, normalized_events, normalize=False)

    # 构建反馈（从原始 removed_args 获取信息）
    missing_info = ", ".join([f"{arg.get('role')}: \"{arg.get('entity')}\"" for arg in removed_args])
    event_type = f"{target_event_orig.get('event_class', '')}:{target_event_orig.get('event_subtype', '')}"

    assistant_content = f"""<Analysis>
The event types and most arguments are correct. However, one event's extraction is incomplete. The text/image contains additional information that was missed.
</Analysis>

<Feedback>
For the {event_type} event, you missed the following argument(s): {missing_info}. Please add them to the extraction.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_wrong_event_type_sample(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成错误事件类型样本：随机修改一个事件的类型

    流程: deepcopy -> 修改事件类型 -> normalize
    """
    # Step 1: deepcopy
    events_copy = copy.deepcopy(events)

    # Step 2: 随机选择一个事件，修改其类型
    target_idx = random.randint(0, len(events_copy) - 1)
    original_class = events[target_idx].get('event_class', '')
    original_subtype = events[target_idx].get('event_subtype', '')

    # 常见事件类型（用于随机选择错误类型）
    event_types = [
        ('Justice', 'Arrest-Jail'),
        ('Life', 'Die'),
        ('Public Security', 'Attack'),
        ('Activity', 'Meeting'),
        ('Personnel', 'Start-Position'),
        ('Natural Disaster', 'Natural Disaster'),
    ]

    # 选择一个不同的事件类型
    wrong_type = random.choice([t for t in event_types if t != (original_class, original_subtype)])
    events_copy[target_idx]['event_class'] = wrong_type[0]
    events_copy[target_idx]['event_subtype'] = wrong_type[1]

    # Step 3: normalize (移除定位信息)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    # 使用统一的 question 构建函数
    user_content = build_verifier_question(text, normalized_events, normalize=False)

    assistant_content = f"""<Analysis>
The arguments are correctly identified, but one event's type classification is problematic. Based on the context in the text and image, the event should be classified differently.
</Analysis>

<Feedback>
One event is misclassified as {wrong_type[0]}:{wrong_type[1]}, but it should be {original_class}:{original_subtype} based on the context.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_wrong_argument_role_sample(text: str, events: List[Dict]) -> List[Dict[str, str]]:
    """生成错误论元角色样本：随机修改某个事件的某个论元角色

    流程: deepcopy -> 修改论元角色 -> normalize
    """
    # 找到有论元的事件
    events_with_args = [(i, e) for i, e in enumerate(events) if e.get('arguments')]
    if not events_with_args:
        return None

    # Step 1: deepcopy
    events_copy = copy.deepcopy(events)

    # Step 2: 随机选择一个事件和论元，修改其角色
    target_idx, target_event_orig = random.choice(events_with_args)
    arguments = events_copy[target_idx].get('arguments', [])
    target_arg_idx = random.randint(0, len(arguments) - 1)

    original_role = arguments[target_arg_idx].get('role', '')
    entity = arguments[target_arg_idx].get('entity', '')

    # 常见角色列表
    common_roles = ['Agent', 'Patient', 'Victim', 'Place', 'Time', 'Instrument', 'Attacker', 'Target']
    wrong_role = random.choice([r for r in common_roles if r != original_role])

    # 修改角色
    events_copy[target_idx]['arguments'][target_arg_idx]['role'] = wrong_role

    # Step 3: normalize (移除定位信息)
    normalized_events = normalize_events(events_copy, with_offset=False, with_bbox=False)

    # 使用统一的 question 构建函数
    user_content = build_verifier_question(text, normalized_events, normalize=False)

    assistant_content = f"""<Analysis>
The entity "{entity}" is detected, but the role assignment is problematic. Based on the context in the text and image, this entity should play a different role in the event.
</Analysis>

<Feedback>
The role for "{entity}" is incorrect. It should be "{original_role}" instead of "{wrong_role}" based on the context.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_verifier_positive_sample(text: str, event: Dict) -> List[Dict[str, str]]:
    """生成正样本：完整的 GT，应该判断为 Correct"""
    event_class = event.get('event_class', '')
    event_subtype = event.get('event_subtype', '')
    trigger = event.get('trigger', {})
    arguments = event.get('arguments', [])

    # 构建 Candidate JSON
    candidate = {
        "event_type": f"{event_class}:{event_subtype}",
        "trigger": trigger.get('text', ''),
        "arguments": [
            {
                "role": arg.get('role', ''),
                "entity": arg.get('entity', '')
            }
            for arg in arguments
        ]
    }

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(candidate, ensure_ascii=False)}
</candidate-event-extraction>

Please verify this extraction."""

    assistant_content = """<Analysis>
I have checked the candidate extraction against the text and image.
- Event Type matches the scene
- All arguments are correctly identified
- No significant information is missing
</Analysis>

<Feedback>
Correct.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_verifier_missing_sample(text: str, event: Dict) -> List[Dict[str, str]]:
    """生成缺失样本：删除 1-2 个论元"""
    event_class = event.get('event_class', '')
    event_subtype = event.get('event_subtype', '')
    trigger = event.get('trigger', {})
    arguments = event.get('arguments', [])

    if not arguments:
        return []

    # 随机删除 1-2 个论元
    num_to_remove = min(random.randint(1, 2), len(arguments))
    removed_args = random.sample(arguments, num_to_remove)
    remaining_args = [arg for arg in arguments if arg not in removed_args]

    # 构建有缺失的 Candidate
    candidate = {
        "event_type": f"{event_class}:{event_subtype}",
        "trigger": trigger.get('text', ''),
        "arguments": [
            {
                "role": arg.get('role', ''),
                "entity": arg.get('entity', '')
            }
            for arg in remaining_args
        ]
    }

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(candidate, ensure_ascii=False)}
</candidate-event-extraction>

Please verify this extraction."""

    # 构建反馈
    missing_info = ", ".join([f"{arg.get('role')}: \"{arg.get('entity')}\"" for arg in removed_args])

    assistant_content = f"""<Analysis>
The event type and existing arguments are correct. However, the extraction is incomplete. The text/image contains additional information that was missed.
</Analysis>

<Feedback>
You missed the following argument(s): {missing_info}. Please add them to the extraction.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_verifier_wrong_role_sample(text: str, event: Dict) -> List[Dict[str, str]]:
    """生成错误角色样本：修改一个论元的角色"""
    event_class = event.get('event_class', '')
    event_subtype = event.get('event_subtype', '')
    trigger = event.get('trigger', {})
    arguments = event.get('arguments', [])

    if not arguments:
        return []

    # 随机选择一个论元并修改其角色
    target_arg = random.choice(arguments)
    original_role = target_arg.get('role', '')
    entity = target_arg.get('entity', '')

    # 常见角色列表（用于随机选择错误角色）
    common_roles = ['Agent', 'Patient', 'Victim', 'Place', 'Time', 'Instrument', 'Attacker', 'Target']
    wrong_role = random.choice([r for r in common_roles if r != original_role])

    # 构建有错误的 Candidate
    modified_args = []
    for arg in arguments:
        if arg == target_arg:
            modified_args.append({
                "role": wrong_role,
                "entity": entity
            })
        else:
            modified_args.append({
                "role": arg.get('role', ''),
                "entity": arg.get('entity', '')
            })

    candidate = {
        "event_type": f"{event_class}:{event_subtype}",
        "trigger": trigger.get('text', ''),
        "arguments": modified_args
    }

    user_content = f"""<image>

{text}

<candidate-event-extraction>
{json.dumps(candidate, ensure_ascii=False)}
</candidate-event-extraction>

Please verify this extraction."""

    assistant_content = f"""<Analysis>
The entity "{entity}" is detected, but the role assignment is problematic. Based on the context in the text and image, this entity should play a different role in the event.
</Analysis>

<Feedback>
The role for "{entity}" is incorrect. It should be "{original_role}" instead of "{wrong_role}" based on the context.
</Feedback>"""

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def to_swift_chat_old(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    将单个标注条目转换为多个 Swift 训练样本

    策略：
    - 正样本 (Correct): 完整的事件抽取
    - 补全样本 (Completion): 给定部分信息，补全缺失内容

    Args:
        row: 数据库行，包含：
            - id: 主键
            - abstract: 摘要
            - lead_paragraph: 导语（可选）
            - image_path: 图片路径
            - label 或 label_ab_and_lede: 标注结果（JSON 字符串）
            - labeled_llm_model: 使用的模型

    Returns:
        多个 Swift 样本，每个包含 messages 和 images 字段
        格式：[
            {
                "messages": [
                    {"role": "system", "content": "..."},
                    {"role": "user", "content": "..."},
                    {"role": "assistant", "content": "..."}
                ],
                "images": ["path/to/image.jpg"]
            },
            ...
        ]
    """
    swift_samples = []

    # 1. 获取文本内容
    abstract = row.get('abstract', '')
    lead_paragraph = row.get('lead_paragraph', '')

    # 优先使用 abstract + lede，否则只用 abstract
    if lead_paragraph:
        text_content = f"{abstract}\n\n{lead_paragraph}"
    else:
        text_content = abstract

    # 2. 获取图片路径 (兼容 image_path 和 image_paths)
    image_path = row.get('image_path') or row.get('image_paths', '')
    if not image_path:
        return []

    # 3. 解析标注结果
    # 优先使用 label_ab_and_lede，否则使用 label
    label_json = row.get('label_ab_and_lede') or row.get('label')

    if not label_json:
        # 没有标注结果，跳过
        return []

    try:
        annotation = json.loads(label_json)
    except json.JSONDecodeError:
        # JSON 解析失败，跳过
        return []

    events = annotation.get('events', [])

    if not events:
        # 没有事件，生成一个 "无事件" 的样本
        messages = generate_no_event_sample(text_content)
        swift_samples.append({"messages": messages, "images": [image_path]})
        return swift_samples

    # 4. 生成正样本：完整的事件抽取
    messages = generate_full_extraction_sample(text_content, annotation)
    swift_samples.append({"messages": messages, "images": [image_path]})

    # 5. 为每个事件生成补全样本
    for event in events:
        # 5.1 触发词补全：给定事件类型，补全 trigger
        messages = generate_trigger_completion_sample(text_content, event)
        swift_samples.append({"messages": messages, "images": [image_path]})

        # 5.2 论元补全：给定事件类型和 trigger，补全 arguments（随机缺失一些）
        if event.get('arguments'):
            messages = generate_argument_completion_sample(text_content, event)
            swift_samples.append({"messages": messages, "images": [image_path]})

    return swift_samples


def generate_no_event_sample(text: str) -> List[Dict[str, str]]:
    """生成无事件样本"""
    user_content = f"<image>\n\n{text}"
    assistant_content = json.dumps({"events": []}, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_full_extraction_sample(text: str, annotation: Dict) -> List[Dict[str, str]]:
    """生成完整抽取样本（正样本）"""
    user_content = f"<image>\n\n{text}"
    assistant_content = json.dumps(annotation, ensure_ascii=False)

    return [
        {"role": "system", "content": get_verifier_system_prompt()},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_trigger_completion_sample(text: str, event: Dict) -> List[Dict[str, str]]:
    """生成触发词补全样本"""
    event_class = event.get('event_class', '')
    event_subtype = event.get('event_subtype', '')
    trigger = event.get('trigger', {})

    user_content = f"<image>\n\n{text}\n\nEvent Type: {event_class}:{event_subtype}\n\nPlease identify the trigger word and its offset in the text."
    assistant_content = json.dumps({"trigger": trigger}, ensure_ascii=False)

    return [
        {"role": "system", "content": SYSTEM_PROMPT_TRIGGER},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def generate_argument_completion_sample(text: str, event: Dict) -> List[Dict[str, str]]:
    """生成论元补全样本（随机给定一些论元，补全其余）"""
    event_class = event.get('event_class', '')
    event_subtype = event.get('event_subtype', '')
    trigger = event.get('trigger', {})
    arguments = event.get('arguments', [])

    if len(arguments) < 2:
        # 论元太少，无法做补全任务
        # 直接给定 trigger，补全所有 arguments
        given_args = []
    else:
        # 随机给定一半的论元
        num_given = max(1, len(arguments) // 2)
        given_args = random.sample(arguments, num_given)

    # 剩余需要补全的论元
    given_arg_ids = {id(arg) for arg in given_args}
    target_args = [arg for arg in arguments if id(arg) not in given_arg_ids]

    # 构建提示
    if given_args:
        given_args_text = "\n".join([
            f"- {arg.get('role')}: {arg.get('entity')}"
            for arg in given_args
        ])
        user_content = f"<image>\n\n{text}\n\nEvent Type: {event_class}:{event_subtype}\nTrigger: {trigger.get('text')}\n\nGiven Arguments:\n{given_args_text}\n\nPlease extract the remaining arguments with their roles, entities, text offsets, and visual grounding (if applicable)."
    else:
        user_content = f"<image>\n\n{text}\n\nEvent Type: {event_class}:{event_subtype}\nTrigger: {trigger.get('text')}\n\nPlease extract all arguments with their roles, entities, text offsets, and visual grounding (if applicable)."

    assistant_content = json.dumps({"arguments": target_args}, ensure_ascii=False)

    return [
        {"role": "system", "content": SYSTEM_PROMPT_ARGUMENT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]


def convert_to_swift(
    db_path: Path,
    out_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1
) -> None:
    """
    将标注数据转换为 Swift 训练格式，并自动划分 train/val/test 数据集

    工作流程：
    1. 读取所有 status='labeled' 的样本
    2. 随机打乱样本顺序
    3. 按比例划分 train/val/test (默认 8:1:1)
    4. 对每个样本调用 to_swift_chat() 生成训练对话
    5. 分别保存到 train.jsonl / val.jsonl / test.jsonl

    Args:
        db_path: 数据库路径
        out_dir: 输出目录
        seed: 随机种子（默认 42）
        train_ratio: 训练集比例（默认 0.8）
        val_ratio: 验证集比例（默认 0.1）
        test_ratio: 测试集比例（默认 0.1）
    """
    # 设置随机种子以确保可复现
    random.seed(seed)

    # 验证比例
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为 1.0"

    print("=" * 80)
    print("📦 数据转换：标注数据 → Swift 训练格式 + Train/Val/Test 划分")
    print("=" * 80)
    print(f"📂 输入数据库: {db_path}")
    print(f"📂 输出目录: {out_dir}")
    print(f"📊 数据集划分: Train={train_ratio:.1%} / Val={val_ratio:.1%} / Test={test_ratio:.1%}")
    print(f"🎲 随机种子: {seed}")
    print()

    # 创建输出目录
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读取所有已标注样本
    print("📊 读取所有已标注样本...")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM images WHERE status = 'labeled' ORDER BY id ASC")
    all_samples = [dict(row) for row in cursor.fetchall()]
    conn.close()

    total_count = len(all_samples)
    if total_count == 0:
        print("⚠️  未找到已标注样本（status='labeled'）")
        print("   请先运行 step5_label.py 进行标注")
        return

    print(f"✅ 找到 {total_count:,} 个已标注样本")
    print()

    # 2. 随机打乱样本顺序
    print("🔀 随机打乱样本顺序...")
    random.shuffle(all_samples)
    print("✅ 完成")
    print()

    # 3. 按比例划分数据集
    print("✂️  划分数据集...")
    train_end = int(total_count * train_ratio)
    val_end = train_end + int(total_count * val_ratio)

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    print(f"   Train: {len(train_samples):,} 个样本")
    print(f"   Val:   {len(val_samples):,} 个样本")
    print(f"   Test:  {len(test_samples):,} 个样本")
    print()

    # 4. 准备输出文件
    train_file = out_dir / "train.jsonl"
    val_file = out_dir / "val.jsonl"
    test_file = out_dir / "test.jsonl"

    # 删除旧文件
    for file_path in [train_file, val_file, test_file]:
        if file_path.exists():
            print(f"   🗑️  删除旧文件: {file_path.name}")
            file_path.unlink()

    # 5. 转换并保存数据
    print()
    print("🔄 开始转换...")
    print()

    splits = [
        ("Train", train_samples, train_file),
        ("Val", val_samples, val_file),
        ("Test", test_samples, test_file)
    ]

    total_conversations = 0
    split_conv_counts = {}

    for split_name, samples, output_file in splits:
        print(f"📝 处理 {split_name} 数据集...")
        conv_count = 0

        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in tqdm(samples, desc=f"  {split_name}", unit="sample", ncols=100):
                # 生成 Swift 训练样本
                swift_samples = to_swift_chat(sample)

                # 保存到文件
                if swift_samples:
                    for swift_sample in swift_samples:
                        if swift_sample and swift_sample.get('messages'):
                            f.write(json.dumps(swift_sample, ensure_ascii=False) + '\n')
                            conv_count += 1

        split_conv_counts[split_name] = conv_count
        total_conversations += conv_count
        print(f"   ✅ {output_file.name}: {conv_count:,} 个对话")
        print()

    # 6. 打印总结
    print("=" * 80)
    print("✅ 转换完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   原始样本: {total_count:,}")
    print(f"   生成对话: {total_conversations:,}")
    print(f"   扩充倍率: {total_conversations / total_count:.2f}x")
    print()
    print(f"📂 输出文件:")
    print(f"   {train_file.name}: {split_conv_counts['Train']:,} 个对话 ({len(train_samples):,} 样本)")
    print(f"   {val_file.name}: {split_conv_counts['Val']:,} 个对话 ({len(val_samples):,} 样本)")
    print(f"   {test_file.name}: {split_conv_counts['Test']:,} 个对话 ({len(test_samples):,} 样本)")
    print()

    if total_conversations == 0:
        print("⚠️  警告: 未生成任何对话")
        print("   to_swift_chat() 函数可能返回空列表")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='将标注数据转换为 Swift 训练格式，并自动划分 train/val/test 数据集',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本用法（默认 8:1:1 划分）
  python -m src.dataset_factory.nytimes.step06_to_swift \\
      --index-db /path/to/label/index.db \\
      --out-dir /path/to/swift_data

  # 自定义划分比例
  python -m src.dataset_factory.nytimes.step06_to_swift \\
      --index-db /path/to/label/index.db \\
      --out-dir /path/to/swift_data \\
      --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15

输入: 数据库（包含 status='labeled' 的条目）
输出: train.jsonl / val.jsonl / test.jsonl（Swift 训练格式）

Verifier 训练样本类型:
  - 1 正样本 (Correct): 所有事件都正确
  - 3 负样本: 随机选择以下策略
    * Missing Event: 缺失一个完整事件
    * Missing Argument: 缺失某个事件的论元
    * Wrong Event Type: 错误的事件类型
    * Wrong Argument Role: 错误的论元角色

输出格式 (JSONL):
  {"messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ], "images": ["path/to/image.jpg"]}
        """
    )

    parser.add_argument(
        '--index-db',
        type=str,
        required=True,
        help='输入数据库路径（包含标注结果）'
    )
    parser.add_argument(
        '--out-dir',
        type=str,
        required=True,
        help='输出目录（将创建 train.jsonl, val.jsonl, test.jsonl）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子，用于复现随机过程（默认 42）'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='训练集比例（默认 0.8）'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='验证集比例（默认 0.1）'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='测试集比例（默认 0.1）'
    )

    args = parser.parse_args()

    # 解析路径
    db_path = Path(args.index_db)
    out_dir = Path(args.out_dir)

    # 检查输入
    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    # 验证比例
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        print(f"❌ 错误: 比例之和必须为 1.0，当前为 {args.train_ratio + args.val_ratio + args.test_ratio}")
        sys.exit(1)

    # 执行转换
    try:
        convert_to_swift(
            db_path,
            out_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
