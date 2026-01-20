"""
将 M2E2 数据集转换为 dataset/samples 在线测试格式

用法:
    python -m src.dataset_factory.m2e2.convert_to_samples
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# M2E2 -> 项目事件类型映射表
EVENT_TYPE_MAPPING = {
    "Conflict:Attack": ("Public Security", "Attack"),
    "Conflict:Demonstrate": ("Public Security", "Protest"),
    "Contact:Meet": ("Communication", "Meet"),
    "Contact:Phone-Write": ("Communication", "Phone-Write"),
    "Justice:Arrest-Jail": ("Justice", "Arrest-Jail"),
    "Life:Die": ("Life", "Die"),
    "Movement:Transport": ("Mobile", "Transport"),
    "Transaction:Transfer-Money": ("Transaction", "Transfer-Money"),
}


def load_crossmedia_coref(path: Path) -> List[dict]:
    """
    加载跨模态配对关系

    格式: sentence_id \t image_id \t event_type
    """
    coref_list = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) == 3:
                coref_list.append({
                    'sentence_id': parts[0],
                    'image_id': parts[1],  # 含 .jpg 后缀
                    'event_type': parts[2]
                })
    return coref_list


def load_text_events(path: Path) -> Dict[str, dict]:
    """
    加载文本事件标注

    返回: sentence_id -> sentence_info 的映射
    """
    with open(path, 'r', encoding='utf-8') as f:
        sentences = json.load(f)

    return {s['sentence_id']: s for s in sentences}


def load_image_events(path: Path) -> Dict[str, dict]:
    """
    加载图像事件标注

    返回: image_id (不含.jpg) -> event_info 的映射
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_articles(path: Path) -> Dict[str, str]:
    """
    加载文章原文

    返回: doc_id -> full_text 的映射
    """
    articles = {}
    for txt_file in path.glob('*.rsd.txt'):
        # 文件名格式: VOA_EN_NW_YYYY.MM.DD.ID.rsd.txt
        doc_id = txt_file.stem.replace('.rsd', '')  # 去掉 .rsd 后缀
        with open(txt_file, 'r', encoding='utf-8') as f:
            articles[doc_id] = f.read().strip()
    return articles


def map_event_type(m2e2_type: str) -> Tuple[str, str]:
    """
    将 M2E2 事件类型映射到项目类型

    返回: (event_class, event_subtype)
    """
    if m2e2_type in EVENT_TYPE_MAPPING:
        return EVENT_TYPE_MAPPING[m2e2_type]
    # 未知类型，尝试直接拆分
    parts = m2e2_type.split(':')
    if len(parts) == 2:
        return (parts[0], parts[1])
    return (m2e2_type, m2e2_type)


def get_text_offset(words: List[str], index: List[List[str]],
                    word_start: int, word_end: int) -> Optional[List[int]]:
    """
    根据词索引计算字符偏移

    index 格式: [[start_char, end_char], ...]
    word_start/word_end: 词索引范围 [start, end)
    """
    if not index or word_start >= len(index) or word_end > len(index):
        return None

    try:
        start_char = int(index[word_start][0])
        end_char = int(index[word_end - 1][1])
        return [start_char, end_char]
    except (IndexError, ValueError):
        return None


def merge_visual_grounding(image_event: Optional[dict], role: str) -> Optional[dict]:
    """
    从图像事件中获取指定角色的视觉定位

    image_event.role 格式: {role_name: [[image_idx, x1, y1, x2, y2], ...]}
    """
    if not image_event or 'role' not in image_event:
        return None

    roles = image_event.get('role', {})
    if role not in roles:
        return None

    bboxes = roles[role]
    if not bboxes:
        return None

    # 取第一个 bbox
    bbox_data = bboxes[0]
    if len(bbox_data) >= 5:
        # [image_idx, x1, y1, x2, y2]
        return {
            'bbox': [int(bbox_data[1]), int(bbox_data[2]),
                     int(bbox_data[3]), int(bbox_data[4])],
            'confidence': 1.0  # 人工标注，置信度设为 1.0
        }
    return None


def convert_to_sample(coref: dict, text_events: Dict[str, dict],
                      image_events: Dict[str, dict],
                      base_path: Path) -> Optional[dict]:
    """
    转换单条跨模态记录为 sample 格式
    """
    sentence_id = coref['sentence_id']
    image_filename = coref['image_id']  # 含 .jpg
    coref_event_type = coref['event_type']

    # 获取文本事件
    if sentence_id not in text_events:
        print(f"Warning: sentence_id {sentence_id} not found in text_events")
        return None

    sentence_info = text_events[sentence_id]
    sentence_text = sentence_info.get('sentence', '')
    words = sentence_info.get('words', [])
    index = sentence_info.get('index', [])

    # 获取图像事件
    # image_id 在 image_events 中不含 .jpg 后缀
    image_id_no_ext = image_filename.replace('.jpg', '')
    image_event = image_events.get(image_id_no_ext)

    # 构建图像路径
    image_path = f"dataset/m2e2_rawdata/image/image/{image_filename}"

    # 获取该句子的所有事件标注
    golden_events = sentence_info.get('golden-event-mentions', [])

    # 筛选出与跨模态配对类型匹配的事件
    matching_events = [e for e in golden_events if e.get('event_type') == coref_event_type]

    if not matching_events:
        # 如果没有精确匹配，使用所有事件
        matching_events = golden_events

    # 转换事件格式
    converted_events = []
    for i, event in enumerate(matching_events):
        trigger_info = event.get('trigger', {})
        m2e2_event_type = event.get('event_type', coref_event_type)
        arguments = event.get('arguments', [])

        # 映射事件类型
        event_class, event_subtype = map_event_type(m2e2_event_type)

        # 计算 trigger 的字符偏移
        trigger_offset = get_text_offset(
            words, index,
            trigger_info.get('start', 0),
            trigger_info.get('end', 1)
        )

        trigger = {
            'text': trigger_info.get('text', '')
        }
        if trigger_offset:
            trigger['offset'] = trigger_offset

        # 转换论元
        converted_args = []
        for arg in arguments:
            role = arg.get('role', '')
            entity = arg.get('text', '')

            # 计算论元的字符偏移
            arg_offset = get_text_offset(
                words, index,
                arg.get('start', 0),
                arg.get('end', 1)
            )

            # 尝试获取视觉定位
            visual_grounding = merge_visual_grounding(image_event, role)

            converted_arg = {
                'role': role,
                'entity': entity,
                'offset': arg_offset,
                'visual_grounding': visual_grounding
            }
            converted_args.append(converted_arg)

        converted_event = {
            'event_id': f'E{i+1}',
            'event_class': event_class,
            'event_subtype': event_subtype,
            'trigger': trigger,
            'arguments': converted_args,
            'event_description': ''
        }
        converted_events.append(converted_event)

    return {
        'id': sentence_id,
        'text': sentence_text,
        'image': image_path,
        'gold': converted_events
    }


def main():
    base_path = Path('dataset')

    print("Loading M2E2 data...")

    # 1. 加载数据
    coref_path = base_path / 'm2e2_annotations' / 'crossmedia_coref.txt'
    text_events_path = base_path / 'm2e2_annotations' / 'text_multimedia_event.json'
    image_events_path = base_path / 'm2e2_annotations' / 'image_multimedia_event.json'
    articles_path = base_path / 'm2e2_rawdata' / 'article'

    coref_list = load_crossmedia_coref(coref_path)
    print(f"  Loaded {len(coref_list)} cross-media pairs")

    text_events = load_text_events(text_events_path)
    print(f"  Loaded {len(text_events)} text events")

    image_events = load_image_events(image_events_path)
    print(f"  Loaded {len(image_events)} image events")

    # 2. 转换
    print("\nConverting...")
    samples = []
    seen_ids = set()  # 避免重复

    for coref in coref_list:
        # 使用 sentence_id + image_id 作为唯一键
        unique_key = f"{coref['sentence_id']}_{coref['image_id']}"
        if unique_key in seen_ids:
            continue
        seen_ids.add(unique_key)

        sample = convert_to_sample(coref, text_events, image_events, base_path)
        if sample:
            samples.append(sample)

    print(f"  Converted {len(samples)} samples")

    # 3. 输出
    output_path = base_path / 'samples' / 'm2e2.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {output_path}")

    # 4. 统计
    print("\n=== Statistics ===")
    event_types = {}
    total_events = 0
    for sample in samples:
        for event in sample.get('gold', []):
            total_events += 1
            et = f"{event['event_class']}:{event['event_subtype']}"
            event_types[et] = event_types.get(et, 0) + 1

    print(f"Total samples: {len(samples)}")
    print(f"Total events: {total_events}")
    print("\nEvent type distribution:")
    for et, count in sorted(event_types.items(), key=lambda x: -x[1]):
        print(f"  {et}: {count}")


if __name__ == '__main__':
    main()
