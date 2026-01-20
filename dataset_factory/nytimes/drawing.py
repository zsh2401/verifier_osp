#!/usr/bin/env python3
"""
Drawing: 图片标注渲染模块

根据 label 信息在图片上绘制 bbox 框、标注事件信息
支持文字高亮和 bbox-文字连线

文本输入格式：使用 src.common.question.build_question() 构建
偏移量是相对于这个组合文本计算的
"""

import json
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple, Union
from PIL import Image, ImageDraw, ImageFont

from src.common.question4generator import build_question

# 事件类型对应的颜色
EVENT_COLORS = {
    'Justice': '#FF6B6B',
    'Life': '#4ECDC4',
    'Movement': '#45B7D1',
    'Conflict': '#F39C12',
    'Contact': '#9B59B6',
    'Transaction': '#2ECC71',
    'Business': '#3498DB',
    'Personnel': '#E74C3C',
    'default': '#95A5A6'
}

# 论元角色对应的颜色
ROLE_COLORS = {
    'Agent': '#E74C3C',
    'Patient': '#3498DB',
    'Victim': '#9B59B6',
    'Target': '#F39C12',
    'Location': '#2ECC71',
    'Time': '#1ABC9C',
    'Instrument': '#E67E22',
    'Place': '#27AE60',
    'Person': '#8E44AD',
    'default': '#7F8C8D'
}


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """十六进制颜色转 RGB"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def get_event_color(event_class: str) -> str:
    """获取事件类型对应的颜色"""
    return EVENT_COLORS.get(event_class, EVENT_COLORS['default'])


def get_role_color(role: str) -> str:
    """获取论元角色对应的颜色"""
    for key in ROLE_COLORS:
        if key.lower() in role.lower():
            return ROLE_COLORS[key]
    return ROLE_COLORS['default']


def get_font(size: int = 14) -> ImageFont.FreeTypeFont:
    """获取字体"""
    font_paths = [
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/Helvetica.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        'C:/Windows/Fonts/msyh.ttc',
    ]
    for font_path in font_paths:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size)
            except:
                continue
    return ImageFont.load_default()


def parse_label(label: Union[str, Dict]) -> Dict:
    """解析 label JSON"""
    if isinstance(label, str):
        try:
            return json.loads(label)
        except json.JSONDecodeError:
            return {"events": []}
    return label if label else {"events": []}


def convert_gemini_bbox(bbox: List[int], img_width: int, img_height: int) -> List[int]:
    """将 Gemini 的 [0, 1000] 坐标转为实际像素"""
    x1, y1, x2, y2 = bbox
    return [
        int(x1 * img_width / 1000),
        int(y1 * img_height / 1000),
        int(x2 * img_width / 1000),
        int(y2 * img_height / 1000)
    ]


def is_gemini_model(model_name: str) -> bool:
    """检查是否是 Gemini 模型"""
    if not model_name:
        return False
    return 'gemini' in model_name.lower()


def get_highlight_spans(events: List[Dict], text_length: int) -> List[Tuple[int, int, str, str]]:
    """
    从事件列表中提取需要高亮的文本区间

    Returns:
        [(start, end, color, label_type), ...]
    """
    spans = []
    for event in events:
        event_class = event.get('event_class', 'Unknown')
        event_color = get_event_color(event_class)

        # trigger
        trigger = event.get('trigger', {})
        trigger_offset = trigger.get('offset') if trigger else None
        if trigger_offset and len(trigger_offset) == 2:
            start, end = trigger_offset
            if 0 <= start < end <= text_length:
                spans.append((start, end, event_color, 'trigger'))

        # arguments
        for arg in event.get('arguments', []):
            arg_offset = arg.get('offset')
            role = arg.get('role', 'default')
            role_color = get_role_color(role)
            if arg_offset and len(arg_offset) == 2:
                start, end = arg_offset
                if 0 <= start < end <= text_length:
                    spans.append((start, end, role_color, role))

    spans.sort(key=lambda x: x[0])
    return spans


def get_bbox_text_links(events: List[Dict], text_length: int) -> List[Dict]:
    """
    提取 bbox 和文本偏移的关联信息

    Returns:
        [{'bbox': [...], 'offset': [...], 'role': str, 'entity': str, 'color': str}, ...]
    """
    links = []
    for event in events:
        for arg in event.get('arguments', []):
            visual_grounding = arg.get('visual_grounding')
            arg_offset = arg.get('offset')

            if visual_grounding and 'bbox' in visual_grounding and arg_offset and len(arg_offset) == 2:
                start, end = arg_offset
                if 0 <= start < end <= text_length:
                    role = arg.get('role', 'default')
                    links.append({
                        'bbox': visual_grounding['bbox'],
                        'offset': arg_offset,
                        'role': role,
                        'entity': arg.get('entity', ''),
                        'color': get_role_color(role),
                        'confidence': visual_grounding.get('confidence', 0)
                    })
    return links


def render_annotated_image(
    image_path: Union[str, Path],
    abstract: str = "",
    lede: str = "",
    label: Union[str, Dict] = None,
    model_name: str = None,
    max_width: int = 800,
    font_size: int = 14,
    text_panel_padding: int = 20
) -> Image.Image:
    """
    渲染带标注的图片：原图 + bbox + 下方文字（高亮）+ 连线

    Args:
        image_path: 图片路径
        abstract: 摘要文本
        lede: 导语文本
        label: 标注 JSON
        model_name: 模型名称（用于 Gemini 坐标转换）
        max_width: 最大宽度
        font_size: 文字大小
        text_panel_padding: 文字面板边距

    Returns:
        渲染后的图片
    """
    # 使用统一的 question 构建函数
    combined_text = build_question(abstract, lede if lede else None)

    # 加载图片
    img = Image.open(image_path).convert('RGBA')
    original_width, original_height = img.size

    # 缩放图片以适应 max_width
    scale = min(1.0, max_width / original_width)
    if scale < 1.0:
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    else:
        new_width, new_height = original_width, original_height

    # 解析 label
    label_data = parse_label(label)
    events = label_data.get('events', [])
    if isinstance(events, dict) and 'root' in events:
        events = events['root']

    # Gemini 坐标转换标志
    need_gemini_convert = is_gemini_model(model_name)

    # 获取字体
    font = get_font(font_size)
    small_font = get_font(font_size - 2)

    # 准备文字面板
    text_width = new_width - text_panel_padding * 2
    char_width = font_size * 0.55  # 估算字符宽度
    chars_per_line = max(20, int(text_width / char_width))

    # 包装文本（保留换行符）
    wrapped_lines = []
    if combined_text:
        for paragraph in combined_text.split('\n'):
            if paragraph.strip():
                wrapped_lines.extend(textwrap.wrap(paragraph, width=chars_per_line))
            else:
                wrapped_lines.append("")  # 保留空行
    else:
        wrapped_lines = ["(No text)"]

    line_height = font_size + 8
    text_panel_height = len(wrapped_lines) * line_height + text_panel_padding * 2

    # 创建最终画布
    total_height = new_height + text_panel_height
    canvas = Image.new('RGBA', (new_width, total_height), (255, 255, 255, 255))
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas, 'RGBA')

    # 建立原始文本字符索引到画布位置的映射
    # 注意：textwrap 会改变文本布局，需要跟踪原始字符位置
    char_positions = []  # [(canvas_x, canvas_y, char, original_idx), ...]

    y = new_height + text_panel_padding
    original_idx = 0
    text_idx = 0

    for paragraph in combined_text.split('\n'):
        if paragraph.strip():
            # 包装这个段落
            para_wrapped = textwrap.wrap(paragraph, width=chars_per_line)
            for line in para_wrapped:
                x = text_panel_padding
                for char in line:
                    # 在原始文本中找到这个字符的位置
                    while text_idx < len(combined_text) and combined_text[text_idx] != char:
                        text_idx += 1
                    if text_idx < len(combined_text):
                        char_positions.append((x, y, char, text_idx))
                        text_idx += 1
                    x += char_width
                y += line_height
        else:
            # 空行：跳过换行符
            y += line_height

        # 跳过段落间的换行符
        original_idx += len(paragraph) + 1

    # 获取高亮区间
    spans = get_highlight_spans(events, len(combined_text)) if combined_text else []

    # 绘制文字背景高亮
    for start, end, color, label_type in spans:
        rgb = hex_to_rgb(color)
        bg_color = (rgb[0], rgb[1], rgb[2], 100)  # 半透明背景

        for pos in char_positions:
            px, py, char, idx = pos
            if start <= idx < end:
                draw.rectangle(
                    [px - 1, py - 2, px + char_width + 1, py + font_size + 4],
                    fill=bg_color
                )

    # 绘制基础文字
    y = new_height + text_panel_padding
    for paragraph in combined_text.split('\n'):
        if paragraph.strip():
            para_wrapped = textwrap.wrap(paragraph, width=chars_per_line)
            for line in para_wrapped:
                draw.text((text_panel_padding, y), line, fill=(40, 40, 40), font=font)
                y += line_height
        else:
            y += line_height

    # 绘制高亮文字（覆盖）
    for start, end, color, label_type in spans:
        rgb = hex_to_rgb(color)
        for pos in char_positions:
            px, py, char, idx = pos
            if start <= idx < end:
                draw.text((px, py), char, fill=rgb, font=font)

    # 获取 bbox-文字关联
    links = get_bbox_text_links(events, len(combined_text)) if combined_text else []

    # 绘制 bbox 和连线
    for link in links:
        bbox = link['bbox'].copy()

        # Gemini 坐标转换
        if need_gemini_convert:
            bbox = convert_gemini_bbox(bbox, original_width, original_height)

        # 缩放 bbox
        x1 = int(bbox[0] * scale)
        y1 = int(bbox[1] * scale)
        x2 = int(bbox[2] * scale)
        y2 = int(bbox[3] * scale)

        color = link['color']
        rgb = hex_to_rgb(color)
        role = link['role']

        # 绘制 bbox
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

        # 绘制 bbox 标签
        label_text = role
        text_bbox = draw.textbbox((0, 0), label_text, font=small_font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        label_y = y1 - th - 6 if y1 > th + 10 else y2 + 2
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=rgb + (230,))
        draw.text((x1 + 4, label_y + 3), label_text, fill=(255, 255, 255), font=small_font)

        # 绘制连线
        offset = link['offset']
        start, end = offset

        text_positions = [p for p in char_positions if start <= p[3] < end]
        if text_positions:
            text_x = (text_positions[0][0] + text_positions[-1][0] + char_width) / 2
            text_y = text_positions[0][1]

            bbox_cx = (x1 + x2) / 2
            bbox_bottom = y2

            mid_y = (bbox_bottom + text_y) / 2

            line_color = rgb + (180,)
            draw.line([(bbox_cx, bbox_bottom), (bbox_cx, mid_y)], fill=line_color, width=2)
            draw.line([(bbox_cx, mid_y), (text_x, mid_y)], fill=line_color, width=2)
            draw.line([(text_x, mid_y), (text_x, text_y - 2)], fill=line_color, width=2)

            draw.ellipse([text_x - 5, text_y - 7, text_x + 5, text_y + 3], fill=rgb)

    # 绘制没有文字关联的 bbox（只有 visual_grounding 没有 offset）
    for event in events:
        for arg in event.get('arguments', []):
            visual_grounding = arg.get('visual_grounding')
            arg_offset = arg.get('offset')

            if visual_grounding and 'bbox' in visual_grounding:
                if not arg_offset or len(arg_offset) != 2:
                    bbox = visual_grounding['bbox'].copy()
                    if need_gemini_convert:
                        bbox = convert_gemini_bbox(bbox, original_width, original_height)

                    x1 = int(bbox[0] * scale)
                    y1 = int(bbox[1] * scale)
                    x2 = int(bbox[2] * scale)
                    y2 = int(bbox[3] * scale)

                    role = arg.get('role', 'default')
                    entity = arg.get('entity', '')[:20]
                    color = get_role_color(role)
                    rgb = hex_to_rgb(color)

                    draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

                    label_text = f"{role}: {entity}"
                    text_bbox = draw.textbbox((0, 0), label_text, font=small_font)
                    tw = text_bbox[2] - text_bbox[0]
                    th = text_bbox[3] - text_bbox[1]
                    label_y = y1 - th - 6 if y1 > th + 10 else y2 + 2
                    draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=rgb + (230,))
                    draw.text((x1 + 4, label_y + 3), label_text, fill=(255, 255, 255), font=small_font)

    return canvas


def render_image_only(
    image_path: Union[str, Path],
    label: Union[str, Dict] = None,
    model_name: str = None,
    abstract: str = "",
    lede: str = "",
    max_width: int = 800
) -> Image.Image:
    """渲染带标注的图片（简化接口）"""
    return render_annotated_image(
        image_path=image_path,
        abstract=abstract,
        lede=lede,
        label=label,
        model_name=model_name,
        max_width=max_width
    )


# 命令行测试
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='渲染带标注的图片')
    parser.add_argument('--image', '-i', required=True, help='图片路径')
    parser.add_argument('--label', '-l', help='标注 JSON 文件')
    parser.add_argument('--abstract', '-a', default='', help='摘要')
    parser.add_argument('--lede', default='', help='导语')
    parser.add_argument('--output', '-o', default='output.png', help='输出路径')
    parser.add_argument('--model', '-m', default='', help='模型名称')

    args = parser.parse_args()

    label = None
    if args.label:
        with open(args.label, 'r', encoding='utf-8') as f:
            label = f.read()

    img = render_annotated_image(
        image_path=args.image,
        abstract=args.abstract,
        lede=args.lede,
        label=label,
        model_name=args.model
    )

    img.save(args.output)
    print(f"已保存到: {args.output}")
