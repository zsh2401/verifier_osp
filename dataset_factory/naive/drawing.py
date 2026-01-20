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
        [{'bbox': [...], 'offset': [...], 'role': str, 'entity': str, 'color': str,
          'event_class': str, 'event_subtype': str, 'trigger': str}, ...]
    """
    links = []
    for event in events:
        event_class = event.get('event_class', '')
        event_subtype = event.get('event_subtype', '')
        trigger = event.get('trigger', {})
        trigger_text = trigger.get('text', '') if trigger else ''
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
                        'confidence': visual_grounding.get('confidence', 0),
                        'event_class': event_class,
                        'event_subtype': event_subtype,
                        'trigger': trigger_text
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
    line_height = font_size + 8

    # 使用实际字体测量进行换行，同时建立字符位置映射
    # char_positions: [(canvas_x, canvas_y, char, original_idx), ...]
    char_positions = []
    lines_for_render = []  # [(y, [(x, char, original_idx), ...]), ...]

    if combined_text:
        y_offset = 0
        current_line = []
        current_x = 0

        for idx, char in enumerate(combined_text):
            if char == '\n':
                # 换行符：保存当前行，开始新行
                if current_line:
                    lines_for_render.append((y_offset, current_line))
                else:
                    lines_for_render.append((y_offset, []))
                current_line = []
                current_x = 0
                y_offset += line_height
                continue

            # 获取字符实际宽度
            try:
                char_w = font.getlength(char)
            except:
                char_w = font_size * 0.6

            # 检查是否需要换行（在空格处换行）
            if current_x + char_w > text_width and char == ' ':
                lines_for_render.append((y_offset, current_line))
                current_line = []
                current_x = 0
                y_offset += line_height
                continue
            elif current_x + char_w > text_width and current_line:
                # 非空格处换行：回退到最后一个空格
                last_space_idx = None
                for i in range(len(current_line) - 1, -1, -1):
                    if current_line[i][1] == ' ':
                        last_space_idx = i
                        break

                if last_space_idx is not None:
                    # 将空格后的字符移到下一行
                    lines_for_render.append((y_offset, current_line[:last_space_idx + 1]))
                    remaining = current_line[last_space_idx + 1:]
                    current_line = []
                    current_x = 0
                    y_offset += line_height
                    for item in remaining:
                        # item 结构: (x, char, idx, char_w)
                        cw = item[3]
                        current_line.append((current_x, item[1], item[2], cw))
                        current_x += cw
                else:
                    # 没有空格，强制换行
                    lines_for_render.append((y_offset, current_line))
                    current_line = []
                    current_x = 0
                    y_offset += line_height

            current_line.append((current_x, char, idx, char_w))
            current_x += char_w

        # 保存最后一行
        if current_line:
            lines_for_render.append((y_offset, current_line))

        # 计算文字面板高度
        num_lines = len(lines_for_render) if lines_for_render else 1
        text_panel_height = num_lines * line_height + text_panel_padding * 2
    else:
        text_panel_height = line_height + text_panel_padding * 2
        lines_for_render = [(0, [])]

    # 路径标题区域高度
    path_panel_height = font_size + 16

    # 创建最终画布（包含顶部路径区域）
    total_height = path_panel_height + new_height + text_panel_height
    canvas = Image.new('RGBA', (new_width, total_height), (255, 255, 255, 255))

    # 绘制路径标题（灰色背景）
    draw_temp = ImageDraw.Draw(canvas, 'RGBA')
    draw_temp.rectangle([0, 0, new_width, path_panel_height], fill=(240, 240, 240, 255))
    path_str = str(Path(image_path).resolve())
    draw_temp.text((8, 8), path_str, fill=(80, 80, 80), font=small_font)

    # 将图片贴到路径区域下方
    canvas.paste(img, (0, path_panel_height))

    draw = ImageDraw.Draw(canvas, 'RGBA')

    # 构建最终的字符位置映射（画布坐标）
    text_base_y = path_panel_height + new_height + text_panel_padding
    char_positions = []  # [(canvas_x, canvas_y, char, original_idx, char_width), ...]

    for line_y_offset, line_chars in lines_for_render:
        canvas_y = text_base_y + line_y_offset
        for char_x, char, original_idx, char_w in line_chars:
            canvas_x = text_panel_padding + char_x
            char_positions.append((canvas_x, canvas_y, char, original_idx, char_w))

    # 获取高亮区间
    spans = get_highlight_spans(events, len(combined_text)) if combined_text else []

    # 绘制文字背景高亮
    for start, end, color, label_type in spans:
        rgb = hex_to_rgb(color)
        bg_color = (rgb[0], rgb[1], rgb[2], 100)  # 半透明背景

        for px, py, char, idx, cw in char_positions:
            if start <= idx < end:
                draw.rectangle(
                    [px - 1, py - 2, px + cw + 1, py + font_size + 4],
                    fill=bg_color
                )

    # 绘制基础文字（逐字符绘制以保持位置一致）
    for px, py, char, idx, cw in char_positions:
        draw.text((px, py), char, fill=(40, 40, 40), font=font)

    # 绘制高亮文字（覆盖）
    for start, end, color, label_type in spans:
        rgb = hex_to_rgb(color)
        for px, py, char, idx, cw in char_positions:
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

        # 缩放 bbox（加上路径区域偏移）
        x1 = int(bbox[0] * scale)
        y1 = int(bbox[1] * scale) + path_panel_height
        x2 = int(bbox[2] * scale)
        y2 = int(bbox[3] * scale) + path_panel_height

        color = link['color']
        rgb = hex_to_rgb(color)
        event_class = link.get('event_class', '')
        event_subtype = link.get('event_subtype', '')
        trigger = link.get('trigger', '')

        # 绘制 bbox
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

        # 绘制 bbox 标签: event_class:event_subtype(trigger)
        label_text = f"{event_class}:{event_subtype}({trigger})"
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
            # p 结构: (canvas_x, canvas_y, char, original_idx, char_width)
            last_char_width = text_positions[-1][4]
            text_x = (text_positions[0][0] + text_positions[-1][0] + last_char_width) / 2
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
        event_class = event.get('event_class', '')
        event_subtype = event.get('event_subtype', '')
        trigger_obj = event.get('trigger', {})
        trigger_text = trigger_obj.get('text', '') if trigger_obj else ''

        for arg in event.get('arguments', []):
            visual_grounding = arg.get('visual_grounding')
            arg_offset = arg.get('offset')

            if visual_grounding and 'bbox' in visual_grounding:
                if not arg_offset or len(arg_offset) != 2:
                    bbox = visual_grounding['bbox'].copy()
                    if need_gemini_convert:
                        bbox = convert_gemini_bbox(bbox, original_width, original_height)

                    x1 = int(bbox[0] * scale)
                    y1 = int(bbox[1] * scale) + path_panel_height
                    x2 = int(bbox[2] * scale)
                    y2 = int(bbox[3] * scale) + path_panel_height

                    role = arg.get('role', 'default')
                    color = get_role_color(role)
                    rgb = hex_to_rgb(color)

                    draw.rectangle([x1, y1, x2, y2], outline=rgb, width=3)

                    # 标签格式: event_class:event_subtype(trigger)
                    label_text = f"{event_class}:{event_subtype}({trigger_text})"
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
