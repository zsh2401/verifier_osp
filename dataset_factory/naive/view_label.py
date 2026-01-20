#!/usr/bin/env python3
"""
View Label: 可视化查看标注结果

使用图形界面展示文章标题、导语、标注结果和图片
支持 bbox 可视化、事件高亮显示

用法:
    python -m src.dataset_factory.naive.view_label \
        --index-db nytimes.db \
        --label-table mml_labeled \
        --image-root media/

    # 不渲染 bbox（原始图片）
    python -m src.dataset_factory.naive.view_label \
        --index-db nytimes.db \
        --label-table mml_labeled \
        --no-render
"""

import argparse
import json
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk

from .db import get_engine, get_session, create_mml_table_class, RawArticle
from .drawing import render_image_only, get_highlight_spans, hex_to_rgb


class LabelViewer:
    def __init__(self, root, db_path, label_table, media_dir, render_bbox=True):
        self.root = root
        self.root.title("Label Viewer")
        self.root.geometry("1400x900")

        self.db_path = db_path
        self.label_table = label_table
        self.media_dir = Path(media_dir)
        self.render_bbox = render_bbox

        # 加载数据
        self.load_data()

        # 当前索引
        self.current_index = 0

        # 创建界面
        self.create_widgets()

        # 显示第一条记录
        if self.records:
            self.show_record(0)

    def load_data(self):
        """加载数据库记录"""
        engine = get_engine(str(self.db_path))
        session = get_session(str(self.db_path))

        # 动态创建 ORM 类
        LabelClass = create_mml_table_class(self.label_table)

        # 查询所有记录
        self.records = []
        for label_record in session.query(LabelClass).all():
            article = session.query(RawArticle).filter(
                RawArticle._id == label_record.article_id
            ).first()

            if article:
                self.records.append({
                    'article_id': label_record.article_id,
                    'image_path': label_record.image_path,
                    'label': label_record.label,
                    'model': label_record.model,
                    'task_status': label_record.task_status,
                    'headline': article.headline,
                    'lead_paragraph': article.lead_paragraph,
                    'abstract': article.abstract
                })

        session.close()
        print(f"加载了 {len(self.records)} 条记录")

    def create_widgets(self):
        """创建界面组件"""
        # 顶部导航栏
        nav_frame = ttk.Frame(self.root)
        nav_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        ttk.Button(nav_frame, text="上一条", command=self.prev_record).pack(side=tk.LEFT, padx=5)
        ttk.Button(nav_frame, text="下一条", command=self.next_record).pack(side=tk.LEFT, padx=5)

        self.index_label = ttk.Label(nav_frame, text="")
        self.index_label.pack(side=tk.LEFT, padx=20)

        # 主容器
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 左侧：列表
        left_frame = ttk.Frame(main_frame, width=300)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))
        left_frame.pack_propagate(False)

        ttk.Label(left_frame, text="记录列表", font=("Arial", 12, "bold")).pack(anchor=tk.W)

        # 列表框和滚动条
        list_frame = ttk.Frame(left_frame)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.record_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set, font=("Arial", 9))
        self.record_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.record_listbox.yview)

        # 绑定选择事件
        self.record_listbox.bind('<<ListboxSelect>>', self.on_list_select)

        # 填充列表
        self.populate_list()

        # 中间：图片
        middle_frame = ttk.Frame(main_frame)
        middle_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        ttk.Label(middle_frame, text="图片", font=("Arial", 12, "bold")).pack(anchor=tk.W)

        # 图片路径显示（可换行）
        path_frame = ttk.Frame(middle_frame)
        path_frame.pack(fill=tk.X, pady=(0, 5))

        self.path_text = tk.Text(path_frame, height=2, wrap=tk.CHAR, font=("Courier", 9),
                                  bg='#f0f0f0', relief=tk.FLAT)
        self.path_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 打开图片按钮
        self.open_btn = ttk.Button(path_frame, text="打开", width=6, command=self.open_image)
        self.open_btn.pack(side=tk.RIGHT, padx=(5, 0))

        # 当前图片路径（用于打开）
        self.current_image_path = None

        self.image_label = ttk.Label(middle_frame)
        self.image_label.pack(fill=tk.BOTH, expand=True, pady=5)

        # 右侧：文本信息
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        # 标题
        ttk.Label(right_frame, text="标题 (Headline)", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        self.headline_text = tk.Text(right_frame, height=3, wrap=tk.WORD, font=("Arial", 10))
        self.headline_text.pack(fill=tk.X, pady=5)

        # 导语
        ttk.Label(right_frame, text="导语 (Lead Paragraph)", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        self.lead_text = tk.Text(right_frame, height=5, wrap=tk.WORD, font=("Arial", 10))
        self.lead_text.pack(fill=tk.X, pady=5)

        # 摘要
        ttk.Label(right_frame, text="摘要 (Abstract)", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        self.abstract_text = tk.Text(right_frame, height=3, wrap=tk.WORD, font=("Arial", 10))
        self.abstract_text.pack(fill=tk.X, pady=5)

        # 标注结果
        ttk.Label(right_frame, text="标注结果 (Label)", font=("Arial", 12, "bold")).pack(anchor=tk.W)

        # 添加滚动条
        label_frame = ttk.Frame(right_frame)
        label_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        label_scrollbar = ttk.Scrollbar(label_frame)
        label_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.label_text = tk.Text(label_frame, wrap=tk.WORD, font=("Courier", 9),
                                   yscrollcommand=label_scrollbar.set)
        self.label_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        label_scrollbar.config(command=self.label_text.yview)

        # 底部状态栏
        status_frame = ttk.Frame(self.root)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)

        self.status_label = ttk.Label(status_frame, text="", font=("Arial", 9))
        self.status_label.pack(side=tk.LEFT)

    def populate_list(self):
        """填充列表"""
        for i, record in enumerate(self.records):
            # 尝试获取标题
            try:
                headline_json = json.loads(record['headline']) if record['headline'] else {}
                title = headline_json.get('main', '') if isinstance(headline_json, dict) else ''
            except:
                title = ''

            # 如果没有标题，使用摘要的前50个字符
            if not title:
                title = (record['abstract'] or '')[:50]

            # 添加索引和标题
            display_text = f"{i+1}. {title}"
            self.record_listbox.insert(tk.END, display_text)

    def on_list_select(self, event):
        """列表选择事件"""
        selection = self.record_listbox.curselection()
        if selection:
            index = selection[0]
            self.show_record(index)

    def show_record(self, index):
        """显示指定索引的记录"""
        if not self.records or index < 0 or index >= len(self.records):
            return

        self.current_index = index
        record = self.records[index]

        # 更新列表选择
        self.record_listbox.selection_clear(0, tk.END)
        self.record_listbox.selection_set(index)
        self.record_listbox.see(index)

        # 更新索引显示
        self.index_label.config(text=f"{index + 1} / {len(self.records)}")

        # 解析 label 获取事件列表
        events = []
        if record['label']:
            try:
                label_json = json.loads(record['label'])
                events = label_json.get('events', [])
                if isinstance(events, dict) and 'root' in events:
                    events = events['root']
            except:
                pass

        # 更新标题
        self.headline_text.delete(1.0, tk.END)
        try:
            headline_json = json.loads(record['headline']) if record['headline'] else {}
            headline = headline_json.get('main', '') if isinstance(headline_json, dict) else ''
            self.headline_text.insert(1.0, headline)
        except:
            self.headline_text.insert(1.0, record['headline'] or '')

        # 更新导语
        self.lead_text.delete(1.0, tk.END)
        self.lead_text.insert(1.0, record['lead_paragraph'] or '')

        # 更新摘要（带高亮）
        abstract = record['abstract'] or ''
        self.abstract_text.delete(1.0, tk.END)
        self.abstract_text.insert(1.0, abstract)

        # 应用高亮
        self.apply_text_highlights(self.abstract_text, abstract, events)

        # 更新标注结果
        self.label_text.delete(1.0, tk.END)
        if record['label']:
            try:
                label_json = json.loads(record['label'])
                formatted_label = json.dumps(label_json, indent=2, ensure_ascii=False)
                self.label_text.insert(1.0, formatted_label)
            except:
                self.label_text.insert(1.0, record['label'])
        else:
            self.label_text.insert(1.0, "无标注结果")

        # 更新图片
        self.load_image(
            record['image_path'],
            record['label'],
            record.get('model'),
            record.get('abstract', ''),
            record.get('lead_paragraph', '')
        )

        # 更新状态栏
        status_text = f"Article ID: {record['article_id']} | Status: {record['task_status']}"
        if record['model']:
            status_text += f" | Model: {record['model']}"
        bbox_status = "bbox: ON" if self.render_bbox else "bbox: OFF"
        status_text += f" | {bbox_status}"
        self.status_label.config(text=status_text)

    def apply_text_highlights(self, text_widget, text, events):
        """在 Text widget 中应用高亮"""
        if not events or not text:
            return

        # 获取高亮区间
        spans = get_highlight_spans(events, len(text))

        # 为每种颜色创建 tag
        for i, (start, end, color, label_type) in enumerate(spans):
            tag_name = f"highlight_{i}"
            rgb = hex_to_rgb(color)
            # 使用浅色背景
            bg_color = f"#{min(rgb[0]+100, 255):02x}{min(rgb[1]+100, 255):02x}{min(rgb[2]+100, 255):02x}"

            text_widget.tag_configure(tag_name, background=bg_color, foreground='black')

            # Tkinter Text 使用 "line.column" 格式的索引
            # 需要将字符偏移转换为 line.column
            start_index = f"1.0 + {start} chars"
            end_index = f"1.0 + {end} chars"

            text_widget.tag_add(tag_name, start_index, end_index)

    def load_image(self, image_path, label=None, model_name=None, abstract="", lede=""):
        """加载并显示图片（可选渲染 bbox）"""
        if not image_path:
            self.image_label.config(image='', text="无图片")
            self.path_text.delete(1.0, tk.END)
            self.path_text.insert(1.0, "(无图片)")
            self.current_image_path = None
            return

        # 构建完整路径
        if image_path.startswith('http'):
            relative_path = image_path.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
            full_path = self.media_dir / relative_path
        else:
            full_path = self.media_dir / image_path

        # 更新路径显示
        self.path_text.delete(1.0, tk.END)
        self.path_text.insert(1.0, str(full_path.resolve()))
        self.current_image_path = full_path

        if not full_path.exists():
            self.image_label.config(image='', text=f"图片不存在:\n{full_path}")
            return

        try:
            if self.render_bbox and label:
                # 使用 drawing 模块渲染带 bbox 的图片
                img = render_image_only(
                    image_path=str(full_path),
                    label=label,
                    model_name=model_name,
                    abstract=abstract,
                    lede=lede,
                    max_width=600
                )
            else:
                # 原始图片
                img = Image.open(full_path)
                max_width = 600
                max_height = 700
                img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)

            # 转换为 PhotoImage
            photo = ImageTk.PhotoImage(img)

            # 显示图片
            self.image_label.config(image=photo, text='')
            self.image_label.image = photo  # 保持引用
        except Exception as e:
            self.image_label.config(image='', text=f"加载图片失败:\n{str(e)}")

    def prev_record(self):
        """显示上一条记录"""
        if self.current_index > 0:
            self.show_record(self.current_index - 1)

    def next_record(self):
        """显示下一条记录"""
        if self.current_index < len(self.records) - 1:
            self.show_record(self.current_index + 1)

    def open_image(self):
        """用系统默认程序打开当前图片"""
        if not self.current_image_path or not self.current_image_path.exists():
            messagebox.showwarning("警告", "图片文件不存在")
            return

        try:
            if sys.platform == 'darwin':  # macOS
                subprocess.run(['open', str(self.current_image_path)])
            elif sys.platform == 'win32':  # Windows
                subprocess.run(['start', '', str(self.current_image_path)], shell=True)
            else:  # Linux
                subprocess.run(['xdg-open', str(self.current_image_path)])
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片: {e}")


def main():
    parser = argparse.ArgumentParser(description='可视化查看标注结果')
    parser.add_argument('--index-db', '-d', required=True, help='数据库文件路径')
    parser.add_argument('--label-table', '-t', required=True, help='标注表名 (如 mml_labeled)')
    parser.add_argument('--image-root', '-r', default='media/', help='图片根目录，与数据条目的图片路径拼接 (默认: media/)')
    parser.add_argument('--no-render', action='store_true', help='不渲染 bbox，显示原始图片')

    args = parser.parse_args()

    db_path = Path(args.index_db)
    media_dir = Path(args.image_root)

    if not db_path.exists():
        print(f"错误: 数据库文件不存在: {db_path}")
        return

    if not media_dir.exists():
        print(f"警告: 图片根目录不存在: {media_dir}")

    render_bbox = not args.no_render

    # 创建主窗口
    root = tk.Tk()
    app = LabelViewer(root, db_path, args.label_table, media_dir, render_bbox=render_bbox)
    root.mainloop()


if __name__ == '__main__':
    main()
