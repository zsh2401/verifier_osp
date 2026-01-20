#!/usr/bin/env python3
"""
Step 06: LLM 标注

使用 LLM 对图片进行事件标注（ORM 版本）
逻辑与 step5_label.py 一致，仅操作方式改为 ORM

默认使用 摘要+导语 (Abstract+Lede) 模式
状态机: pending → labeling → labeled/failed

用法:
    python -m src.dataset_factory.nytimes.step06_label \
        --index-db nytimes.db \
        --in-table mm_washed \
        --out-table mml_labeled \
        --workers 4

    # 禁用导语，仅使用摘要
    python -m src.dataset_factory.nytimes.step06_label \
        --index-db nytimes.db \
        --in-table mm_washed \
        --workers 4 \
        --no-lede

    # 重试失败任务
    python -m src.dataset_factory.nytimes.step06_label \
        --index-db nytimes.db \
        --in-table mm_washed \
        --workers 4 \
        --revive

    # 随机顺序处理
    python -m src.dataset_factory.nytimes.step06_label \
        --index-db nytimes.db \
        --in-table mm_washed \
        --workers 4 \
        --order RANDOM
"""

import argparse
import json
import base64
import os
import re
import sys
import signal
import random
import time
from pathlib import Path
from typing import Dict, Any, Optional
from threading import Thread, Lock
from io import BytesIO

from tqdm import tqdm
from sqlalchemy import text
from PIL import Image
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from .db import get_engine, get_session, create_mm_table_class, create_mml_table_class, RawArticle

# 导入事件 Schema 定义和提示词生成函数
from src.common.event_schema import EventList
from src.common.prompts import get_labeling_system_prompt
from src.common.question4generator import build_question


# ============================================================================
# LLM 配置
# ============================================================================
COMPATIBLE_SCHEMA_MODE = True

# API Key 从环境变量读取，请在 .env 文件中配置
llm = ChatOpenAI(
    base_url=os.getenv("DMX_BASE_URL", "https://www.dmxapi.cn/v1"),
    api_key=os.getenv("DMX_API_KEY"),
    model="gemini-3-flash-preview",
    temperature=0.0
)


def clean_markdown_json(text: str) -> str:
    """清理 Markdown 代码块"""
    text = re.sub(r'^```(?:json)?\s*\n?', '', text.strip())
    text = re.sub(r'\n?```\s*$', '', text.strip())
    return text.strip()


def extract_lede_from_article(article: Dict, max_words: int = 300) -> Optional[str]:
    """
    从文章中提取导语（Leading Paragraph）

    策略：
    1. 优先使用 NYTimes 的 lead_paragraph 字段
    2. 如果没有，返回 None（不进行 fallback）

    Args:
        article: 文章字典
        max_words: 最大词数限制

    Returns:
        导语文本，如果不存在则返回 None
    """
    lede = None
    if article.get('lead_paragraph'):
        lede = article['lead_paragraph'].strip()
    elif article.get('leading_paragraph'):
        lede = article['leading_paragraph'].strip()
    elif article.get('lede'):
        lede = article['lede'].strip()

    if lede is None:
        return None

    # 限制长度
    words = lede.split()
    if len(words) > max_words:
        lede = ' '.join(words[:max_words]) + '...'

    return lede


def label_single_image(article: Dict, image_path: str, use_lede: bool = False, pbar: Any = None) -> Dict:
    """
    标注单张图片

    Args:
        article: 文章信息字典
        image_path: 图片路径
        use_lede: 是否使用导语
        pbar: 进度条对象

    Returns:
        {"events": [...]}
    """
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    # 压缩图片
    with Image.open(image_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=75)
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

    # 提取导语（如果需要）
    lede = None
    if use_lede:
        lede = extract_lede_from_article(article)

    used_lede = use_lede and lede is not None

    # 使用统一的 question 构建函数
    abstract = article.get('abstract', '')
    text_context = build_question(abstract, lede if used_lede else None)

    if use_lede and lede is None and pbar:
        pbar.write("⚠️ No lead_paragraph found, using abstract only")

    if pbar:
        pbar.write(f"===\n{text_context}\n{Path(image_path)}\n===")

    system_prompt = get_labeling_system_prompt(COMPATIBLE_SCHEMA_MODE, used_lede)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=[
            {"type": "text", "text": text_context},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
        ])
    ]

    if COMPATIBLE_SCHEMA_MODE:
        response = llm.invoke(messages)
        response_text = response.content if hasattr(response, 'content') else str(response)
        cleaned_text = clean_markdown_json(response_text)
        result = EventList.model_validate_json(cleaned_text)
        return {"events": result.model_dump()}
    else:
        structured_llm = llm.with_structured_output(EventList)
        result = structured_llm.invoke(messages)
        return {"events": result.model_dump()}


def main():
    parser = argparse.ArgumentParser(description='LLM 标注（ORM 版本）')
    parser.add_argument('--index-db', '-d', required=True, help='数据库文件路径')
    parser.add_argument('--in-table', '-i', required=True, help='输入表名 (如 mm_washed)')
    parser.add_argument('--out-table', '-o', default=None, help='输出表名 (默认: mml_{in_table})')
    parser.add_argument('--workers', '-w', type=int, default=4, help='并发数 (默认: 4)')
    parser.add_argument('--no-lede', action='store_true',
                        help='禁用导语，仅使用摘要（默认使用摘要+导语模式）')
    parser.add_argument('--revive', action='store_true',
                        help='重新标注失败任务（task_status=failed）')
    parser.add_argument('--order', type=str, choices=['ASC', 'DESC', 'RANDOM'], default='ASC',
                        help='任务读取顺序：ASC（升序，默认）、DESC（降序）、RANDOM（随机）')

    args = parser.parse_args()

    db_path = Path(args.index_db)
    in_table = args.in_table
    out_table = args.out_table if args.out_table else f"mml_{in_table}"
    use_lede = not args.no_lede  # 默认使用 lede

    if not db_path.exists():
        print(f"❌ 数据库文件不存在: {db_path}")
        sys.exit(1)

    if not out_table.startswith('mml_'):
        print(f"❌ 输出表名必须以 'mml_' 开头: {out_table}")
        sys.exit(1)

    # 图片目录
    media_dir = db_path.parent / 'media'

    print("=" * 80)
    print("🏷️  LLM 标注程序 (ORM)")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📂 输入表: {in_table}")
    print(f"📂 输出表: {out_table}")
    print(f"📂 图片目录: {media_dir}")
    print(f"🤖 模型: {llm.model_name}")
    print(f"📝 文本模式: {'摘要+导语 (Abstract+Lede)' if use_lede else '仅摘要 (Abstract Only)'}")
    print(f"⚙️  并发: {args.workers}")
    if args.revive:
        print(f"🔄 重试模式: 启用")
    print(f"📋 读取顺序: {args.order}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    InTableClass = create_mm_table_class(in_table)
    OutTableClass = create_mml_table_class(out_table)

    # 检查输出表是否存在
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{out_table}'"))
        table_exists = result.fetchone() is not None

    if not table_exists:
        print(f"创建表 {out_table}...")
        OutTableClass.__table__.create(engine)

    # 读取输入表记录
    print("读取记录...")
    records = session.query(InTableClass).all()
    total = len(records)
    print(f"共 {total:,} 条输入记录")

    # 统计输出表状态
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {out_table}"))
        existing_count = result.fetchone()[0]

        result = conn.execute(text(f"SELECT COUNT(*) FROM {out_table} WHERE task_status = 'labeled'"))
        labeled_count = result.fetchone()[0]

        result = conn.execute(text(f"SELECT COUNT(*) FROM {out_table} WHERE task_status = 'failed'"))
        failed_count = result.fetchone()[0]

    print(f"输出表状态: 已有 {existing_count:,} 条 (labeled: {labeled_count:,}, failed: {failed_count:,})")

    # 准备任务队列
    print("准备任务...")
    tasks = []

    # 获取已处理的 article_id + image_path 组合
    with engine.connect() as conn:
        if args.revive:
            # revive 模式：排除已成功的
            result = conn.execute(text(
                f"SELECT article_id, image_path FROM {out_table} WHERE task_status = 'labeled'"
            ))
        else:
            # 正常模式：排除所有已存在的
            result = conn.execute(text(
                f"SELECT article_id, image_path FROM {out_table}"
            ))
        processed = set((row[0], row[1]) for row in result)

    for record in tqdm(records, desc="加载中"):
        article = session.query(RawArticle).filter(RawArticle._id == record.article_id).first()
        if not article:
            continue

        image_path = record.image_path
        if not image_path:
            continue

        # 检查是否已处理
        if (record.article_id, image_path) in processed:
            continue

        # 构建完整路径
        if image_path.startswith('http'):
            relative_url = image_path.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
        else:
            relative_url = image_path
        full_image_path = str(media_dir / relative_url)

        tasks.append({
            'article_id': record.article_id,
            'image_path': full_image_path,
            'image_path_db': image_path,
            'article': {
                'abstract': article.abstract,
                'headline': article.headline,
                'lead_paragraph': article.lead_paragraph,
            }
        })

    # 根据 order 参数排序任务
    if args.order == 'RANDOM':
        random.shuffle(tasks)
    elif args.order == 'DESC':
        tasks.reverse()

    print(f"共 {len(tasks):,} 个待处理任务")

    if len(tasks) == 0:
        print("✅ 所有任务已完成")
        sys.exit(0)

    print()

    # 统计和锁
    stats = {'processed': 0, 'success': 0, 'failed': 0, 'total_events': 0}
    stats_lock = Lock()
    task_index = [0]
    task_lock = Lock()

    # 优雅退出
    stopped = [False]
    stop_count = [0]

    def signal_handler(signum, frame):
        stop_count[0] += 1
        if stop_count[0] == 1:
            print("\n\n⚠️  收到退出信号 (Ctrl+C)，等待当前任务完成后退出...")
            print("   💡 再次按 Ctrl+C 强制立即退出")
            stopped[0] = True
        else:
            print("\n\n⚠️  强制退出程序...")
            sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # Worker 函数
    def worker(worker_id: int, pbar: Any):
        # 随机延迟启动，避免并发冲突
        time.sleep(random.uniform(0, 2))

        while True:
            # 检查停止信号
            if stopped[0]:
                pbar.write(f"✅ Worker {worker_id}: 收到停止信号，退出")
                break

            # 获取下一个任务
            with task_lock:
                if task_index[0] >= len(tasks):
                    break
                idx = task_index[0]
                task_index[0] += 1
                task = tasks[idx]

            # 创建 pending 状态的记录
            new_session = get_session(str(db_path))
            new_label = OutTableClass(
                article_id=task['article_id'],
                image_path=task['image_path_db'],
                label=None,
                model=None,
                task_status='pending'
            )
            new_session.add(new_label)
            new_session.commit()
            label_id = new_label.id

            try:
                # 更新为 labeling 状态
                new_session.query(OutTableClass).filter(OutTableClass.id == label_id).update({
                    'task_status': 'labeling'
                })
                new_session.commit()

                # 标注
                result = label_single_image(
                    task['article'],
                    task['image_path'],
                    use_lede=use_lede,
                    pbar=pbar
                )
                label_json = json.dumps(result, ensure_ascii=False)

                # 更新为 labeled 状态
                new_session.query(OutTableClass).filter(OutTableClass.id == label_id).update({
                    'label': label_json,
                    'model': llm.model_name,
                    'task_status': 'labeled'
                })
                new_session.commit()

                event_count = len(result["events"])
                pbar.write(f"✅ Worker {worker_id}: 标注成功 {task['image_path']} ({event_count} 事件)")

                with stats_lock:
                    if event_count > 0:
                        stats['success'] += 1
                        stats['total_events'] += event_count
                    else:
                        stats['failed'] += 1
                    stats['processed'] += 1
                    pbar.update(1)
                    pbar.set_postfix(success=stats['success'], failed=stats['failed'], events=stats['total_events'])

            except Exception as e:
                # 更新为 failed 状态
                new_session.query(OutTableClass).filter(OutTableClass.id == label_id).update({
                    'task_status': 'failed'
                })
                new_session.commit()

                pbar.write(f"❌ Worker {worker_id}: 标注失败 {task['image_path']}")
                pbar.write(f"   错误: {str(e)[:100]}")

                with stats_lock:
                    stats['failed'] += 1
                    stats['processed'] += 1
                    pbar.update(1)
                    pbar.set_postfix(success=stats['success'], failed=stats['failed'], events=stats['total_events'])

            finally:
                new_session.close()

    # 启动 workers
    print("开始标注...")
    pbar = tqdm(total=len(tasks), desc="标注中", unit="张")

    worker_threads = []
    for i in range(args.workers):
        t = Thread(target=worker, args=(i, pbar))
        t.start()
        worker_threads.append(t)

    for t in worker_threads:
        t.join()

    pbar.close()
    session.close()

    # 打印统计
    print()
    print("=" * 80)
    print("📊 统计")
    print("=" * 80)
    print(f"  处理:       {stats['processed']:>10,}")
    print(f"  成功:       {stats['success']:>10,}")
    print(f"  失败:       {stats['failed']:>10,}")
    print(f"  事件总数:   {stats['total_events']:>10,}")
    print("=" * 80)
    print("✅ 标注完成")
    print("=" * 80)


if __name__ == '__main__':
    main()
