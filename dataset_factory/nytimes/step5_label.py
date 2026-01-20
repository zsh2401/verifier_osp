#!/usr/bin/env python3
"""独立的 LLM 标注程序（状态机：washed → labeling → labeled/label_failed）"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from threading import Thread, Lock, Event
import sqlite3
import json
import argparse
import sys
import signal
import os
import re
import base64
from io import BytesIO
from tqdm import tqdm
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image

from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_google_genai.


# ============================================================================
# Configuration / 配置
# ============================================================================

# Compatible Schema Mode (兼容模式)
# True: 在 System Prompt 中包含 JSON Schema，模型自由输出，手动解析
#       适用于：不支持 structured output 的模型（如某些开源模型）
# False: 使用 LangChain 的 with_structured_output()，直接返回 Pydantic 对象
#        适用于：支持 function calling 的模型（如 GPT-4, Gemini）
COMPATIBLE_SCHEMA_MODE = True

# 初始化 LLM 客户端
# API Key 从环境变量读取，请在 .env 文件中配置
llmChatAnywhere = ChatOpenAI(
    base_url=os.getenv("CHATANYWHERE_BASE_URL", "https://api.chatanywhere.tech/v1"),
    api_key=os.getenv("CHATANYWHERE_API_KEY"),
    model="gemini-3-pro-preview",
    # model="gpt-5.2",
    reasoning_effort="high",
    temperature=0.0
)
llmDmxApi = ChatOpenAI(
    base_url=os.getenv("DMX_BASE_URL", "https://www.dmxapi.cn/v1"),
    api_key=os.getenv("DMX_API_KEY"),
    model="gemini-3-flash-preview",
    # model="gemini-3-pro-preview",
    # model="gpt-5.2",
    # reasoning_effort="high",
    temperature=0.0
)
llmCpassGemini3 = ChatOpenAI(
    model="gemini-3-pro-preview",
    temperature=0.0,  # Gemini 3.0+ defaults to 1.0
    base_url=os.getenv("CPASS_BASE_URL", "https://api.cpass.cc/v1"),
    api_key=os.getenv("CPASS_API_KEY")
)

llmOpenRouterGemini = ChatOpenAI(
    model="google/gemini-3-pro-preview",
    temperature=0.0,  # Gemini 3.0+ defaults to 1.0
    base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    api_key=os.getenv("OPENROUTER_API_KEY")
)

llm = llmDmxApi

# ============================================================================

# 导入事件 Schema 定义和提示词生成函数
from src.common.event_schema import (
    EventAnnotation,
    Event,
    EventList,
    Trigger,
    Argument,
    VisualGrounding
)
from src.common.prompts import get_labeling_system_prompt as get_system_prompt
from src.common.question4generator import build_question




def clean_markdown_json(text: str) -> str:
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
        max_words: 最大词数限制（默认 300，保持在 LLM 最佳性能区间）

    Returns:
        导语文本，如果不存在则返回 None
    """
    # 仅检查专门的 lede 字段（不从 full text 提取）
    if 'lead_paragraph' in article and article['lead_paragraph']:
        lede = article['lead_paragraph'].strip()
    elif 'leading_paragraph' in article and article['leading_paragraph']:
        lede = article['leading_paragraph'].strip()
    elif 'lede' in article and article['lede']:
        lede = article['lede'].strip()
    else:
        # 没有专门的导语字段，返回 None
        return None

    # 限制长度
    words = lede.split()
    if len(words) > max_words:
        lede = ' '.join(words[:max_words]) + '...'

    return lede

# 全局变量：是否使用导语（由命令行参数控制）
USE_LEDE = False

def label_single_image(article: Dict, image_path: str, pbar: Any = None) -> EventAnnotation:
    """标注单张图片，出错时抛出异常"""
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    with Image.open(image_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=75)
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

    # Extract lede if needed
    lede = None
    if USE_LEDE:
        lede = extract_lede_from_article(article)

    # Determine if we actually use lede
    used_lede = USE_LEDE and lede is not None

    # 使用统一的 question 构建函数
    abstract = article.get('abstract', '')
    text_context = build_question(abstract, lede if used_lede else None)

    if USE_LEDE and lede is None:
        print("No lead_paragraph found, using abstract only")

    # User message: plain text only (for accurate offset calculation)
    user_prompt = text_context


    pbar.write(f'''===
{user_prompt}
{Path(image_path)}
===
''')
    system_prompt = get_system_prompt(COMPATIBLE_SCHEMA_MODE,used_lede)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=[
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
        ])
    ]
    if COMPATIBLE_SCHEMA_MODE:
        # Invoke LLM and manually parse JSON
        response = llm.invoke(messages)
        response_text = response.content if hasattr(response, 'content') else str(response)
        cleaned_text = clean_markdown_json(response_text)
        result = EventList.model_validate_json(cleaned_text)
        return {
            "events":result.model_dump()
        }
    else:
        # Use structured output (LLM will automatically return Pydantic object)
        structured_llm = llm.with_structured_output(EventList)
        result = structured_llm.invoke(messages)
        return {
            "events":result.model_dump()
        }

def get_next_task(db_path: Path, revive: bool = False, order: str = 'ASC') -> Optional[Dict[str, Any]]:
    """获取下一个待处理任务

    Args:
        db_path: 数据库路径
        revive: 是否包含失败任务（label_failed）
        order: 任务读取顺序 ('ASC', 'DESC', 'RANDOM')
    """
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.isolation_level = 'EXCLUSIVE'

    try:
        cursor = conn.cursor()
        cursor.execute("BEGIN EXCLUSIVE")

        # 根据 order 参数构建 ORDER BY 子句
        if order == 'RANDOM':
            order_clause = "ORDER BY RANDOM()"
        elif order == 'DESC':
            order_clause = "ORDER BY id DESC"
        else:  # ASC (默认)
            order_clause = "ORDER BY id ASC"

        # 根据 revive 参数决定查询条件
        if revive:
            cursor.execute(f"SELECT * FROM images WHERE status IN ('washed', 'label_failed') {order_clause} LIMIT 1")
        else:
            cursor.execute(f"SELECT * FROM images WHERE status = 'washed' {order_clause} LIMIT 1")

        row = cursor.fetchone()

        if row is None:
            conn.rollback()
            return None

        task_id = row['id']
        cursor.execute("UPDATE images SET status = 'labeling' WHERE id = ?", (task_id,))
        conn.commit()
        return dict(row)

    except sqlite3.OperationalError:
        conn.rollback()
        return None
    finally:
        conn.close()

def update_task_result(db_path: Path, task_id: int, label: Optional[str], status: str = 'labeled', model_name: Optional[str] = None, use_lede: bool = False) -> None:
    """更新任务结果

    Args:
        db_path: 数据库路径
        task_id: 任务 ID
        label: 标注结果（JSON 字符串）
        status: 任务状态
        model_name: 使用的模型名称（仅在成功时传入）
        use_lede: 是否使用导语模式（决定存储到 label 还是 label_ab_and_lede）
    """
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    cursor = conn.cursor()

    # 根据模式选择存储字段
    if use_lede:
        # 使用导语模式：存储到 label_ab_and_lede
        cursor.execute(
            "UPDATE images SET label_ab_and_lede = ?, status = ?, labeled_llm_model = ? WHERE id = ?",
            (label, status, model_name, task_id)
        )
    else:
        # 仅摘要模式：存储到 label（保持向后兼容）
        cursor.execute(
            "UPDATE images SET label = ?, status = ?, labeled_llm_model = ? WHERE id = ?",
            (label, status, model_name, task_id)
        )

    conn.commit()
    conn.close()

def label_images_from_db(db_path: Path, images_dir: Path, parallel_tasks: int = 4, revive: bool = False, order: str = 'ASC') -> None:
    """批量标注图片

    Args:
        db_path: 数据库路径
        images_dir: 图片目录
        parallel_tasks: 并发数
        revive: 是否重新标注失败任务
        order: 任务读取顺序 ('ASC', 'DESC', 'RANDOM')
    """
    print(f"🤖 模型: {llm}")
    print(f"📦 Workers: {parallel_tasks}")
    if revive:
        print(f"🔄 重试模式: 启用（包含失败任务）")
    print(f"📋 读取顺序: {order}")
    print()

    stats = {'processed': 0, 'success': 0, 'failed': 0, 'total_events': 0}
    stats_lock = Lock()

    # 优雅退出事件
    stopped = [False]
    stop_count = [0]

    def signal_handler(signum, frame):
        """捕获 Ctrl+C 信号"""
        stop_count[0] += 1

        if stop_count[0] == 1:
            print("\n\n⚠️  收到退出信号 (Ctrl+C)，等待当前任务完成后退出...")
            print("   所有 worker 将在完成当前任务后停止")
            print("   💡 再次按 Ctrl+C 强制立即退出")
            stopped[0] = True
        else:
            print("\n\n⚠️  收到第二次退出信号，强制退出程序...")
            sys.exit(0)

    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)

    def worker(worker_id: int, pbar: Any) -> None:
        import random
        import time
        import math
        time.sleep(random.randint(0,10))
        while True:
            # 检查是否需要停止
            if stopped[0]:
                pbar.write(f"✅ Worker {worker_id}: 收到停止信号，退出")
                break

            task = get_next_task(db_path, revive=revive, order=order)
            if task is None:
                break

            task_id = task['id']
            image_path = task.get('image_path') or task.get('image_paths', '')

            # 智能路径解析
            full_image_path = images_dir / image_path
            if not full_image_path.exists() and str(image_path).startswith('images/'):
                alt_image_path = str(image_path)[7:]
                alt_full_path = images_dir / alt_image_path
                if alt_full_path.exists():
                    full_image_path = alt_full_path
            full_image_path = str(full_image_path)

            try:
                # import time
                # import random
                # time.sleep(random.randint())
                result = label_single_image(task, full_image_path, pbar)
                label_json = json.dumps(result, ensure_ascii=False)
                # 标注成功，记录使用的模型，根据模式存储到不同字段
                update_task_result(db_path, task_id, label_json, model_name=llm.model_name, use_lede=USE_LEDE)
                pbar.write(f"✅ Worker {worker_id}: 标注成功 {image_path}")
                with stats_lock:
                    event_count = len(result["events"])
                    if event_count > 0:
                        stats['success'] += 1
                        stats['total_events'] += event_count
                    else:
                        stats['failed'] += 1
                    stats['processed'] += 1
                    pbar.update(1)
                    pbar.set_postfix(success=stats['success'], failed=stats['failed'], events=stats['total_events'])

            except Exception as e:
                # 打印详细错误信息
                pbar.write(f"❌ Worker {worker_id}: 标注失败 {image_path}")
                pbar.write(f"   错误类型: {type(e).__name__}")
                pbar.write(f"   错误信息: {str(e)}")

                # 更新数据库状态为 label_failed（根据模式选择字段）
                update_task_result(db_path, task_id, label=None, status='label_failed', use_lede=USE_LEDE)

                with stats_lock:
                    stats['failed'] += 1
                    stats['processed'] += 1
                    pbar.update(1)
                    pbar.set_postfix(success=stats['success'], failed=stats['failed'], events=stats['total_events'])

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # 根据 revive 参数统计待处理任务
    if revive:
        cursor.execute("SELECT COUNT(*) FROM images WHERE status IN ('washed', 'label_failed')")
        total_pending = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'label_failed'")
        failed_count = cursor.fetchone()[0]
    else:
        cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'washed'")
        total_pending = cursor.fetchone()[0]
        failed_count = 0

    conn.close()

    if total_pending == 0:
        print("✅ 所有图片已标注完成")
        return

    if revive and failed_count > 0:
        print(f"📊 待处理: {total_pending:,} 张（包含 {failed_count:,} 张失败任务）\n")
    else:
        print(f"📊 待处理: {total_pending:,} 张\n")

    pbar = tqdm(total=total_pending, desc="标注图片", unit="张")
    worker_threads = []
    for i in range(parallel_tasks):
        t = Thread(target=worker, args=(i, pbar))
        t.start()
        worker_threads.append(t)

    for t in worker_threads:
        t.join()

    pbar.close()
    print(f"\n📊 处理: {stats['processed']:,} | 成功: {stats['success']:,} | 失败: {stats['failed']:,} | 事件: {stats['total_events']:,}\n")

def main():
    parser = argparse.ArgumentParser(description='独立的 LLM 标注程序')
    parser.add_argument('--index-db', type=str, required=True, help='SQLite 数据库路径')
    parser.add_argument('--images-dir', type=str, required=True, help='图片目录')
    parser.add_argument('--workers', type=int, default=4, help='并发数（默认 4）')
    parser.add_argument('--revive', action='store_true', help='重新标注失败任务（status=label_failed）')
    parser.add_argument('--with-lede', action='store_true',
                       help='使用摘要+导语模式（默认仅使用摘要）。'
                            '导语是新闻第一段，包含完整的 5W1H 信息，可提升标注质量，'
                            '但成本约为原方案的 2 倍（¥0.3→¥0.6/张）')
    parser.add_argument('--order', type=str, choices=['ASC', 'DESC', 'RANDOM'], default='ASC',
                       help='任务读取顺序：ASC（升序，默认）、DESC（降序）、RANDOM（随机）')
    args = parser.parse_args()

    # 设置全局变量
    global USE_LEDE
    USE_LEDE = args.with_lede

    db_path = Path(args.index_db)
    images_dir = Path(args.images_dir)

    if not db_path.exists():
        print(f"❌ 数据库不存在: {db_path}")
        sys.exit(1)
    if not images_dir.exists():
        print(f"❌ 图片目录不存在: {images_dir}")
        sys.exit(1)

    print("=" * 80)
    print("🏷️  LLM 标注程序")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📂 图片: {images_dir}")
    print(f"📝 文本模式: {'摘要+导语 (Abstract+Lede)' if USE_LEDE else '仅摘要 (Abstract Only)'}")
    if USE_LEDE:
        print(f"💰 预期成本: ~¥0.6/张 (约为原方案 2 倍)")
    else:
        print(f"💰 预期成本: ~¥0.3/张")
    print(f"⚙️  并发: {args.workers}")
    if args.revive:
        print(f"🔄 重试模式: 启用")
    print()

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # 根据 revive 参数统计不同的任务
    cursor.execute("SELECT COUNT(*) FROM images")
    total_count = cursor.fetchone()[0]

    if args.revive:
        cursor.execute("SELECT COUNT(*) FROM images WHERE status IN ('washed', 'label_failed')")
        pending_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'label_failed'")
        failed_count = cursor.fetchone()[0]
        print(f"📊 总数: {total_count:,} | 待处理: {pending_count:,}（含 {failed_count:,} 失败）\n")
    else:
        cursor.execute("SELECT COUNT(*) FROM images WHERE status = 'washed'")
        pending_count = cursor.fetchone()[0]
        print(f"📊 总数: {total_count:,} | 待处理: {pending_count:,}\n")

    conn.close()

    if pending_count == 0:
        print("✅ 所有任务已完成")
        sys.exit(0)

    label_images_from_db(db_path, images_dir, args.workers, revive=args.revive, order=args.order)
    print("=" * 80)
    print("✅ 标注完成")
    print("=" * 80)

if __name__ == "__main__":
    main()
