#!/usr/bin/env python3
"""
Step 05: 清洗图片

使用 SigLIP 模型对图片进行多阶段清洗，过滤低质量/非新闻图片

用法:
    python -m src.dataset_factory.nytimes.step05_wash \
        --index-db nytimes.db \
        --in-table mm_jumbo \
        --out-table mm_washed \
        --workers 2
"""

import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union
from threading import Thread
from queue import Queue, Empty

import torch
from tqdm import tqdm
from sqlalchemy import text
from transformers import pipeline as create_pipeline

from .db import get_engine, get_session, create_mm_table_class, RawArticle


# ============================================================================
# 清洗阈值配置
# ============================================================================
THRESHOLD_NEGATIVE_SAMPLE: float = 0.005
THRESHOLD_POSITIVE_SAMPLE: float = 0.005
THRESHOLD_TEXT_IMAGE_CONSISTENCY: float = 0.005
THRESHOLD_EVENT_RELEVANCE: float = 0.005


# ============================================================================
# 提示词配置
# ============================================================================
POSITIVE_PROMPTS: List[str] = [
    "a clear photograph of a real world news event",
    "a journalism photo of people or scenery",
    "a high quality news image",
    "picture with peoples and actions",
    "a photojournalism image capturing a real-world event",
    "a news photograph showing a specific scene or incident",
    "a candid shot of people interacting in a public setting",
    "a photograph documenting an ongoing activity",
    "a picture of people interacting with each other.",
    "a picture of people eyesight on others.",
    "a scene showing the aftermath of an event",
    "an environmental photo showing specific context"
]

NEGATIVE_PROMPTS: List[str] = [
    "an image with text saying image not available",
    "a graphic icon with a camera symbol",
    "a solid background with an error message",
    "a screenshot of a website error",
    "a digital map of a geographic region",
    "a statistical chart or data plot",
    "a digital illustration or cartoon",
    "a blurry low quality image",
    "a portrait headshot of a person",
    "a professional headshot photo",
    "a close-up portrait of a single face",
    "food photography showing dishes or ingredients",
    "a close-up of a meal or dessert",
    "cooking ingredients on a table",
    "a dish presentation or food styling",
    "product display on white background",
    "isolated object showcase",
    "commercial product photography",
    "a tool or equipment photo",
    "medical device or equipment image",
    "laboratory equipment photo",
    "scientific instrument image",
    "icon or symbol graphic",
    "logo or brand mark",
    "infographic element",
    "digital illustration with text",
    "empty room or building interior",
    "architectural detail without people",
    "still life photography",
    "landscape without human activity",
    "a placeholder image with text 'image not available' or '404'",
    "a solid background with a warning icon or error message",
    "a blurry, low-resolution thumbnail or pixelated image",
    "a digital infographic, map, or statistical chart",
    "a screenshot of a software interface or website text",
    "a slide presentation or document scan"
]

EVENT_PROMPTS: List[str] = [
    "photojournalism capturing a real event",
    "a candid shot of people interacting",
    "documentary photography",
    "a news photo with contextual background",
    "people in a public setting",
    "a scene showing ongoing action",
    "a photo of a disaster aftermath",
    "a landscape showing environmental changes"
]

NON_EVENT_PROMPTS: List[str] = [
    "a staged stock photo",
    "commercial studio photography with artificial lighting",
    "a professional headshot on a plain background",
    "an isolated object on a white background",
    "a product shot for e-commerce",
    "close-up food photography",
    "a static architectural detail without people",
    "a scanned document or paper",
    "a screenshot of software or website",
    "digital art or generated image"
]


def init_pipelines(
    model_name: str = "google/siglip2-giant-opt-patch16-256",
    pipelines_per_gpu: int = 1,
    verbose: bool = True
) -> List[Tuple[str, Any]]:
    """根据 GPU 情况初始化 pipelines"""
    pipelines: List[Tuple[str, Any]] = []

    if torch.backends.mps.is_available():
        if verbose:
            print(f"检测到 MPS 设备，创建 {pipelines_per_gpu} 个 pipeline(s)...")
        device = "mps"
        dtype = torch.float16

        for i in range(pipelines_per_gpu):
            pipe = create_pipeline(
                task="zero-shot-image-classification",
                model=model_name,
                device=device,
                model_kwargs={"ignore_mismatched_sizes": True},
                torch_dtype=dtype
            )
            pipelines.append((device, pipe))
            if verbose:
                print(f"Pipeline {i+1}/{pipelines_per_gpu} 已创建在 {device}")

    elif torch.cuda.is_available():
        cuda_count = torch.cuda.device_count()
        if verbose:
            print(f"检测到 {cuda_count} 个 CUDA 设备，每个设备创建 {pipelines_per_gpu} 个 pipeline(s)...")

        for gpu_idx in range(cuda_count):
            device = f"cuda:{gpu_idx}"
            dtype = torch.bfloat16

            for pipeline_idx in range(pipelines_per_gpu):
                pipe = create_pipeline(
                    task="zero-shot-image-classification",
                    model=model_name,
                    device=device,
                    model_kwargs={"ignore_mismatched_sizes": True},
                    torch_dtype=dtype
                )
                pipelines.append((device, pipe))
                if verbose:
                    print(f"Pipeline {pipeline_idx+1}/{pipelines_per_gpu} 已创建在 {device}")

    else:
        if verbose:
            print(f"未检测到 GPU，使用 CPU，创建 {pipelines_per_gpu} 个 pipeline(s)...")
        device = "cpu"
        dtype = torch.float32

        for i in range(pipelines_per_gpu):
            pipe = create_pipeline(
                task="zero-shot-image-classification",
                model=model_name,
                device=device,
                model_kwargs={"ignore_mismatched_sizes": True},
                torch_dtype=dtype
            )
            pipelines.append((device, pipe))
            if verbose:
                print(f"Pipeline {i+1}/{pipelines_per_gpu} 已创建在 {device}")

    return pipelines


def predict(
    pipeline: Any,
    abstracts: List[str],
    image_paths: List[str],
    pbar: Any = None,
    stats: Dict[str, int] = None
) -> List[bool]:
    """批量判断图片是否应该保留（四阶段流水线清洗策略）"""
    n = len(abstracts)
    results: List[bool] = [True] * n

    def log(msg: str) -> None:
        if pbar:
            pbar.write(msg)
        else:
            print(msg)

    # 阶段零：图片完整性检查
    for idx in range(n):
        image_path = image_paths[idx]
        abstract = abstracts[idx]
        full_image_path = Path(image_path)

        if not full_image_path.exists():
            log(f"❌ {full_image_path} - 文件不存在")
            results[idx] = False
        elif full_image_path.stat().st_size == 0:
            log(f"❌ {full_image_path} - 文件为空")
            results[idx] = False
        else:
            try:
                from PIL import Image
                with Image.open(full_image_path) as img:
                    img.verify()
            except Exception:
                log(f"❌ {full_image_path} - 文件损坏")
                results[idx] = False

    # 阶段一：负面样本过滤
    stage0_passed_indices = [i for i in range(n) if results[i]]
    if not stage0_passed_indices:
        return results

    stage0_passed_images = [image_paths[i] for i in stage0_passed_indices]
    all_candidates = POSITIVE_PROMPTS + NEGATIVE_PROMPTS

    classification_results = pipeline(stage0_passed_images, candidate_labels=all_candidates)

    for local_idx, result in enumerate(classification_results):
        global_idx = stage0_passed_indices[local_idx]
        abstract = abstracts[global_idx]
        full_path = Path(image_paths[global_idx])

        top_label = result[0]['label']
        top_score = result[0]['score']

        if top_label in NEGATIVE_PROMPTS and top_score > THRESHOLD_NEGATIVE_SAMPLE:
            log(f"❌ {full_path} - 命中负面标签: {top_label}")
            results[global_idx] = False
            if stats:
                stats['filtered_on_stage_1'] += 1
        elif top_label in POSITIVE_PROMPTS and top_score > THRESHOLD_POSITIVE_SAMPLE:
            log(f"✅ {full_path} - 命中正面标签: {top_label}")
        else:
            log(f"❌ {full_path} - 无法有效判别，保守剔除")
            results[global_idx] = False
            if stats:
                stats['filtered_on_stage_1'] += 1

    # 阶段二：图文一致性验证
    stage1_passed_indices = [i for i in range(n) if results[i]]
    if not stage1_passed_indices:
        return results

    for idx in stage1_passed_indices:
        abstract = abstracts[idx]
        image_path = image_paths[idx]
        full_path = Path(image_path)

        try:
            ensemble_prompts = [
                abstract[:200],
                f"a photo of {abstract[:200]}",
                f"news coverage showing {abstract[:200]}"
            ]

            result = pipeline(image_path, candidate_labels=ensemble_prompts)
            top_score = result[0]['score']

            if top_score > THRESHOLD_TEXT_IMAGE_CONSISTENCY:
                log(f"✅ {full_path} - 通过图文一致性检查 (得分: {top_score:.4f})")
            else:
                results[idx] = False
                if stats:
                    stats['filtered_on_stage_2'] += 1
                log(f"❌ {full_path} - 图文一致性低 (得分: {top_score:.4f})")
        except Exception:
            results[idx] = False
            if stats:
                stats['filtered_on_stage_2'] += 1

    # 阶段三：事件相关性检测
    stage2_passed_indices = [i for i in range(n) if results[i]]
    if not stage2_passed_indices:
        return results

    for idx in stage2_passed_indices:
        abstract = abstracts[idx]
        image_path = image_paths[idx]
        full_path = Path(image_path)

        try:
            event_result = pipeline(image_path, candidate_labels=EVENT_PROMPTS + NON_EVENT_PROMPTS)
            top_event_label = event_result[0]['label']
            top_event_score = event_result[0]['score']

            if top_event_label in NON_EVENT_PROMPTS and top_event_score > THRESHOLD_EVENT_RELEVANCE:
                log(f"❌ {full_path} - 缺乏事件要素: {top_event_label}")
                results[idx] = False
                if stats:
                    stats['filtered_on_stage_3'] += 1
            else:
                log(f"✅ {full_path} - 通过事件要素检查: {top_event_label}")
        except Exception:
            pass

    return results


def main():
    parser = argparse.ArgumentParser(description='清洗图片')
    parser.add_argument('--index-db', '-d', required=True, help='数据库文件路径')
    parser.add_argument('--in-table', '-i', required=True, help='输入表名')
    parser.add_argument('--out-table', '-o', default=None, help='输出表名 (默认: {in_table}_washed)')
    parser.add_argument('--workers', '-w', type=int, default=1, help='每个 GPU 的 worker 数 (默认: 1)')
    parser.add_argument('--batch-size', '-b', type=int, default=32, help='批大小 (默认: 32)')

    args = parser.parse_args()

    db_path = Path(args.index_db)
    in_table = args.in_table
    out_table = args.out_table if args.out_table else f"{in_table}_washed"

    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    if not out_table.startswith('mm_'):
        raise ValueError(f"输出表名必须以 'mm_' 开头: {out_table}")

    # 图片目录
    media_dir = db_path.parent / 'media'

    print(f"数据库: {db_path}")
    print(f"输入表: {in_table}")
    print(f"输出表: {out_table}")
    print(f"图片目录: {media_dir}")
    print(f"Workers/GPU: {args.workers}")
    print(f"批大小: {args.batch_size}")
    print()

    # 获取引擎和会话
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    # 动态创建 ORM 类
    InTableClass = create_mm_table_class(in_table)
    OutTableClass = create_mm_table_class(out_table)

    # 读取所有记录
    print("读取记录...")
    records = session.query(InTableClass).all()
    total = len(records)
    print(f"共 {total:,} 条记录")

    # 准备数据
    print("准备数据...")
    all_records = []
    all_abstracts = []
    all_image_paths = []

    for record in tqdm(records, desc="加载中"):
        article = session.query(RawArticle).filter(RawArticle._id == record.article_id).first()
        abstract = article.abstract if article and article.abstract else ""

        # 构建图片路径
        image_path = record.local_path
        if not image_path:
            url = record.image_path
            relative_url = url.replace('https://www.nytimes.com/', '').replace('https://static01.nyt.com/', '')
            image_path = str(media_dir / relative_url)

        all_records.append(record)
        all_abstracts.append(abstract)
        all_image_paths.append(image_path)

    # 初始化 pipelines
    print("\n初始化模型...")
    pipelines = init_pipelines(pipelines_per_gpu=args.workers, verbose=True)
    worker_count = len(pipelines)
    print(f"共 {worker_count} 个 workers")

    # 创建任务队列
    task_queue: Queue = Queue()
    final_results: List[Union[bool, None]] = [None] * total

    stats = {
        'total': total,
        'processed': 0,
        'kept': 0,
        'rejected': 0,
        'filtered_on_stage_1': 0,
        'filtered_on_stage_2': 0,
        'filtered_on_stage_3': 0
    }

    # 创建子任务
    batch_size = args.batch_size
    sub_tasks = []
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        indexes = list(range(i, end))
        sub_tasks.append((indexes, all_abstracts[i:end], all_image_paths[i:end]))

    for sub_task in sub_tasks:
        task_queue.put(sub_task)

    # Worker 函数
    def worker(pipe, task_queue, final_results, stats, pbar):
        while True:
            try:
                indexes, abstracts, image_paths = task_queue.get(timeout=1)
                results = predict(pipe, abstracts, image_paths, pbar=pbar, stats=stats)

                for idx, result in zip(indexes, results):
                    final_results[idx] = result

                stats['processed'] += len(results)
                stats['kept'] += sum(results)
                stats['rejected'] += len(results) - sum(results)

                task_queue.task_done()
                pbar.update(1)
                pbar.set_postfix(kept=stats['kept'], rejected=stats['rejected'])
            except Empty:
                break
            except Exception as e:
                for idx in indexes:
                    final_results[idx] = True
                stats['processed'] += len(indexes)
                stats['kept'] += len(indexes)
                task_queue.task_done()
                pbar.update(1)

    # 创建进度条和启动 workers
    pbar = tqdm(total=len(sub_tasks), desc="清洗图片", unit="批次")

    worker_threads = []
    for device, pipe in pipelines:
        t = Thread(target=worker, args=(pipe, task_queue, final_results, stats, pbar))
        t.start()
        worker_threads.append(t)

    task_queue.join()
    for t in worker_threads:
        t.join()
    pbar.close()

    # 处理未更新的结果
    if None in final_results:
        print("警告: 部分结果未更新，使用保守策略（保留）")
        final_results = [r if r is not None else True for r in final_results]

    # 创建输出表
    print(f"\n创建表 {out_table}...")
    with engine.connect() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {out_table}"))
        conn.commit()
    OutTableClass.__table__.create(engine)

    # 插入通过清洗的记录
    print("插入清洗后的数据...")
    new_records = []
    for idx, passed in enumerate(final_results):
        if passed:
            record = all_records[idx]
            new_records.append(OutTableClass(
                article_id=record.article_id,
                image_path=record.image_path,
                local_path=record.local_path
            ))

    session.bulk_save_objects(new_records)
    session.commit()
    session.close()

    # 打印统计
    print()
    print("=" * 60)
    print("统计")
    print("=" * 60)
    print(f"  总数:       {stats['total']:>10,}")
    print(f"  保留:       {stats['kept']:>10,} ({stats['kept']/stats['total']*100:.2f}%)")
    print(f"  拒绝:       {stats['rejected']:>10,} ({stats['rejected']/stats['total']*100:.2f}%)")
    print()
    print("分阶段拒绝:")
    print(f"  阶段 1 (负面样本过滤):     {stats['filtered_on_stage_1']:>10,}")
    print(f"  阶段 2 (图文一致性验证):   {stats['filtered_on_stage_2']:>10,}")
    print(f"  阶段 3 (事件相关性检测):   {stats['filtered_on_stage_3']:>10,}")
    print("=" * 60)


if __name__ == '__main__':
    main()
