#!/usr/bin/env python3
"""
步骤 4: 清洗图片（Worker 池模式）

使用多个 worker 从共享任务队列中取任务并行处理
自动检测GPU并创建pipelines，每个pipeline对应一个worker
"""

from pathlib import Path
from typing import List, Dict, Union, Tuple, Any
from threading import Thread
from queue import Queue, Empty
import pandas as pd
import torch
import ast
from tqdm import tqdm
from transformers import pipeline as create_pipeline


# ============================================================================
# 清洗阈值配置（可手动调参）
# ============================================================================
THRESHOLD_NEGATIVE_SAMPLE: float = 0.005  # 阶段一：负面样本判定阈值（负面 prompt 得分超过此值则拒绝）
THRESHOLD_POSITIVE_SAMPLE: float = 0.005  # 阶段一：正面样本判定阈值（正面 prompt 得分超过此值则接受）
THRESHOLD_TEXT_IMAGE_CONSISTENCY: float = 0.005  # 阶段二：图文一致性阈值（得分低于此值则拒绝）
THRESHOLD_EVENT_RELEVANCE: float = 0.005  # 阶段三：事件相关性阈值（非事件 prompt 得分超过此值则拒绝）


# ============================================================================
# 提示词配置（可手动调整）
# ============================================================================

# 阶段一：正面样本提示词（符合新闻图片特征）
POSITIVE_PROMPTS: List[str] = [
    "a clear photograph of a real world news event",
    "a journalism photo of people or scenery",
    "a high quality news image",
    "picture with peoples and actions",
    
    # 核心：新闻现场
    "a photojournalism image capturing a real-world event", 
    "a news photograph showing a specific scene or incident",
    
    # 核心：人与环境的交互（事件抽取的关键）
    "a candid shot of people interacting in a public setting",
    "a photograph documenting an ongoing activity",
    
    "a picture of people interacting with each other."
    
    "a picture of people eyesight on others."
    
    # 补充：无人但有事件痕迹（如火灾现场、车祸现场）
    "a scene showing the aftermath of an event",
    "an environmental photo showing specific context"
]

# 阶段一：负面样本提示词（需要过滤的图片类型）
NEGATIVE_PROMPTS: List[str] = [
    # 原有的错误/图表类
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

    # 新增：食物类
    "food photography showing dishes or ingredients",
    "a close-up of a meal or dessert",
    "cooking ingredients on a table",
    "a dish presentation or food styling",

    # 新增：产品类
    "product display on white background",
    "isolated object showcase",
    "commercial product photography",
    "a tool or equipment photo",

    # 新增：医疗/科技类
    "medical device or equipment image",
    "laboratory equipment photo",
    "scientific instrument image",

    # 新增：图标/图形类
    "icon or symbol graphic",
    "logo or brand mark",
    "infographic element",
    "digital illustration with text",

    # 新增：静态场景类
    "empty room or building interior",
    "architectural detail without people",
    "still life photography",
    "landscape without human activity"
    
    # 占位符/错误 (SigLIP 对 OCR 敏感 [cite: 41])
    "a placeholder image with text 'image not available' or '404'",
    "a solid background with a warning icon or error message",
    "a blurry, low-resolution thumbnail or pixelated image",
    
    # 图表/数据 (事件抽取不需要这些)
    "a digital infographic, map, or statistical chart",
    "a screenshot of a software interface or website text",
    "a slide presentation or document scan"
]

# 阶段三：事件相关性提示词 - 正面（包含事件要素）
EVENT_PROMPTS: List[str] = [
    # 纪实/新闻感
    "photojournalism capturing a real event",
    "a candid shot of people interacting",
    "documentary photography",

    # 现场感
    "a news photo with contextual background",
    "people in a public setting",
    "a scene showing ongoing action",

    # 特殊新闻场景（防止误伤空镜）
    "a photo of a disaster aftermath",
    "a landscape showing environmental changes"
]

# 阶段三：事件相关性提示词 - 负面（缺乏事件要素）
NON_EVENT_PROMPTS: List[str] = [
    # 商业素材/摆拍感
    "a staged stock photo",
    "commercial studio photography with artificial lighting",
    "a professional headshot on a plain background",

    # 孤立物体/产品
    "an isolated object on a white background",
    "a product shot for e-commerce",
    "close-up food photography",

    # 纯静态/无上下文
    "a static architectural detail without people",
    "a scanned document or paper",
    "a screenshot of software or website",

    # 艺术/非现实
    "digital art or generated image"
]


def init_pipelines(
    model_name: str = "google/siglip2-giant-opt-patch16-256",
    pipelines_per_gpu: int = 1,
    verbose: bool = True
) -> List[Tuple[str, Any]]:
    """
    根据GPU情况初始化pipelines

    优先级: MPS > CUDA > CPU

    Args:
        model_name: SigLIP 模型名称
        pipelines_per_gpu: 每个 GPU 上创建的 pipeline 数量（影响 worker 数量）
        verbose: 是否打印详细信息

    Returns:
        List[Tuple[str, pipeline]]: [(device, pipeline), ...]
        例如: [("cuda:0", pipeline0), ("cuda:0", pipeline1), ("cuda:1", pipeline2), ...]
    """
    pipelines: List[Tuple[str, Any]] = []

    # 检查 MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        if verbose:
            print(f"🍎 检测到 MPS 设备，创建 {pipelines_per_gpu} 个 pipeline(s)...")
        device: str = "mps"
        dtype: torch.dtype = torch.float16

        for i in range(pipelines_per_gpu):
            pipeline: Any = create_pipeline(
                task="zero-shot-image-classification",
                model=model_name,
                device=device,
                model_kwargs={"ignore_mismatched_sizes": True},
                dtype=dtype
            )
            pipelines.append((device, pipeline))
            if verbose:
                print(f"✅ Pipeline {i+1}/{pipelines_per_gpu} 已创建在 {device}")

    # 检查 CUDA
    elif torch.cuda.is_available():
        cuda_count: int = torch.cuda.device_count()
        if verbose:
            print(f"🎮 检测到 {cuda_count} 个 CUDA 设备，每个设备创建 {pipelines_per_gpu} 个 pipeline(s)...")

        for gpu_idx in range(cuda_count):
            device: str = f"cuda:{gpu_idx}"
            dtype: torch.dtype = torch.bfloat16

            for pipeline_idx in range(pipelines_per_gpu):
                pipeline: Any = create_pipeline(
                    task="zero-shot-image-classification",
                    model=model_name,
                    device=device,
                    model_kwargs={"ignore_mismatched_sizes": True},
                    dtype=dtype
                )
                pipelines.append((device, pipeline))
                if verbose:
                    print(f"✅ Pipeline {pipeline_idx+1}/{pipelines_per_gpu} 已创建在 {device}")

    # CPU fallback
    else:
        if verbose:
            print(f"⚠️  未检测到 GPU，使用 CPU，创建 {pipelines_per_gpu} 个 pipeline(s)...")
        device: str = "cpu"
        dtype: torch.dtype = torch.float32

        for i in range(pipelines_per_gpu):
            pipeline: Any = create_pipeline(
                task="zero-shot-image-classification",
                model=model_name,
                device=device,
                model_kwargs={"ignore_mismatched_sizes": True},
                dtype=dtype
            )
            pipelines.append((device, pipeline))
            if verbose:
                print(f"✅ Pipeline {i+1}/{pipelines_per_gpu} 已创建在 {device}")

    return pipelines


# def infer_probs(pipeline:Any, paths:List[str], labels:List[str]):
#     : Any = pipeline(
#         stage0_passed_images,
#         candidate_labels=all_candidates,
#     )
#     pass
def predict(
    pipeline,
    articles: List[Union[pd.Series, Dict]],
    image_paths: List[str],
    verbose: bool = False,
    pbar: Any = None,
    stats: Dict[str, int] = None
) -> List[bool]:
    """
    批量判断图片是否应该保留（四阶段流水线清洗策略）

    阶段零：图片完整性检查 - 检查文件是否存在/损坏
    阶段一：负面样本过滤 - 过滤明显的非新闻图片（错误图/图表/物品特写等）
            扩展负面提示列表（31类），阈值 0.5
            预期通过率: ~80%

    阶段二：图文一致性验证 - 验证图文语义匹配度
            集成提示策略，阈值 0.55
            预期通过率: ~85%

    阶段三：事件相关性检测 - 检测图片是否包含事件要素（人物/动作/场景）
            事件性分类，阈值 0.5
            预期通过率: ~70%

    综合预期保留率: 80% × 85% × 70% ≈ 48%

    Args:
        pipeline: 预创建的 SigLIP pipeline
        articles: 文章数据列表（可以是 pandas Series 或 Dict）
        image_paths: 图片完整路径列表
        verbose: 是否打印详细日志
        pbar: 进度条对象
        stats: 统计信息字典（用于记录各阶段过滤数量）

    Returns:
        List[bool]: 每张图片是否保留（True=保留，False=拒绝）
    """
    n: int = len(articles)

    # 初始化结果数组，全部为 True
    results: List[bool] = [True] * n

    # 转换为统一格式 (pandas Series)
    article_rows: List[pd.Series] = []
    for item in articles:
        if isinstance(item, dict):
            article_rows.append(pd.Series(item))
        else:
            article_rows.append(item)

    def log(msg: str) -> None:
        if pbar:
            pbar.write(msg)
        else:
            print(msg)

    # ========================================================================
    # 阶段零：图片完整性检查
    # ========================================================================
    for idx in range(n):
        article_row = article_rows[idx]
        image_path = image_paths[idx]
        abstract: str = str(article_row.get('abstract', ''))
        full_image_path: Path = Path(image_path)

        if not full_image_path.exists():
            if verbose:
                log(f"❌ {full_image_path}\n   Abstract: {abstract}\n   原因: 文件不存在")
            results[idx] = False
        elif full_image_path.stat().st_size == 0:
            if verbose:
                log(f"❌ {full_image_path}\n   Abstract: {abstract}\n   原因: 文件为空")
            results[idx] = False
        else:
            # 尝试验证图片是否可以被 PIL 打开
            try:
                from PIL import Image
                with Image.open(full_image_path) as img:
                    img.verify()  # 验证图片完整性
            except Exception as e:
                if verbose:
                    log(f"❌ {full_image_path}\n   Abstract: {abstract}\n   原因: 文件损坏")
                results[idx] = False

    # ========================================================================
    # 阶段一：负面样本过滤（批量处理）
    # ========================================================================
    # 收集通过阶段零的图片索引
    stage0_passed_indices: List[int] = [i for i in range(n) if results[i]]

    if not stage0_passed_indices:
        return results

    stage0_passed_images: List[str] = [image_paths[i] for i in stage0_passed_indices]

    # 使用全局定义的 prompts
    all_candidates: List[str] = POSITIVE_PROMPTS + NEGATIVE_PROMPTS

    # 批量调用 pipeline
    classification_results: Any = pipeline(
        stage0_passed_images,
        candidate_labels=all_candidates,
    )

    # 处理结果（注意索引映射）
    for local_idx, result in enumerate(classification_results):
        global_idx: int = stage0_passed_indices[local_idx]
        article_row = article_rows[global_idx]
        full_path: Path = Path(image_paths[global_idx])
        abstract: str = str(article_row.get('abstract', ''))

        # print(full_path,result)
        top_label: str = result[0]['label']
        top_score: float = result[0]['score']
        # print(full_path, top_label, top_score)

        if top_label in NEGATIVE_PROMPTS and top_score > THRESHOLD_NEGATIVE_SAMPLE:
            # if verbose:
            log(f"❌ {full_path}\n   Abstract: {abstract}\n   命中负面标签：{top_label},{top_score}>{THRESHOLD_NEGATIVE_SAMPLE}")
            results[global_idx] = False
            if stats is not None:
                stats['filtered_on_stage_1'] += 1
        elif top_label in POSITIVE_PROMPTS and top_score > THRESHOLD_POSITIVE_SAMPLE:
            log(f"✅ {full_path}\n   Abstract: {abstract}\n   命中正面标签：{top_label},分数{top_score}>{THRESHOLD_POSITIVE_SAMPLE}")
        else:
            log(f"❌ {full_path}\n   Abstract: {abstract}\n   无法进行有效判别，保守剔除。{top_label=},分数{top_score=}")
            results[global_idx] = False
            if stats is not None:
                stats['filtered_on_stage_1'] += 1

    # ========================================================================
    # 阶段二：图文一致性验证
    # ========================================================================
    # 收集通过阶段一的图片索引
    stage1_passed_indices: List[int] = [i for i in range(n) if results[i]]

    if not stage1_passed_indices:
        return results

    for idx in stage1_passed_indices:
        article_row = article_rows[idx]
        image_path = image_paths[idx]
        full_path: Path = Path(image_path)
        abstract: str = str(article_row.get('abstract', ''))

        try:
            # 直接用 abstract 构建 ensemble prompts
            ensemble_prompts: List[str] = [
                abstract[:200],
                f"a photo of {abstract[:200]}",
                f"news coverage showing {abstract[:200]}"
            ]

            # 一次性获取所有 prompt 的相似度（SigLIP 输出独立分数）
            result: Any = pipeline(
                image_path,
                candidate_labels=ensemble_prompts
            )

            # 取头部得分
            top_score: float = result[0]['score']

            # 头部得分必须 >= THRESHOLD_TEXT_IMAGE_CONSISTENCY
            if top_score > THRESHOLD_TEXT_IMAGE_CONSISTENCY:
                log(f"✅ {full_path}\n   Abstract: {abstract}\n 通过图文一致性检查 (得分: {top_score}) > {THRESHOLD_TEXT_IMAGE_CONSISTENCY} 阈值")
            else:
                results[idx] = False
                if stats is not None:
                    stats['filtered_on_stage_2'] += 1
                log(f"❌ {full_path}\n   Abstract: {abstract}\n 图文一致性低 (头部得分: {top_score} <= {THRESHOLD_TEXT_IMAGE_CONSISTENCY})")
        except Exception as e:
            # 异常情况保守失败
            if verbose:
                log(f"❌ {full_path}\n   Abstract: {abstract}\n   原因: 处理异常")
            results[idx] = False
            if stats is not None:
                stats['filtered_on_stage_2'] += 1

    # ========================================================================
    # 阶段三：事件相关性检测
    # ========================================================================
    # 收集通过阶段二的图片索引
    stage2_passed_indices: List[int] = [i for i in range(n) if results[i]]

    if not stage2_passed_indices:
        return results

    for idx in stage2_passed_indices:
        article_row = article_rows[idx]
        image_path = image_paths[idx]
        full_path: Path = Path(image_path)
        abstract: str = str(article_row.get('abstract', ''))

        try:
            # 使用全局定义的事件相关性 prompts
            event_result: Any = pipeline(
                image_path,
                candidate_labels=EVENT_PROMPTS + NON_EVENT_PROMPTS
            )
            top_event_label: str = event_result[0]['label']
            top_event_score: float = event_result[0]['score']

            # 如果被分类为非事件类且分数高于显著阈值，则拒绝
            if top_event_label in NON_EVENT_PROMPTS and top_event_score > THRESHOLD_EVENT_RELEVANCE:
                log(f"❌ {full_path}\n   Abstract: {abstract}\n   缺乏事件要素 - 负面{top_event_label}的评分{top_event_score}>{THRESHOLD_EVENT_RELEVANCE}")
                results[idx] = False
                if stats is not None:
                    stats['filtered_on_stage_3'] += 1
                continue
            else:
                log(f"✅ {full_path}\n   Abstract: {abstract}\n   通过了事件要素检查 - {top_event_label}")
        except Exception as e:
            pass

    # # ========================================================================
    # # 最终打印所有通过的图片
    # # ========================================================================
    # if verbose:
    #     for idx in range(n):
    #         if results[idx]:
    #             article_row = article_rows[idx]
    #             full_path: Path = Path(image_paths[idx])
    #             abstract: str = str(article_row.get('abstract', ''))
    #             log(f"✅ {full_path}\n   Abstract: {abstract}")

    return results


def make_sub_task_set(
    articles: List[Union[pd.Series, Dict]],
    image_paths: List[str],
    batch_size: int = 32
) -> List[Tuple[List[int], List, List[str]]]:
    n: int = len(articles)
    sub_tasks: List[Tuple[List[int], List, List[str]]] = []
    for i in range(0, n, batch_size):
        end: int = min(i + batch_size, n)
        indexes: List[int] = list(range(i, end))
        sub_tasks.append((indexes, articles[i:end], image_paths[i:end]))
    return sub_tasks


def wash(
    articles: List[Union[pd.Series, Dict]],
    image_paths: List[str],
    batch_size: int = 32,
    pipelines_per_gpu: int = 1,
    verbose: bool = True
) -> List[bool]:
    """
    使用 worker 池模式清洗图片（自动检测GPU）

    Args:
        articles: 所有文章数据
        image_paths: 所有图片完整路径
        batch_size: 批大小
        pipelines_per_gpu: 每个 GPU 上创建的 pipeline 数量（影响并行度）
        verbose: 是否打印详细信息

    Returns:
        List[bool]: 清洗结果（按原始顺序）
    """
    n: int = len(articles)

    # 初始化 pipelines（自动检测GPU）
    if verbose:
        print(f"🚀 初始化 pipelines 处理 {n} 张图片（批大小: {batch_size}）...")
        print()

    pipelines: List[Tuple[str, Any]] = init_pipelines(pipelines_per_gpu=pipelines_per_gpu, verbose=verbose)
    worker_count: int = len(pipelines)

    if verbose:
        print(f"\n📦 创建 {worker_count} 个 workers（每个 pipeline 一个 worker）...")
        print()

    # 创建任务队列
    task_queue: Queue = Queue()

    # 创建最终结果数组（共享，GIL 保护）
    final_result: List[Union[bool, None]] = [None] * n

    # 统计信息（共享，GIL 保护）
    stats: Dict[str, int] = {
        'total': n,
        'processed': 0,
        'kept': 0,
        'rejected': 0,
        'filtered_on_stage_1': 0,
        'filtered_on_stage_2': 0,
        'filtered_on_stage_3': 0
    }

    # Worker 函数
    def worker(
        pipeline: Any,
        task_queue: Queue,
        final_result: List[bool],
        stats: Dict[str, int],
        pbar: Any
    ) -> None:
        while True:
            try:
                indexes: List[int]
                articles: List[Union[pd.Series, Dict]]
                image_paths: List[str]
                indexes, articles, image_paths = task_queue.get(timeout=1)
                results: List[bool] = predict(pipeline, articles, image_paths, verbose=True, pbar=pbar, stats=stats)

                for idx, result in zip(indexes, results):
                    final_result[idx] = result

                stats['processed'] += len(results)
                stats['kept'] += sum(results)
                stats['rejected'] += len(results) - sum(results)

                task_queue.task_done()
                pbar.update(1)
                pbar.set_postfix(kept=stats['kept'], rejected=stats['rejected'])
            except Empty:
                break
            except Exception:
                for idx in indexes:
                    final_result[idx] = True
                stats['processed'] += len(indexes)
                stats['kept'] += len(indexes)
                task_queue.task_done()
                pbar.update(1)
                pbar.set_postfix(kept=stats['kept'], rejected=stats['rejected'])

    # 创建子任务集并放入队列
    sub_task_set: List[Tuple[List[int], List, List[str]]] = make_sub_task_set(articles, image_paths, batch_size)
    for sub_task in sub_task_set:
        task_queue.put(sub_task)

    # 创建进度条
    pbar: Any = tqdm(total=len(sub_task_set), desc="清洗图片", unit="批次")

    # 创建并启动 worker 线程（每个 pipeline 一个 worker）
    worker_threads: List[Thread] = []
    for i, (device, pipeline_instance) in enumerate(pipelines):
        t: Thread = Thread(target=worker, args=(pipeline_instance, task_queue, final_result, stats, pbar))
        t.start()
        worker_threads.append(t)

    # 等待所有任务完成
    task_queue.join()

    # 等待所有 worker 线程退出
    for t in worker_threads:
        t.join()

    # 关闭进度条
    pbar.close()

    # 打印详细统计
    if verbose:
        print()
        print("=" * 80)
        print("📊 清洗统计")
        print("=" * 80)
        print(f"\n【总体】")
        print(f"  总数:       {stats['total']:>10,}")
        print(f"  保留:       {stats['kept']:>10,} ({stats['kept']/stats['total']*100:>5.2f}%)")
        print(f"  拒绝:       {stats['rejected']:>10,} ({stats['rejected']/stats['total']*100:>5.2f}%)")

        print(f"\n【分阶段拒绝统计】")
        print(f"  阶段 1 (负面样本过滤):     {stats['filtered_on_stage_1']:>10,} ({stats['filtered_on_stage_1']/stats['total']*100:>5.2f}%)")
        print(f"  阶段 2 (图文一致性验证):   {stats['filtered_on_stage_2']:>10,} ({stats['filtered_on_stage_2']/stats['total']*100:>5.2f}%)")
        print(f"  阶段 3 (事件相关性检测):   {stats['filtered_on_stage_3']:>10,} ({stats['filtered_on_stage_3']/stats['total']*100:>5.2f}%)")

        # 计算阶段 0 (完整性检查) 的拒绝数量
        stage0_filtered = stats['rejected'] - stats['filtered_on_stage_1'] - stats['filtered_on_stage_2'] - stats['filtered_on_stage_3']
        if stage0_filtered > 0:
            print(f"  阶段 0 (完整性检查):       {stage0_filtered:>10,} ({stage0_filtered/stats['total']*100:>5.2f}%)")

        print("=" * 80)
        print()

    # 检查是否所有结果都已更新
    if None in final_result:
        print("⚠️  警告: 部分结果未更新，使用保守策略（保留）")
        final_result = [r if r is not None else True for r in final_result]

    return final_result


# 测试代码
if __name__ == "__main__":
    from pathlib import Path

    # 测试数据
    test_articles: List[Dict[str, str]] = [
        {'abstract': f'Test article {i}', 'headline': f'Title {i}', 'multimedia': '[]'}
        for i in range(100)
    ]
    test_images: List[str] = [f'.cache/nytimes/with_images_downloaded/images/test{i}.jpg' for i in range(100)]

    # 运行测试
    print("=" * 80)
    print("测试 wash_images_2.py - Worker 池模式")
    print("=" * 80)
    print()

    results: List[bool] = wash(
        articles=test_articles,
        image_paths=test_images,
        batch_size=10,
        verbose=True
    )

    print(f"\n✅ 测试完成")
    print(f"📊 结果: {sum(results)}/{len(results)} 保留")
