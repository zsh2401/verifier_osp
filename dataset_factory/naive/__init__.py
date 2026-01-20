"""
NAIVE 数据集工厂

基于 NYTimes 多模态数据构建验证器训练数据集。

Pipeline:
1. step01_create_db.py - 创建数据库，导入 CSV
2. step02_pick_multimodal.py - 筛选多模态文章
3. step03_dl_images.py - 下载图片
4. step04_even_pick.py - 均匀采样
5. step05_wash.py - 数据清洗
6. step06_label.py - LLM 标注
7. generate_samples.py - 生成正负样本
8. make_mixed_dataset.py - 生成混合数据集

工具:
- view_label.py - 查看标注结果
- drawing.py - 可视化工具
"""

from .db import (
    Base,
    RawArticle,
    MMArticle,
    MMLLabel,
    FeedbackSample,
    get_engine,
    get_session,
    init_db,
    create_mm_table_class,
    create_mml_table_class,
    create_feedback_sample_table_class,
)

__all__ = [
    "Base",
    "RawArticle",
    "MMArticle",
    "MMLLabel",
    "FeedbackSample",
    "get_engine",
    "get_session",
    "init_db",
    "create_mm_table_class",
    "create_mml_table_class",
    "create_feedback_sample_table_class",
]
