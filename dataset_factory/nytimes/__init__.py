"""
NYT 数据集处理工具包

提供处理纽约时报数据集的工具函数和脚本
"""

from pathlib import Path

__version__ = "1.0.0"
__author__ = "Verifier Project"

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

# 数据路径
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "nytimes" / "processed"

# 输入输出路径
NYT_RAW_CSV = RAW_DATA_DIR / "nyt-metadata.csv"
NYT_MULTIMODAL_CSV = PROCESSED_DATA_DIR / "only-multi-modal.csv"
