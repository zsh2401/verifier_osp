"""
CMMEvents 数据集转换模块

将 CMMEvents 中文多模态事件数据集转换为项目的 EventList 格式，
用于泛化验证和训练数据增强。
"""

from .convert import convert_cmmevents_to_eventlist

__all__ = ["convert_cmmevents_to_eventlist"]
