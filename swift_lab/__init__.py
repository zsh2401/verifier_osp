"""
proj1st_qwen_swift - 基于 MS-SWIFT 的 Qwen-VL 跨模态事件提取

使用阿里巴巴开源的 MS-SWIFT 框架，对 Qwen-VL 进行 LoRA 微调，
实现跨模态事件提取任务。

模块结构：
- prepare_data.py - M2E2 数据集适配
- train.sh - 训练脚本
- infer.py - 推理脚本
- eval.py - 评估脚本

使用方法：
    # 1. 准备数据
    python -m src.proj1st_qwen_swift.prepare_data

    # 2. 训练模型
    bash src/proj1st_qwen_swift/train.sh

    # 3. 推理
    python -m src.proj1st_qwen_swift.infer \
        --checkpoint checkpoints/proj1st_qwen_swift/best_model \
        --test_file dataset/qwen_swift_format/test.jsonl

    # 4. 评估
    python -m src.proj1st_qwen_swift.eval \
        --checkpoint checkpoints/proj1st_qwen_swift/best_model \
        --test_file dataset/qwen_swift_format/test.jsonl
"""

__version__ = "0.1.0"
__author__ = "Verifier Project"
