#!/usr/bin/env python3
"""
Token Counter for Dataset Entries

计算数据集 entry 的 token 数量，支持 SFT 和 RL 格式。

数据集 entry 格式:
- SFT: {"messages": [...], "images": [...]}
- RL:  {"messages": [...], "images": [...], "solution": "..."}

用法:
    from src.dataset_factory.naive.token_counter import TokenCounter

    counter = TokenCounter(model_name="Qwen/Qwen3-VL-2B-Instruct")

    entry = {"messages": [...], "images": ["path/to/image.jpg"]}

    # 只计算文本 tokens
    result = counter.count(entry, include_image=False)

    # 计算文本 + 图片 tokens（会读取实际图片尺寸）
    result = counter.count(entry, include_image=True)

    # result = {"text_tokens": 100, "image_tokens": 256, "total_tokens": 356}
"""

from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import json


class TokenCounter:
    """
    数据集 entry 的 token 计数器

    使用 Qwen3-VL 的 processor 进行真实 token 计算
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        trust_remote_code: bool = True
    ):
        """
        初始化 TokenCounter

        Args:
            model_name: 模型名称或路径，用于加载 tokenizer 和 processor
            trust_remote_code: 是否信任远程代码
        """
        self.model_name = model_name
        self._tokenizer = None
        self._processor = None
        self._trust_remote_code = trust_remote_code

    @property
    def tokenizer(self):
        """懒加载 tokenizer"""
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self._trust_remote_code
            )
        return self._tokenizer

    @property
    def processor(self):
        """懒加载 processor"""
        if self._processor is None:
            from transformers import AutoProcessor
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=self._trust_remote_code
            )
        return self._processor

    def _count_text_tokens(self, text: str) -> int:
        """
        计算文本的 token 数量

        Args:
            text: 输入文本

        Returns:
            token 数量
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _count_image_tokens(self, image_path: str) -> int:
        """
        使用 processor 计算图片的真实 token 数量

        Args:
            image_path: 图片路径

        Returns:
            token 数量
        """
        if not image_path:
            return 0

        try:
            from PIL import Image
            from qwen_vl_utils import process_vision_info

            # 构建 Qwen-VL 格式的消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": "describe"}
                    ]
                }
            ]

            # 使用 processor 处理
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            )

            # 计算图片 token 数（总 token 数减去文本 token 数）
            total_tokens = inputs.input_ids.shape[1]

            # 计算纯文本的 token 数
            text_only_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"}
                    ]
                }
            ]
            text_only = self.processor.apply_chat_template(
                text_only_messages, tokenize=False, add_generation_prompt=True
            )
            text_only_inputs = self.processor(
                text=[text_only],
                images=None,
                videos=None,
                padding=True,
                return_tensors="pt"
            )
            text_only_tokens = text_only_inputs.input_ids.shape[1]

            return total_tokens - text_only_tokens

        except Exception as e:
            print(f"⚠️  无法计算图片 tokens ({image_path}): {e}")
            return 0

    def _count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """
        计算 messages 的 token 数量

        Args:
            messages: 消息列表，每个消息包含 role 和 content

        Returns:
            token 数量
        """
        total = 0
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            # 计算 role 和 content 的 tokens
            # 加上特殊 token 的开销（约 4 个 token per message）
            total += self._count_text_tokens(role)
            total += self._count_text_tokens(content)
            total += 4  # 特殊 token 开销 (<|im_start|>, role, \n, <|im_end|>)

        return total

    def count(
        self,
        entry: Dict[str, Any],
        include_image: bool = False
    ) -> Dict[str, int]:
        """
        计算数据集 entry 的 token 数量

        Args:
            entry: 数据集 entry，格式为:
                   - SFT: {"messages": [...], "images": [...]}
                   - RL:  {"messages": [...], "images": [...], "solution": "..."}
            include_image: 是否计算图片 tokens（会读取实际图片尺寸）

        Returns:
            字典，包含:
            - text_tokens: 文本 token 数量
            - image_tokens: 图片 token 数量
            - total_tokens: 总 token 数量
        """
        text_tokens = 0
        image_tokens = 0

        # 1. 计算 messages tokens
        messages = entry.get("messages", [])
        text_tokens += self._count_messages_tokens(messages)

        # 2. 计算 solution tokens (RL 格式)
        solution = entry.get("solution", "")
        if solution:
            text_tokens += self._count_text_tokens(solution)

        # 3. 计算图片 tokens
        if include_image:
            images = entry.get("images", [])
            for img_path in images:
                image_tokens += self._count_image_tokens(img_path)

        return {
            "text_tokens": text_tokens,
            "image_tokens": image_tokens,
            "total_tokens": text_tokens + image_tokens
        }

    def count_batch(
        self,
        entries: List[Dict[str, Any]],
        include_image: bool = False
    ) -> List[Dict[str, int]]:
        """
        批量计算 token 数量

        Args:
            entries: 数据集 entry 列表
            include_image: 是否计算图片 tokens

        Returns:
            每个 entry 的 token 统计列表
        """
        return [
            self.count(entry, include_image)
            for entry in entries
        ]

    def count_file(
        self,
        file_path: Union[str, Path],
        include_image: bool = False
    ) -> Dict[str, Any]:
        """
        计算 JSONL 文件中所有 entry 的 token 统计

        Args:
            file_path: JSONL 文件路径
            include_image: 是否计算图片 tokens

        Returns:
            统计信息字典，包含:
            - count: entry 数量
            - text_tokens: 文本 token 统计 (total, mean, min, max)
            - image_tokens: 图片 token 统计 (total, mean, min, max)
            - total_tokens: 总 token 统计 (total, mean, min, max)
            - details: 每个 entry 的详细统计
        """
        file_path = Path(file_path)
        details = []

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    result = self.count(entry, include_image)
                    details.append(result)

        if not details:
            return {
                "count": 0,
                "text_tokens": {"total": 0, "mean": 0, "min": 0, "max": 0},
                "image_tokens": {"total": 0, "mean": 0, "min": 0, "max": 0},
                "total_tokens": {"total": 0, "mean": 0, "min": 0, "max": 0},
                "details": []
            }

        text_list = [d["text_tokens"] for d in details]
        image_list = [d["image_tokens"] for d in details]
        total_list = [d["total_tokens"] for d in details]

        return {
            "count": len(details),
            "text_tokens": {
                "total": sum(text_list),
                "mean": sum(text_list) / len(text_list),
                "min": min(text_list),
                "max": max(text_list)
            },
            "image_tokens": {
                "total": sum(image_list),
                "mean": sum(image_list) / len(image_list),
                "min": min(image_list),
                "max": max(image_list)
            },
            "total_tokens": {
                "total": sum(total_list),
                "mean": sum(total_list) / len(total_list),
                "min": min(total_list),
                "max": max(total_list)
            },
            "details": details
        }


def main():
    """命令行入口"""
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description='计算数据集 entry 的 token 数量',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        'input',
        type=str,
        help='输入 JSONL 文件路径'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='Qwen/Qwen3-VL-2B-Instruct',
        help='模型名称或路径 (默认: Qwen/Qwen3-VL-2B-Instruct)'
    )
    parser.add_argument(
        '--include-image',
        action='store_true',
        help='是否计算图片 tokens（会读取实际图片尺寸）'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出统计结果到 JSON 文件'
    )

    args = parser.parse_args()

    print(f"📊 Token Counter")
    print(f"=" * 60)
    print(f"📂 输入文件: {args.input}")
    print(f"🤖 模型: {args.model}")
    print(f"🖼️  计算图片: {'是' if args.include_image else '否'}")
    print()

    # 初始化计数器
    print("⏳ 加载 tokenizer...")
    counter = TokenCounter(model_name=args.model)

    # 计算统计
    print("⏳ 计算 tokens...")

    # 先统计行数
    with open(args.input, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for line in f if line.strip())

    # 逐行计算
    details = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc="  处理中", ncols=100):
            if line.strip():
                entry = json.loads(line)
                result = counter.count(
                    entry,
                    include_image=args.include_image
                )
                details.append(result)

    # 统计结果
    if not details:
        print("⚠️  没有找到有效数据")
        return

    text_list = [d["text_tokens"] for d in details]
    image_list = [d["image_tokens"] for d in details]
    total_list = [d["total_tokens"] for d in details]

    stats = {
        "count": len(details),
        "text_tokens": {
            "total": sum(text_list),
            "mean": sum(text_list) / len(text_list),
            "min": min(text_list),
            "max": max(text_list)
        },
        "image_tokens": {
            "total": sum(image_list),
            "mean": sum(image_list) / len(image_list),
            "min": min(image_list),
            "max": max(image_list)
        },
        "total_tokens": {
            "total": sum(total_list),
            "mean": sum(total_list) / len(total_list),
            "min": min(total_list),
            "max": max(total_list)
        }
    }

    print()
    print(f"📊 统计结果")
    print(f"=" * 60)
    print(f"   样本数量: {stats['count']:,}")
    print()
    print(f"   📝 文本 Tokens:")
    print(f"      总计: {stats['text_tokens']['total']:,}")
    print(f"      平均: {stats['text_tokens']['mean']:.1f}")
    print(f"      最小: {stats['text_tokens']['min']:,}")
    print(f"      最大: {stats['text_tokens']['max']:,}")
    print()
    print(f"   🖼️  图片 Tokens:")
    print(f"      总计: {stats['image_tokens']['total']:,}")
    print(f"      平均: {stats['image_tokens']['mean']:.1f}")
    print(f"      最小: {stats['image_tokens']['min']:,}")
    print(f"      最大: {stats['image_tokens']['max']:,}")
    print()
    print(f"   📦 总 Tokens:")
    print(f"      总计: {stats['total_tokens']['total']:,}")
    print(f"      平均: {stats['total_tokens']['mean']:.1f}")
    print(f"      最小: {stats['total_tokens']['min']:,}")
    print(f"      最大: {stats['total_tokens']['max']:,}")

    # 输出到文件
    if args.output:
        stats["details"] = details
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print()
        print(f"💾 统计结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
