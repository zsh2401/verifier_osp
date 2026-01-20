"""统一的 SwiftVerifier 实现

支持:
- prompt_type: xmlcot | fulljson | internalized-token
- feedback_type: xmlcot | EVFP

Usage:
    >>> from src.swift_lab.verifiers import SwiftVerifier
    >>> verifier = SwiftVerifier(
    ...     model="Qwen/Qwen3-VL-4B-Instruct",
    ...     checkpoint="/path/to/checkpoint",
    ...     prompt_type="internalized-token",
    ...     feedback_type="EVFP",
    ...     batch_size=8,
    ...     window_seconds=0.5,
    ... )
    >>> is_correct, feedback = verifier.verify(text, image, events)
"""

import re
from pathlib import Path
from typing import Any, List, Optional, Tuple, TYPE_CHECKING

import torch

from swift.llm import PtEngine, RequestConfig, InferRequest
from swift.utils import seed_everything

from src.common.event_schema import EventList, VerifierFeedbackV2
from src.common.system_prompts import (
    get_verifier_system_prompt_v1,
    VERIFIER_SYSTEM_PROMPT_V2,
    get_verifier_system_prompt_v4,
)
from src.common.question4verifier import build_verifier_question
from src.infer.base import VerifierBase, VerificationError
from src.infer.types import VerifierResult

if TYPE_CHECKING:
    from src.infer.verifiers.batch import VerifyRequest, BatchAggregator


def clean_markdown_json(text: str) -> str:
    """清理 Markdown 代码块包裹的 JSON"""
    text = text.strip()
    # 移除 Qwen3 思考模式
    text = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)
    # 移除 ``` 包裹
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


class SwiftVerifier(VerifierBase):
    """
    统一的 Verifier 实现

    参数:
        model: 模型名称 (如 "Qwen/Qwen3-VL-4B-Instruct")
        checkpoint: LoRA checkpoint 路径
        prompt_type: 系统提示词类型
            - "xmlcot": V1 XML 格式提示词
            - "fulljson": V2 完整 JSON Schema 提示词
            - "internalized-token": V4 特殊 token 提示词
        feedback_type: 输出解析类型
            - "xmlcot": XML 格式解析 (提取 <Feedback> 标签)
            - "EVFP": JSON 格式解析 (转换为自然语言)
        batch_size: 批处理大小
        window_seconds: 批处理等待窗口期
        dtype: 推理精度

    Example:
        >>> verifier = SwiftVerifier(
        ...     model="Qwen/Qwen3-VL-4B-Instruct",
        ...     checkpoint="checkpoints/verifier_v4/checkpoint-222",
        ...     prompt_type="internalized-token",
        ...     feedback_type="EVFP",
        ...     batch_size=8,
        ...     window_seconds=0.5
        ... )
        >>> is_correct, feedback = verifier.verify(text, image, events)
    """

    # V4 特殊 token 文件路径
    V4_SPECIAL_TOKENS_FILE = Path(__file__).parent.parent.parent / "common" / "v4_special_tokens.txt"

    def __init__(
        self,
        model: str,
        checkpoint: Optional[str] = None,
        prompt_type: str = "internalized-token",
        feedback_type: str = "EVFP",
        batch_size: int = 4,
        window_seconds: float = 0.1,
        dtype: str = "bfloat16",
    ) -> None:
        # 验证参数
        valid_prompt_types = ("xmlcot", "fulljson", "internalized-token")
        valid_feedback_types = ("xmlcot", "EVFP")

        if prompt_type not in valid_prompt_types:
            raise ValueError(f"prompt_type 必须是 {valid_prompt_types} 之一")
        if feedback_type not in valid_feedback_types:
            raise ValueError(f"feedback_type 必须是 {valid_feedback_types} 之一")

        self.model = model
        self.checkpoint = checkpoint
        self.prompt_type = prompt_type
        self.feedback_type = feedback_type
        self.batch_size = batch_size
        self.window_seconds = window_seconds
        self.dtype = dtype

        # 加载模型
        self.engine = self._load_model()

        # 初始化批处理聚合器
        from src.infer.verifiers.batch import BatchAggregator
        self._aggregator: "BatchAggregator" = BatchAggregator(
            batch_size=self.batch_size,
            window_seconds=self.window_seconds,
            infer_fn=self._batch_infer
        )

    def _get_special_tokens(self) -> Optional[List[str]]:
        """加载 V4 特殊 token（仅 internalized-token 模式需要）"""
        if self.prompt_type != "internalized-token":
            return None
        if self.V4_SPECIAL_TOKENS_FILE.exists():
            with open(self.V4_SPECIAL_TOKENS_FILE, 'r', encoding='utf-8') as f:
                return [line.strip() for line in f if line.strip()]
        return None

    def _load_model(self) -> PtEngine:
        """加载模型"""
        seed_everything(42)
        special_tokens = self._get_special_tokens()

        if self.checkpoint:
            engine = PtEngine(
                self.model,
                adapters=[self.checkpoint],
                max_batch_size=self.batch_size,
                torch_dtype=self.dtype,
                device_map="auto",
                attn_impl="eager",  # 禁用 flash_attn，避免兼容性问题
                new_special_tokens=special_tokens,
            )
        else:
            engine = PtEngine(
                self.model,
                max_batch_size=self.batch_size,
                torch_dtype=self.dtype,
                device_map="auto",
                attn_impl="eager",  # 禁用 flash_attn，避免兼容性问题
                new_special_tokens=special_tokens,
            )
        return engine

    def _get_system_prompt(self) -> str:
        """根据 prompt_type 返回系统提示词"""
        if self.prompt_type == "xmlcot":
            return get_verifier_system_prompt_v1()
        elif self.prompt_type == "fulljson":
            return VERIFIER_SYSTEM_PROMPT_V2
        elif self.prompt_type == "internalized-token":
            return get_verifier_system_prompt_v4()
        else:
            raise ValueError(f"Unknown prompt_type: {self.prompt_type}")

    def _parse_xml_response(self, response: str) -> Tuple[bool, str]:
        """XML 格式解析（提取 <Feedback> 标签）"""
        feedback_match = re.search(
            r'<Feedback>(.*?)</Feedback>',
            response,
            re.DOTALL | re.IGNORECASE
        )
        if feedback_match:
            feedback = feedback_match.group(1).strip()
            is_correct = feedback.lower().startswith("correct")
            return (is_correct, feedback)
        raise ValueError(f"Failed to parse XML response: <Feedback> tag not found. Raw: {response[:200]}")

    def _parse_json_response(self, response: str) -> Tuple[bool, str]:
        """JSON 格式解析（EVFP 模式，转换为自然语言）- 快速失败"""
        from src.infer.feedback import feedback_to_natural_language

        cleaned = clean_markdown_json(response)

        try:
            feedback = VerifierFeedbackV2.model_validate_json(cleaned)
            nl_feedback = feedback_to_natural_language(feedback)
            return (feedback.correct, nl_feedback)
        except Exception as e:
            raise ValueError(f"Failed to parse JSON response: {e}. Raw: {response[:300]}")

    def _parse_response(self, response: str) -> Tuple[bool, str]:
        """根据 feedback_type 选择解析方式"""
        if self.feedback_type == "xmlcot":
            return self._parse_xml_response(response)
        else:  # EVFP
            return self._parse_json_response(response)

    def _prepare_image(self, image: Any) -> Optional[str]:
        """处理图像，返回文件路径或 None"""
        if image is None:
            return None
        if isinstance(image, str):
            return image
        if isinstance(image, Path):
            return str(image)
        raise ValueError(f"Unsupported image type: {type(image)}. Use file path.")

    def _batch_infer(self, requests: List["VerifyRequest"]) -> List[VerifierResult]:
        """批量推理（由 BatchAggregator 调用）"""
        # 推理前清理显存碎片
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        system_prompt = self._get_system_prompt()

        # 构建请求，同时保存每个请求的消息
        infer_requests = []
        all_messages = []  # 保存用于 debug 的消息
        for req in requests:
            question = build_verifier_question(
                text=req.text,
                events=[e.model_dump() for e in req.generated.root],
                normalize=True
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ]
            all_messages.append(messages)
            image_path = self._prepare_image(req.image)
            images = [image_path] if image_path else None
            infer_requests.append(InferRequest(messages=messages, images=images))

        # 推理配置
        config = RequestConfig(
            max_tokens=6122,
            temperature=0,
        )

        try:
            responses = self.engine.infer(infer_requests, config)

            # 解析结果 - 快速失败，解析错误直接抛出
            results: List[VerifierResult] = []
            for i, response in enumerate(responses):
                response_text = response.choices[0].message.content
                is_correct, feedback = self._parse_response(response_text)
                results.append(VerifierResult(
                    is_correct=is_correct,
                    feedback=feedback,
                    messages=all_messages[i]
                ))

            return results
        finally:
            # 推理后清理显存，防止碎片累积
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def verify(self, text: str, image: Any, generated: EventList) -> VerifierResult:
        """
        验证事件列表

        Args:
            text: 输入文本
            image: 输入图像 (文件路径或 None)
            generated: 待验证的事件列表

        Returns:
            VerifierResult: 包含判断结果、反馈和消息的结果对象
        """
        return self._aggregator.submit(text, image, generated)

    def __repr__(self) -> str:
        ckpt = self.checkpoint if self.checkpoint else "base"
        return (
            f"SwiftVerifier("
            f"model={self.model}, "
            f"checkpoint={ckpt}, "
            f"prompt_type={self.prompt_type}, "
            f"feedback_type={self.feedback_type})"
        )
