"""
基于 MS-SWIFT 的 Verifier 实现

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

from .swift_verifier import SwiftVerifier

__all__ = [
    "SwiftVerifier",
]
