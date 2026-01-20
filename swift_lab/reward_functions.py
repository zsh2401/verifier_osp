"""
Verifier GRPO 奖励函数

用于 MS-SWIFT GRPO 强化学习训练的自定义奖励函数。

使用方法:
    swift rlhf \
        --rlhf_type grpo \
        --external_plugins src/proj1st_swift/reward_functions.py \
        --reward_funcs verifier_format solution \
        ...
"""

import json
from typing import List
from copy import deepcopy

# MS-SWIFT 插件系统
from swift.plugin import ORM, orms

# JSON F1 评分器
from json_scorer import calculate_json_f1


# =============================================================================
# VerifierFeedbackV2 JSON Schema
# =============================================================================

REQUIRED_FIELDS = ["correct", "missing_events", "wrong_types", "missing_arguments", "wrong_roles"]


def validate_verifier_feedback_v2(text: str) -> float:
    """验证 VerifierFeedbackV2 格式，返回分数 [0.0, 1.0]"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return 0.0

    score = 0.0

    # 1. 检查必需字段是否存在 (0.5 分)
    missing_fields = [f for f in REQUIRED_FIELDS if f not in data]
    if not missing_fields:
        score += 0.5

    # 2. 检查 correct 字段类型 (0.1 分)
    if "correct" in data and isinstance(data["correct"], bool):
        score += 0.1

    # 3. 检查数组字段类型 (每个 0.1 分，共 0.4 分)
    array_fields = ["missing_events", "wrong_types", "missing_arguments", "wrong_roles"]
    for field in array_fields:
        if field in data and isinstance(data[field], list):
            score += 0.1

    return score


# =============================================================================
# 奖励函数 1: VerifierFeedbackV2 格式检查
# =============================================================================

class VerifierFormatReward(ORM):
    """检查输出是否符合 VerifierFeedbackV2 JSON 格式"""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = [validate_verifier_feedback_v2(c) for c in completions]
        print(f"[verifier_format rewards] {rewards}")
        return rewards


# =============================================================================
# 奖励函数 2: Solution F1 匹配
# =============================================================================

class SolutionReward(ORM):
    """基于标准答案计算 JSON F1 奖励（排除 correct 字段）"""

    def __call__(self, completions: List[str], solution: list[str], **kwargs) -> List[float]:
        rewards = []
        for i in range(len(completions)):
            try:
                # 解析 JSON
                comp_data = json.loads(completions[i])
                sol_data = json.loads(solution[i])

                # Deep copy 并删除 correct 字段
                comp_copy = deepcopy(comp_data)
                sol_copy = deepcopy(sol_data)
                comp_copy.pop("correct", None)
                sol_copy.pop("correct", None)

                # 转回字符串计算 F1
                comp_str = json.dumps(comp_copy, ensure_ascii=False)
                sol_str = json.dumps(sol_copy, ensure_ascii=False)

                rewards.append(calculate_json_f1(comp_str, sol_str))
            except json.JSONDecodeError:
                rewards.append(0.0)
        print(f"[solution rewards] {rewards}")
        return rewards


# =============================================================================
# 奖励函数 3: Correct 字段匹配
# =============================================================================

class CorrectReward(ORM):
    """检查 completion 的 correct 字段是否与 solution 一致"""

    def __call__(self, completions: List[str], solution: list[str], **kwargs) -> List[float]:
        rewards = []
        for i in range(len(completions)):
            try:
                comp_data = json.loads(completions[i])
                sol_data = json.loads(solution[i])
                comp_correct = comp_data.get("correct")
                sol_correct = sol_data.get("correct")
                rewards.append(1.0 if comp_correct == sol_correct else 0.0)
            except json.JSONDecodeError:
                rewards.append(0.0)
        print(f"[correct rewards] {rewards}")
        return rewards


# =============================================================================
# 注册到 MS-SWIFT
# =============================================================================

orms['verifier_format'] = VerifierFormatReward
orms['solution'] = SolutionReward
orms['correct'] = CorrectReward
