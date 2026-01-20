#!/usr/bin/env python3
"""
生成混合数据集

从 generate_samples.py 生成的 feedback_samples 表中读取数据，
生成多种训练和测试数据集：
- sft_rem_stct.jsonl (20%): SFT 格式记忆数据
- sft_schema.jsonl: Schema 理解数据（模板变体）
- sft_general.jsonl: 通用指令数据（防止过拟合）
- rl_train.jsonl (70%): RL 训练数据
- test.jsonl (10%): 测试集

使用方法:
    python -m src.dataset_factory.naive.make_mixed_dataset \
        --index-db /path/to/index.db \
        --in-table feedback_samples
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import argparse
import sys
import random
import copy
from tqdm import tqdm
from PIL import Image

from src.dataset_factory.naive.db import (
    get_engine,
    get_session,
    RawArticle,
    create_mml_table_class,
    create_feedback_sample_table_class
)
from src.common.system_prompts import VERIFIER_SYSTEM_PROMPT_V3
from src.common.question4generator import build_question
from src.common.question4verifier import build_verifier_question
from src.common.event_schema import VerifierFeedbackV2


# 图片验证缓存
_image_validation_cache: Dict[str, bool] = {}


def validate_image(image_path: str) -> bool:
    """验证图片是否有效（带缓存）"""
    if not image_path:
        return False

    # 检查缓存
    if image_path in _image_validation_cache:
        return _image_validation_cache[image_path]

    try:
        path = Path(image_path)
        if not path.exists():
            _image_validation_cache[image_path] = False
            return False
        with Image.open(path) as img:
            img.verify()
        # 再次打开确保可以读取
        with Image.open(path) as img:
            img.load()
        _image_validation_cache[image_path] = True
        return True
    except Exception:
        _image_validation_cache[image_path] = False
        return False


# ============================================================================
# 通用数据集加载
# ============================================================================

def load_general_instruction_samples(count: int = 1000) -> List[Dict]:
    """
    从 ModelScope 加载通用指令数据集（Alpaca-GPT4）

    Args:
        count: 加载的样本数量

    Returns:
        转换为 SFT 格式的样本列表
    """
    try:
        from modelscope.msdatasets import MsDataset
    except ImportError:
        print("⚠️  modelscope 未安装，跳过通用数据集加载")
        print("   安装命令: pip install modelscope")
        return []

    print(f"📥 从 ModelScope 加载 Alpaca-GPT4 数据集 ({count} 条)...")

    try:
        ds = MsDataset.load(
            "alpaca-gpt4-data-en",
            namespace="AI-ModelScope",
            split="train"
        )
    except Exception as e:
        print(f"⚠️  加载数据集失败: {e}")
        return []

    samples = []
    for i, item in enumerate(tqdm(ds, desc="  加载中", total=count, ncols=100)):
        if i >= count:
            break

        instruction = item.get('instruction', '')
        input_text = item.get('input', '') or ''
        output = item.get('output', '')

        if not instruction or not output:
            continue

        # 构建 user content
        if input_text:
            user_content = f"{instruction}\n\nInput: {input_text}"
        else:
            user_content = instruction

        # 转换为我们的 SFT 格式（无 system prompt）
        sample = {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": output}
            ],
            "images": []
        }
        samples.append(sample)

    print(f"✅ 加载完成: {len(samples)} 条")
    return samples


# ============================================================================
# Schema 模板定义
# ============================================================================

def get_schema_templates() -> List[Dict]:
    """
    获取 schema 理解模板（含变体）

    Returns:
        模板列表（只有 user 和 assistant，无 system）
    """
    # 获取 VerifierFeedbackV2 的 JSON Schema
    schema_str = json.dumps(VerifierFeedbackV2.model_json_schema(), ensure_ascii=False)

    # 正确输出示例
    correct_output = '{"correct": true, "missing_events": [], "wrong_types": [], "missing_arguments": [], "wrong_roles": []}'

    # 错误输出示例
    missing_event_output = '{"correct": false, "missing_events": [{"event_class": "Justice", "event_subtype": "Arrest-Jail", "trigger": "arrested"}], "wrong_types": [], "missing_arguments": [], "wrong_roles": []}'
    wrong_type_output = '{"correct": false, "missing_events": [], "wrong_types": [{"trigger": "meeting", "current": "Activity:Meeting", "correct": "Communication:Meet"}], "missing_arguments": [], "wrong_roles": []}'
    missing_arg_output = '{"correct": false, "missing_events": [], "wrong_types": [], "missing_arguments": [{"event_trigger": "arrested", "role": "Agent", "entity": "police"}], "wrong_roles": []}'
    wrong_role_output = '{"correct": false, "missing_events": [], "wrong_types": [], "missing_arguments": [], "wrong_roles": [{"entity": "John", "current_role": "Agent", "correct_role": "Patient"}]}'

    # 含义解释的变体回答
    meaning_answer = "When you see [VERIFY_MODE], it means I should verify a candidate event extraction. I will check:\n1. Event completeness - Are all events extracted?\n2. Event type accuracy - Are event classes and subtypes correct?\n3. Argument correctness - Are all arguments identified?\n4. Role assignments - Are argument roles correct?\n\nMy output will be a JSON object with fields: correct, missing_events, wrong_types, missing_arguments, wrong_roles."

    meaning_answer_short = "In [VERIFY_MODE], I verify event extractions and output JSON with: correct (bool), missing_events, wrong_types, missing_arguments, wrong_roles."

    meaning_answer_detailed = "[VERIFY_MODE] activates my verification capability. I analyze candidate event extractions against the source text/image and identify 4 types of errors:\n- Missing events that should be extracted\n- Wrong event type classifications\n- Missing arguments for events\n- Incorrect argument role assignments\nOutput is always structured JSON."

    # 错误类型解释的变体
    error_types_answer = "I can detect 4 types of errors:\n1. Missing Events: Complete events that were not extracted\n2. Wrong Event Types: Events with incorrect class:subtype classification\n3. Missing Arguments: Arguments that were not extracted for an event\n4. Wrong Argument Roles: Arguments with incorrect role assignments"

    error_types_answer_v2 = "Four error categories:\n- missing_events: Events present in source but not extracted\n- wrong_types: Events with incorrect class:subtype\n- missing_arguments: Arguments that should exist but don't\n- wrong_roles: Arguments with wrong role labels"

    # 字段解释的变体
    fields_answer = "The output JSON has 5 fields:\n- correct (bool): True if extraction is perfect, False otherwise\n- missing_events (list): Events that should be extracted but weren't\n- wrong_types (list): Events with incorrect class:subtype\n- missing_arguments (list): Arguments that should be extracted but weren't\n- wrong_roles (list): Arguments with incorrect role assignments"

    fields_answer_v2 = "Output structure:\n1. correct: boolean indicating if extraction has no errors\n2. missing_events: array of {event_class, event_subtype, trigger}\n3. wrong_types: array of {trigger, current, correct}\n4. missing_arguments: array of {event_trigger, role, entity}\n5. wrong_roles: array of {entity, current_role, correct_role}"

    return [
        # ========== 含义解释变体 ==========
        {
            "messages": [
                {"role": "user", "content": "What does [VERIFY_MODE] mean?"},
                {"role": "assistant", "content": meaning_answer}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What should I expect when I see [VERIFY_MODE]?"},
                {"role": "assistant", "content": meaning_answer}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Explain [VERIFY_MODE] mode."},
                {"role": "assistant", "content": meaning_answer_detailed}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "How do I respond to [VERIFY_MODE]?"},
                {"role": "assistant", "content": meaning_answer_short}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "[VERIFY_MODE] - what does this trigger?"},
                {"role": "assistant", "content": meaning_answer_short}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What is the purpose of [VERIFY_MODE]?"},
                {"role": "assistant", "content": meaning_answer_detailed}
            ],
            "images": []
        },

        # ========== 输出格式 JSON Schema 变体 ==========
        {
            "messages": [
                {"role": "user", "content": "What is the required output format for [VERIFY_MODE]?"},
                {"role": "assistant", "content": schema_str}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Show me the JSON schema for [VERIFY_MODE] output."},
                {"role": "assistant", "content": schema_str}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What's the output schema in [VERIFY_MODE]?"},
                {"role": "assistant", "content": schema_str}
            ],
            "images": []
        },

        # ========== 正确输出示例变体 ==========
        {
            "messages": [
                {"role": "user", "content": "Show me an example output when the extraction is correct."},
                {"role": "assistant", "content": correct_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What do you output if there are no errors?"},
                {"role": "assistant", "content": correct_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Example of a perfect extraction verification?"},
                {"role": "assistant", "content": correct_output}
            ],
            "images": []
        },

        # ========== 错误输出示例变体 ==========
        {
            "messages": [
                {"role": "user", "content": "Show me an example output when an event is missing."},
                {"role": "assistant", "content": missing_event_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What if the extraction missed an event?"},
                {"role": "assistant", "content": missing_event_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Example output for wrong event type?"},
                {"role": "assistant", "content": wrong_type_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Show output when event classification is wrong."},
                {"role": "assistant", "content": wrong_type_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What if an argument is missing?"},
                {"role": "assistant", "content": missing_arg_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Example for missing argument error?"},
                {"role": "assistant", "content": missing_arg_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Show output when argument role is wrong."},
                {"role": "assistant", "content": wrong_role_output}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Example of wrong role assignment?"},
                {"role": "assistant", "content": wrong_role_output}
            ],
            "images": []
        },

        # ========== 错误类型解释变体 ==========
        {
            "messages": [
                {"role": "user", "content": "What types of errors can you detect?"},
                {"role": "assistant", "content": error_types_answer}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What errors does [VERIFY_MODE] check for?"},
                {"role": "assistant", "content": error_types_answer_v2}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "List the error categories in verification."},
                {"role": "assistant", "content": error_types_answer}
            ],
            "images": []
        },

        # ========== 字段解释变体 ==========
        {
            "messages": [
                {"role": "user", "content": "Explain the output fields."},
                {"role": "assistant", "content": fields_answer}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "What are the fields in the verification output?"},
                {"role": "assistant", "content": fields_answer_v2}
            ],
            "images": []
        },
        {
            "messages": [
                {"role": "user", "content": "Describe each field in the JSON output."},
                {"role": "assistant", "content": fields_answer}
            ],
            "images": []
        },
    ]


# ============================================================================
# 数据转换函数
# ============================================================================

def get_article(session, article_id: str) -> Dict:
    """
    从数据库获取文章信息

    Args:
        session: SQLAlchemy session
        article_id: 文章 ID

    Returns:
        文章信息字典
    """
    article = session.query(RawArticle).filter(RawArticle._id == article_id).first()
    if not article:
        return {'abstract': '', 'lead_paragraph': ''}

    return {
        'abstract': article.abstract or '',
        'lead_paragraph': article.lead_paragraph or ''
    }


def get_image_path_from_truth(session, truth_table: str, truth_id: int) -> str:
    """
    从 truth_table 获取图片路径

    Args:
        session: SQLAlchemy session
        truth_table: 来源表名（如 mml_jumbo_even_picked_washed_labeled）
        truth_id: 标注记录 ID

    Returns:
        图片路径，如果找不到则返回空字符串
    """
    MMLabelClass = create_mml_table_class(truth_table)
    label_row = session.query(MMLabelClass).filter(MMLabelClass.id == truth_id).first()
    if label_row and label_row.image_path:
        return label_row.image_path
    return ''


def convert_to_sft_format(
    sample_row,
    article: Dict,
    image_path: str = ''
) -> Dict:
    """
    将 FeedbackSample 转换为 SFT 格式

    Args:
        sample_row: FeedbackSample ORM 对象
        article: 文章信息（包含 abstract, lead_paragraph）
        image_path: 图片路径（可选）

    Returns:
        SFT 格式的样本（包含 [VERIFY_MODE] system prompt）
    """
    # 构建文本内容
    abstract = article.get('abstract', '')
    lede = article.get('lead_paragraph', '')
    text = build_question(abstract, lede if lede else None)

    # 解析 input (event list)
    events = json.loads(sample_row.input)

    # 构建 user content
    user_content = build_verifier_question(text, events, normalize=False)

    # 构建 assistant content (直接使用 gold)
    assistant_content = sample_row.gold

    # 使用 [VERIFY_MODE] 触发词作为 system prompt
    system_prompt = VERIFIER_SYSTEM_PROMPT_V3

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ],
        "images": [image_path] if image_path else []
    }


def convert_to_rl_format(
    sample_row,
    article: Dict,
    image_path: str
) -> Dict:
    """
    将 FeedbackSample 转换为 RL 格式

    Args:
        sample_row: FeedbackSample ORM 对象
        article: 文章信息（包含 abstract, lead_paragraph）
        image_path: 图片路径

    Returns:
        RL 格式的样本（无 assistant，有 solution）
        格式：
        - system: [VERIFY_MODE] 触发词
        - user: 构建的验证问题
        - images: 图片路径列表
        - solution: gold 标准答案
    """
    # 构建文本内容
    abstract = article.get('abstract', '')
    lede = article.get('lead_paragraph', '')
    text = build_question(abstract, lede if lede else None)

    # 解析 input (event list)
    events = json.loads(sample_row.input)

    # 构建 user content
    user_content = build_verifier_question(text, events, normalize=False)

    # RL 格式使用极简的 [VERIFY_MODE] 提示词
    rl_system_prompt = VERIFIER_SYSTEM_PROMPT_V3

    return {
        "messages": [
            {"role": "system", "content": rl_system_prompt},
            {"role": "user", "content": user_content}
        ],
        "images": [image_path] if image_path else [],
        "solution": sample_row.gold
    }


def generate_schema_samples(target_count: int) -> List[Dict]:
    """
    生成 schema 理解样本（模板复制）

    Args:
        target_count: 目标样本数量

    Returns:
        Schema 样本列表
    """
    templates = get_schema_templates()

    samples = []
    while len(samples) < target_count:
        for template in templates:
            if len(samples) >= target_count:
                break
            # 深拷贝模板
            sample = copy.deepcopy(template)
            samples.append(sample)

    return samples


# ============================================================================
# 主函数
# ============================================================================

def make_mixed_dataset(
    db_path: Path,
    in_table: str,
    seed: int = 42,
    schema_count: int = 300,
    general_count: int = 2000
) -> None:
    """
    生成混合数据集

    工作流程:
    1. 读取 feedback_samples 表
    2. 随机打乱
    3. 划分 5% SFT + 85% RL + 10% Test
    4. 生成 schema 样本
    5. 加载通用指令数据
    6. 输出到 JSONL 文件

    Args:
        db_path: 数据库路径
        in_table: 输入表名（feedback_samples）
        seed: 随机种子
        schema_count: schema 模板样本数量（默认 300）
        general_count: 通用指令数据数量（默认 2000）
    """
    random.seed(seed)

    print("=" * 80)
    print("📦 生成混合数据集")
    print("=" * 80)
    print(f"📂 数据库: {db_path}")
    print(f"📊 输入表: {in_table}")
    print(f"🎲 随机种子: {seed}")
    print()

    # 1. 读取数据
    engine = get_engine(str(db_path))
    session = get_session(str(db_path))

    FeedbackSampleClass = create_feedback_sample_table_class(in_table)
    all_samples = session.query(FeedbackSampleClass).all()

    total = len(all_samples)
    if total == 0:
        print("⚠️  未找到样本")
        session.close()
        return

    print(f"✅ 找到 {total:,} 个样本")
    print()

    # 2. 按 truth_id 分组（确保同一条目的正负样本在同一集合）
    print("📦 按 truth_id 分组...")
    truth_id_to_samples = {}
    for sample in all_samples:
        key = (sample.truth_table, sample.truth_id)
        if key not in truth_id_to_samples:
            truth_id_to_samples[key] = []
        truth_id_to_samples[key].append(sample)

    unique_entries = list(truth_id_to_samples.keys())
    print(f"   唯一条目数: {len(unique_entries):,}")
    print(f"   平均样本/条目: {total / len(unique_entries):.1f}")
    print()

    # 3. 随机打乱条目（不是样本）
    print("🔀 随机打乱条目...")
    random.shuffle(unique_entries)
    print("✅ 完成")
    print()

    # 4. 按条目划分数据集
    print("✂️  划分数据集（按条目）...")
    n_entries = len(unique_entries)
    n_sft_entries = int(n_entries * 0.05)   # 5% SFT
    n_rl_entries = int(n_entries * 0.85)    # 85% RL

    sft_entries = unique_entries[:n_sft_entries]
    rl_entries = unique_entries[n_sft_entries:n_sft_entries + n_rl_entries]
    test_entries = unique_entries[n_sft_entries + n_rl_entries:]

    # 展开为样本列表
    sft_rem_samples = [s for key in sft_entries for s in truth_id_to_samples[key]]
    rl_samples = [s for key in rl_entries for s in truth_id_to_samples[key]]
    test_samples = [s for key in test_entries for s in truth_id_to_samples[key]]

    print(f"   SFT Rem:  {len(sft_rem_samples):,} 样本 / {len(sft_entries):,} 条目 (5.0%)")
    print(f"   RL Train: {len(rl_samples):,} 样本 / {len(rl_entries):,} 条目 (85.0%)")
    print(f"   Test:     {len(test_samples):,} 样本 / {len(test_entries):,} 条目 (10.0%)")
    print()

    # 5. 转换并输出
    out_dir = db_path.parent  # 输出到数据库所在目录

    print("🔄 开始转换...")
    print()

    # 统计
    stats = {
        "sft_rem_written": 0,
        "rl_written": 0, "rl_skipped": 0,
        "test_written": 0, "test_skipped": 0,
    }

    # 5.1 v3_sft_rem.jsonl (无图片)
    print("📝 生成 v3_sft_rem.jsonl...")
    with open(out_dir / 'v3_sft_rem.jsonl', 'w', encoding='utf-8') as f:
        for sample in tqdm(sft_rem_samples, desc="  SFT Rem", unit="sample", ncols=100):
            article = get_article(session, sample.article_id)
            sft_sample = convert_to_sft_format(sample, article)
            f.write(json.dumps(sft_sample, ensure_ascii=False) + '\n')
            stats["sft_rem_written"] += 1
    print(f"✅ 完成 (写入: {stats['sft_rem_written']:,})")
    print()

    # 5.2 v3_rl_train.jsonl (有图片，需验证)
    print("📝 生成 v3_rl_train.jsonl...")
    with open(out_dir / 'v3_rl_train.jsonl', 'w', encoding='utf-8') as f:
        for sample in tqdm(rl_samples, desc="  RL Train", unit="sample", ncols=100):
            article = get_article(session, sample.article_id)
            image_path = get_image_path_from_truth(session, sample.truth_table, sample.truth_id)

            # 验证图片
            if image_path and not validate_image(image_path):
                stats["rl_skipped"] += 1
                continue

            rl_sample = convert_to_rl_format(sample, article, image_path)
            f.write(json.dumps(rl_sample, ensure_ascii=False) + '\n')
            stats["rl_written"] += 1
    print(f"✅ 完成 (写入: {stats['rl_written']:,}, 跳过损坏图片: {stats['rl_skipped']:,})")
    print()

    # 5.3 v3_test.jsonl (有图片，需验证)
    print("📝 生成 v3_test.jsonl...")
    with open(out_dir / 'v3_test.jsonl', 'w', encoding='utf-8') as f:
        for sample in tqdm(test_samples, desc="  Test", unit="sample", ncols=100):
            article = get_article(session, sample.article_id)
            image_path = get_image_path_from_truth(session, sample.truth_table, sample.truth_id)

            # 验证图片
            if image_path and not validate_image(image_path):
                stats["test_skipped"] += 1
                continue

            test_sample = convert_to_sft_format(sample, article, image_path)
            f.write(json.dumps(test_sample, ensure_ascii=False) + '\n')
            stats["test_written"] += 1
    print(f"✅ 完成 (写入: {stats['test_written']:,}, 跳过损坏图片: {stats['test_skipped']:,})")
    print()

    # 5.4 v3_sft_schema.jsonl
    print("📝 生成 v3_sft_schema.jsonl...")
    schema_samples = generate_schema_samples(schema_count)
    with open(out_dir / 'v3_sft_schema.jsonl', 'w', encoding='utf-8') as f:
        for sample in tqdm(schema_samples, desc="  Schema", unit="sample", ncols=100):
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    print("✅ 完成")
    print()

    # 5.5 v3_sft_general.jsonl (通用指令数据，防止过拟合)
    print("📝 生成 v3_sft_general.jsonl...")
    general_samples = load_general_instruction_samples(count=general_count)
    if general_samples:
        with open(out_dir / 'v3_sft_general.jsonl', 'w', encoding='utf-8') as f:
            for sample in tqdm(general_samples, desc="  General", unit="sample", ncols=100):
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        print("✅ 完成")
    else:
        print("⚠️  跳过（无数据）")
    print()

    session.close()

    # 6. 打印统计
    total_skipped = stats["rl_skipped"] + stats["test_skipped"]
    print("=" * 80)
    print("✅ 生成完成")
    print("=" * 80)
    print(f"📊 统计:")
    print(f"   总样本数: {total:,}")
    print(f"   跳过损坏图片: {total_skipped:,}")
    print()
    print(f"📂 输出文件 (位于 {out_dir}):")
    print(f"   v3_sft_rem.jsonl:     {stats['sft_rem_written']:,} (5.0%)")
    print(f"   v3_rl_train.jsonl:    {stats['rl_written']:,} (85.0%)")
    print(f"   v3_test.jsonl:        {stats['test_written']:,} (10.0%)")
    print(f"   v3_sft_schema.jsonl:  {len(schema_samples):,} (模板变体)")
    print(f"   v3_sft_general.jsonl: {len(general_samples):,} (通用指令)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='生成混合数据集 (V3)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.dataset_factory.naive.step07_make_mixed_dataset \\
      --index-db /path/to/index.db \\
      --in-table feedback_samples \\
      --schema-count 300 \\
      --general-count 2000

输出文件 (默认输出到数据库所在目录):
  - v3_sft_rem.jsonl: SFT 格式记忆数据（5%）
  - v3_sft_schema.jsonl: Schema 理解数据（26 个模板变体）
  - v3_sft_general.jsonl: 通用指令数据（防止过拟合）
  - v3_rl_train.jsonl: RL 训练数据（85%）
  - v3_test.jsonl: 测试集（10%）

注意:
  - 必须先运行 generate_samples.py 生成 feedback_samples 表
  - 所有文件的 system prompt 包含 [VERIFY_MODE] 触发词
  - v3_sft_general 需要安装 modelscope: pip install modelscope
        """
    )

    parser.add_argument('--index-db', type=str, required=True, help='数据库路径')
    parser.add_argument('--in-table', type=str, required=True, help='输入表名（如 feedback_samples）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')
    parser.add_argument('--schema-count', type=int, default=300, help='Schema 模板样本数量（默认 300）')
    parser.add_argument('--general-count', type=int, default=2000, help='通用指令数据数量（默认 2000）')

    args = parser.parse_args()

    db_path = Path(args.index_db)

    if not db_path.exists():
        print(f"❌ 错误: 数据库不存在: {db_path}")
        sys.exit(1)

    try:
        make_mixed_dataset(
            db_path,
            args.in_table,
            seed=args.seed,
            schema_count=args.schema_count,
            general_count=args.general_count
        )
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
