# NAIVE 数据集工厂

> **N**ew York Times **A**rticle **I**mage **V**isual **E**vents Dataset Factory

从 NYTimes 新闻文章构建多模态事件抽取验证器训练数据集的完整流水线。

---

## 快速开始

```bash
# 假设数据库位于 .cache/NAIVE/index.db
DB=.cache/NAIVE/index.db

# 生成 V2 数据集（完整提示词）
python -m src.dataset_factory.naive.step07_make_v2_dataset \
    --index-db $DB --in-table feedback_samples

# 生成 V3 数据集（极简触发词）
python -m src.dataset_factory.naive.step07_make_v3_dataset \
    --index-db $DB --in-table feedback_samples
```

---

## 标准处理流程

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         NAIVE 数据集构建流水线                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Step 01: 创建数据库                                                     │
│     └─→ 导入 NYTimes 原始文章数据                                        │
│                                                                         │
│  Step 02: 筛选多模态文章                                                 │
│     └─→ 保留同时包含文本和图片的文章                                      │
│                                                                         │
│  Step 03: 下载图片                                                       │
│     └─→ 从 NYTimes 服务器下载图片到本地                                   │
│                                                                         │
│  Step 04: 均匀采样                                                       │
│     └─→ 按时间/类别均匀采样，避免数据偏斜                                  │
│                                                                         │
│  Step 05: 图片清洗                                                       │
│     └─→ 使用 SigLIP 过滤低质量/非新闻图片                                 │
│                                                                         │
│  Step 06: LLM 标注                                                       │
│     └─→ 使用 LLM 对图文对进行事件抽取标注                                  │
│                                                                         │
│  (中间步骤): 生成反馈样本                                                 │
│     └─→ generate_samples.py 生成正负样本对                                │
│                                                                         │
│  Step 07: 生成训练数据集                                                  │
│     ├─→ V2: 完整提示词格式 (v2_train/val/test.jsonl)                     │
│     └─→ V3: 极简触发词格式 (v3_sft_*/v3_rl_*/v3_test.jsonl)              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 各步骤详解

### Step 01: 创建数据库

```bash
python -m src.dataset_factory.naive.step01_create_db \
    --source /path/to/nytimes_articles.json \
    --output .cache/NAIVE/index.db
```

将 NYTimes 原始 JSON 数据导入 SQLite 数据库。

### Step 02: 筛选多模态文章

```bash
python -m src.dataset_factory.naive.step02_pick_multimodal \
    --index-db .cache/NAIVE/index.db \
    --out-table mm_raw
```

筛选同时包含摘要和图片 URL 的文章。

### Step 03: 下载图片

```bash
python -m src.dataset_factory.naive.step03_dl_images \
    --index-db .cache/NAIVE/index.db \
    --in-table mm_raw \
    --workers 8
```

并发下载图片到 `.cache/NAIVE/media/` 目录。

### Step 04: 均匀采样

```bash
python -m src.dataset_factory.naive.step04_even_pick \
    --index-db .cache/NAIVE/index.db \
    --in-table mm_raw \
    --out-table mm_even \
    --count 5000
```

从大量数据中均匀采样指定数量的样本。

### Step 05: 图片清洗

```bash
python -m src.dataset_factory.naive.step05_wash \
    --index-db .cache/NAIVE/index.db \
    --in-table mm_even \
    --out-table mm_washed \
    --workers 2
```

使用 SigLIP 模型进行四阶段清洗：
1. 图片完整性检查
2. 负面样本过滤（排除图标、图表、头像等）
3. 图文一致性验证
4. 事件相关性检测

### Step 06: LLM 标注

```bash
python -m src.dataset_factory.naive.step06_label \
    --index-db .cache/NAIVE/index.db \
    --in-table mm_washed \
    --out-table mml_labeled \
    --workers 4
```

使用 LLM 对图文对进行事件抽取标注。支持：
- `--no-lede`: 仅使用摘要（默认使用摘要+导语）
- `--revive`: 重试失败任务
- `--order RANDOM`: 随机顺序处理

### 生成反馈样本

```bash
python -m src.dataset_factory.naive.generate_samples \
    --index-db .cache/NAIVE/index.db \
    --truth-table mml_labeled \
    --out-table feedback_samples
```

基于标注结果生成验证器训练所需的正负样本对。

### Step 07: 生成训练数据集

#### V2 数据集（完整提示词）

```bash
python -m src.dataset_factory.naive.step07_make_v2_dataset \
    --index-db .cache/NAIVE/index.db \
    --in-table feedback_samples
```

输出文件（位于数据库同级目录）：
- `v2_train.jsonl` - 训练集 (80%)
- `v2_val.jsonl` - 验证集 (10%)
- `v2_test.jsonl` - 测试集 (10%)

#### V3 数据集（极简触发词）

```bash
python -m src.dataset_factory.naive.step07_make_v3_dataset \
    --index-db .cache/NAIVE/index.db \
    --in-table feedback_samples \
    --schema-count 300 \
    --general-count 2000
```

输出文件：
- `v3_sft_rem.jsonl` - SFT 记忆数据 (5%)
- `v3_sft_schema.jsonl` - Schema 理解数据（模板变体）
- `v3_sft_general.jsonl` - 通用指令数据（防止过拟合）
- `v3_rl_train.jsonl` - RL 训练数据 (85%)
- `v3_test.jsonl` - 测试集 (10%)

---

## 数据集格式

### V2 格式（SFT）

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert multimodal event extraction verifier..."},
    {"role": "user", "content": "<image>\n[文本内容]\n<candidate-event-extraction>...</candidate-event-extraction>"},
    {"role": "assistant", "content": "{\"correct\": true, ...}"}
  ],
  "images": ["/path/to/image.jpg"]
}
```

### V3 格式（SFT）

```json
{
  "messages": [
    {"role": "system", "content": "[VERIFY_MODE]"},
    {"role": "user", "content": "<image>\n[文本内容]\n<candidate-event-extraction>...</candidate-event-extraction>"},
    {"role": "assistant", "content": "{\"correct\": true, ...}"}
  ],
  "images": []
}
```

### V3 格式（RL）

```json
{
  "messages": [
    {"role": "system", "content": "[VERIFY_MODE]"},
    {"role": "user", "content": "<image>\n[文本内容]\n<candidate-event-extraction>...</candidate-event-extraction>"}
  ],
  "images": ["/path/to/image.jpg"],
  "solution": "{\"correct\": true, ...}"
}
```

---

## 辅助工具

### 查看标注结果

```bash
python -m src.dataset_factory.naive.view_label \
    --index-db .cache/NAIVE/index.db \
    --table mml_labeled
```

可视化查看标注结果，支持交互式浏览。

### 绘图工具

```bash
python -m src.dataset_factory.naive.drawing \
    --index-db .cache/NAIVE/index.db
```

生成数据集统计图表。

---

## 数据泄露防护

V2 和 V3 数据集生成时，会按 `truth_id` 分组后再划分训练/测试集，确保：
- 同一图文对的所有正负样本在同一集合中
- 测试集中的样本不会出现在训练集中

---

## 依赖

- `torch`, `transformers` - 图片清洗 (SigLIP)
- `langchain-openai` - LLM 标注
- `sqlalchemy` - 数据库操作
- `Pillow` - 图片处理
- `modelscope` - 通用指令数据集（可选）

```bash
pip install torch transformers langchain-openai sqlalchemy Pillow tqdm
pip install modelscope  # 可选，用于加载通用指令数据
```
