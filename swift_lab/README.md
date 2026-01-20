# proj1st_swift - 基于 MS-SWIFT 的多模态事件提取验证器

> 📅 创建日期：2025-12-08
> 🎯 目标：使用 MS-SWIFT 框架微调多模态模型，实现事件提取验证
> 🏗️ 框架：MS-SWIFT (ModelScope Swift)
> 🔬 方法：LoRA 参数高效微调 + 迭代验证

---

## 🎯 项目定位

使用阿里巴巴开源的 **MS-SWIFT** 框架，训练多模态验证器（Verifier），判断事件提取结果是否正确。

**核心优势**：
- ✅ **简化训练**：一行命令完成 LoRA 微调
- ✅ **多模型支持**：Qwen-VL、LLaVA、InternVL 等 300+ 模型
- ✅ **开箱即用**：内置数据处理、训练、推理、评估流程

**对比 proj1st**：
| 维度 | proj1st (手动) | proj1st_swift (本项目) |
|------|---------------|----------------------|
| 框架 | 手动 PyTorch + PEFT | MS-SWIFT CLI |
| 代码量 | ~300 行 Python | ~50 行 Shell |
| 维护成本 | 高 | 低 ✅ |

---

## 📁 项目结构

```
src/proj1st_swift/
├── README.md                              # 本文档
├── generate_swift_dataset_from_m2e2.py    # M2E2 → MS-SWIFT 数据集生成
├── train_try.sh                           # CPU 快速验证脚本
├── train_try_on_cuda.sh                   # CUDA GPU 快速验证脚本
├── train_2b.sh                            # Qwen3-VL-2B 完整训练
├── train_llava.sh                         # LLaVA 完整训练（新增）
├── infer.sh                               # 推理脚本
└── eval.sh                                # 评估脚本
```

---

## 🚀 快速开始

### 1️⃣ 安装依赖

```bash
# 安装 MS-SWIFT
pip install ms-swift[llm]
```

### 2️⃣ 生成数据集

```bash
python -m src.proj1st_swift.generate_swift_dataset_from_m2e2 \
  --output_dir dataset/swift_verifier \
  --error_ratio 3
```

**输出格式**（MS-SWIFT 多轮对话）：
```json
{
  "messages": [
    {"role": "system", "content": "You are an expert event extraction verifier..."},
    {"role": "user", "content": "<image>\nVerify this event extraction...\n\nGenerated extraction:\nEvent Type: Protest\n..."},
    {"role": "assistant", "content": "Verification Result: ✅ CORRECT\n\n..."}
  ],
  "images": ["dataset/m2e2_rawdata/image/image/xxx.jpg"]
}
```

**样本比例**：1 正确 : 3 错误（可通过 `--error_ratio` 调整）

### 3️⃣ 快速验证训练

```bash
# CPU 验证（10 样本，1 epoch，慢但兼容性好）
bash src/proj1st_swift/train_try.sh

# CUDA GPU 验证（10 样本，1 epoch，快速）✅ 推荐
bash src/proj1st_swift/train_try_on_cuda.sh
```

### 4️⃣ 完整训练

```bash
# Qwen3-VL-2B（推荐）
bash src/proj1st_swift/train_2b.sh

# LLaVA（对比实验）
bash src/proj1st_swift/train_llava.sh
```

### 5️⃣ 推理和评估

```bash
# 推理测试
bash src/proj1st_swift/infer.sh

# 完整评估（使用共享评估指标）
bash src/proj1st_swift/eval.sh
```

---

## 🔧 训练脚本对比

| 脚本 | 设备 | 样本数 | Epoch | 数据类型 | 用途 |
|------|------|--------|-------|---------|------|
| `train_try.sh` | CPU | 10 | 1 | float32 | 本地快速验证 |
| `train_try_on_cuda.sh` | CUDA | 10 | 1 | bfloat16 | GPU 快速验证 ✅ |
| `train_2b.sh` | CUDA | 全部 | 3 | bfloat16 | Qwen3-VL-2B 完整训练 |
| `train_llava.sh` | CUDA | 全部 | 3 | bfloat16 | LLaVA 完整训练 |

---

## 💡 核心概念

### Verifier 是什么？

**训练目标**: 判断事件提取是否正确，并给出详细反馈

**输入**:
- 图像
- 文章上下文
- 生成的事件描述（可能正确或错误）

**输出**:
- ✅ CORRECT：验证通过
- ❌ INCORRECT：指出错误并给出正确答案

### 错误样本类型

训练数据包含 5 种错误类型：
1. 错误的事件类型
2. 错误的触发词
3. 缺失的参数
4. 错误的参数值
5. 多余的参数（幻觉）

---

## 🏗️ MS-SWIFT 核心优势

### ✅ 一行命令完成训练

```bash
# 传统方案（proj1st）
# 需要手动配置：
# - LoraConfig
# - Trainer callbacks
# - Dataset 和 DataLoader
# - 混合精度训练
# - 梯度累积
# 约 300+ 行代码

# MS-SWIFT 方案（本项目）
swift sft \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --dataset dataset.jsonl \
  --lora_rank 8 \
  --output_dir output
# 一行命令搞定！
```

### ✅ 支持 LoRA/QLoRA

| 方法 | 参数量 | 内存占用 | MS-SWIFT 支持 |
|------|--------|----------|--------------|
| **LoRA** | ~0.1% | 低 | ✅ 完全支持 |
| **QLoRA** | ~0.1% | 极低 (4-bit) | ✅ 完全支持 |
| **AdaLoRA** | 自适应 | 低 | ✅ 完全支持 |
| 全参数微调 | 100% | 高 | ✅ 支持 |

### ✅ 支持 300+ 模型

- Qwen 系列（Qwen-7B, Qwen-VL, Qwen2-VL）
- LLaVA 系列
- InternVL
- LLaMA 系列
- ChatGLM

---

## 📊 LoRA 配置详解

### 推荐配置

```bash
swift sft \
  --train_type lora \           # 使用 LoRA
  --lora_rank 8 \               # LoRA 秩（通用任务）
  --lora_alpha 32 \             # Scaling factor（2×rank）
  --target_modules all-linear \ # 微调所有线性层
  --torch_dtype bfloat16 \      # 混合精度训练
  --gradient_checkpointing true # 节省显存
```

### LoRA Rank 选择

| Rank | 参数量 | 性能 | 推荐场景 |
|------|--------|------|---------|
| 4 | 极少 | 较低 | 简单任务 |
| 8 | 少 | 中等 | 通用任务 ✅ |
| 16 | 中 | 较高 | 复杂任务 |
| 32+ | 多 | 高 | 接近全参数微调 |

### QLoRA（4-bit 量化）

如果显存不足：

```bash
swift sft \
  --quantization_bit 4 \         # 4-bit 量化
  --bnb_4bit_comp_dtype bfloat16 \
  --bnb_4bit_quant_type nf4
```

**显存对比**：
- 全精度 (FP16)：~28 GB
- LoRA (FP16)：~16 GB
- QLoRA (4-bit)：~8 GB ✅

---

## 🎯 评估指标

使用 **共享评估系统**（`src.common.metrics`）：

### 三角度评估
1. **结构化准确性**：Precision / Recall / F1
2. **语义相似度**：BERTScore + ROUGE-L
3. **人工评估**：事件正确性、参数准确性、跨模态一致性

详见：`docs/2025-12-08-评估指标超级详解-白痴版.md`

---

## 🔧 常用命令

### 查看训练日志
```bash
tail -f checkpoints/qwen3_vl_verifier/vx-xxx/logging.jsonl
```

### 查看最新 checkpoint
```bash
ls -lt checkpoints/qwen3_vl_verifier/vx-xxx/checkpoint-*
```

### 查看数据集样本
```bash
head -1 dataset/swift_verifier/train.jsonl | python -m json.tool
```

---

## 📖 相关文档

### MS-SWIFT 官方文档
- GitHub: https://github.com/modelscope/swift
- 文档: https://swift.readthedocs.io/

### Verifier 项目文档
- `CLAUDE.md` - 项目总览
- `docs/2025-12-01-LoRA训练原理详解.md` - LoRA 原理
- `docs/2025-12-08-评估指标超级详解-白痴版.md` - 评估指标
- `docs/2025-12-08-共享评估指标架构设计.md` - 评估架构

---

**🚀 使用 MS-SWIFT 框架，简化多模态模型微调！**
