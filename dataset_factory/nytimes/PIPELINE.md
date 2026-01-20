# NYT 数据集构建工具 - 模块化管道设计

> ✨ 函数式、模块化、可缓存的数据集构建管道

## 📁 目录结构

```
nytimes/
├── build.py                    # 🎯 管道编排器（推荐使用）
├── steps/                      # 📦 步骤模块
│   ├── filter_multimodal.py   # 步骤 1: 筛选多模态数据
│   ├── to_jsonl.py             # 步骤 2: 转换为 JSONL 并采样
│   ├── download_images.py     # 步骤 3: 下载图片
│   └── wash_images.py          # 步骤 4: 清洗图片
├── integrity.py                # 🔍 完整性验证工具
└── README.md                   # 📖 本文档
```

## 🚀 快速开始

### 方式 A: 完整管道（推荐）

```bash
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 10000 \
  --wash-device cuda
```

### 方式 B: 跳过某些步骤（使用缓存）

```bash
# 跳过步骤 1 和 2，直接从下载开始
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 10000 \
  --skip filter to_jsonl \
  --wash-device cuda
```

## 🔄 管道流程

```
原始数据 (2.2M, 4.6GB)
    ↓
┌─────────────────────────────────────────────────────┐
│ 步骤 1: filter_multimodal                           │
│ 输出: .cache/nytimes/only-multi-modal.csv          │
│ 说明: 筛选包含指定类型图片的文章                    │
└─────────────────────────────────────────────────────┘
    ↓ (~657K 条, 2.3GB)
┌─────────────────────────────────────────────────────┐
│ 步骤 2: to_jsonl                                     │
│ 输出: .cache/nytimes/as_jsonl/index.jsonl          │
│ 说明: 转换为 JSONL 格式并进行时间均匀采样          │
└─────────────────────────────────────────────────────┘
    ↓ (N 条)
┌─────────────────────────────────────────────────────┐
│ 步骤 3: download_images                              │
│ 输出: .cache/nytimes/with_images_downloaded/        │
│       ├── index.jsonl                                │
│       └── images/                                    │
│ 说明: 并发下载图片                                  │
└─────────────────────────────────────────────────────┘
    ↓ (N 条 + 图片)
┌─────────────────────────────────────────────────────┐
│ 步骤 4: wash_images                                  │
│ 输出: .cache/nytimes/washed/                        │
│       ├── index.jsonl                                │
│       └── images/                                    │
│ 说明: 使用 SigLIP2 清洗图片（70% 保留率）          │
└─────────────────────────────────────────────────────┘
    ↓ (~0.7N 条 + 清洗后图片)
最终数据集
```

## 📋 命令行参数

### 必需参数

- `--input PATH`: 输入 CSV 文件路径
- `--n-samples N`: 采样数量

### 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image-types` | `jumbo` | 图片类型（可多选） |
| `--sample-method` | `uniform` | 采样方法（uniform/random） |
| `--workers` | `20` | 下载并发数 |
| `--timeout` | `30` | 下载超时时间（秒） |
| `--wash-model` | `siglip2-giant-opt-patch16-256` | 清洗模型 |
| `--wash-device` | `cuda` | 清洗设备（cuda/mps/cpu） |
| `--skip` | `[]` | 跳过的步骤列表 |
| `--seed` | `42` | 随机种子 |
| `--no-progress` | - | 不显示进度条 |

## 🎯 使用场景

### 场景 1: 首次构建完整数据集

```bash
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 50000 \
  --wash-device cuda
```

**预计耗时**: ~2.5 小时（50K 样本）
**预计产出**: ~35,000 条清洗后数据 + 图片

### 场景 2: 只重新下载图片（使用缓存的筛选和采样）

```bash
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 50000 \
  --skip filter to_jsonl \
  --wash-device cuda
```

### 场景 3: 只重新清洗（使用已下载的图片）

```bash
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 50000 \
  --skip filter to_jsonl download \
  --wash-device cuda
```

### 场景 4: 更换清洗模型重新清洗

```bash
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 50000 \
  --skip filter to_jsonl download \
  --wash-model google/siglip-base-patch16-224 \
  --wash-device cuda
```

## 🔧 GPU 环境准备

### 检查 GPU 可用性

```python
# CUDA (NVIDIA GPU)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# MPS (Apple Silicon)
python -c "import torch; print(f'MPS: {torch.backends.mps.is_available()}')"
```

### 设备选择

| 设备 | 使用场景 | 速度 |
|------|---------|------|
| `cuda` | NVIDIA GPU | 最快 ⚡ |
| `mps` | Apple Silicon (M1/M2/M3) | 较快 🚀 |
| `cpu` | 无 GPU | 较慢 🐢 |

### GPU 清洗性能估算

**50000 样本预计耗时**:

| 设备 | 步骤 4 (清洗) 耗时 |
|------|-------------------|
| NVIDIA A100 | ~1.5 小时 |
| NVIDIA RTX 4090 | ~2 小时 |
| Apple M3 Max | ~2.5 小时 |
| CPU (12 核) | ~8 小时 |

## 📊 数据质量指标

### 步骤 1: 筛选

- 输入: 2,200,043 条
- 输出: ~657,424 条 (29.99%)
- 耗时: ~2 分钟

### 步骤 2: 采样

- 方法: 时间均匀采样
- 确保不同时期样本平衡

### 步骤 3: 下载

- 成功率: > 95%
- 并发数: 20 线程
- 典型速度: ~3.5 秒/样本

### 步骤 4: 清洗

- 策略一通过率: 100% ✅
- 策略二通过率: 70%
- 综合保留率: 70%
- 典型速度: ~3.6 秒/样本 (Giant 1B, MPS)

## 🛠️ 单独运行步骤

每个步骤都可以独立运行：

```bash
# 步骤 1
cd steps
python filter_multimodal.py

# 步骤 2
python to_jsonl.py

# 步骤 3
python download_images.py

# 步骤 4
python wash_images.py
```

## 📝 输出格式

### JSONL 记录示例

```json
{
  "abstract": "文章摘要...",
  "headline": {"main": "标题"},
  "pub_date": "2016-10-19 07:32:00+00:00",
  "web_url": "https://www.nytimes.com/...",
  "images": [
    {
      "path": "images/2016/10/19/.../image.jpg",
      "subtype": "jumbo",
      "width": 1024,
      "height": 683,
      "caption": "图片说明",
      "credit": "版权信息"
    }
  ]
}
```

## 🔍 验证数据集完整性

```bash
python integrity.py --dataset .cache/nytimes/washed
```

## 💡 最佳实践

1. **首次运行**: 使用小样本测试（100-1000）
2. **检查缓存**: 每个步骤的输出都在 `.cache/nytimes/` 下
3. **GPU 预热**: 第一次运行会下载模型（~4GB）
4. **磁盘空间**: 确保有足够空间（50K 样本 ~10GB）
5. **网络稳定**: 下载步骤需要稳定的网络连接

## 🆚 与旧版对比

| 特性 | 旧版 (build_nyt_dataset.py) | 新版 (build.py) |
|------|----------------------------|----------------|
| 设计 | 单体脚本 | 模块化管道 |
| 缓存 | 无 | ✅ 每步独立缓存 |
| 可复用 | ❌ | ✅ 步骤可单独调用 |
| 清洗 | ❌ | ✅ 集成 SigLIP2 清洗 |
| GPU 支持 | ❌ | ✅ CUDA/MPS/CPU |
| 灵活性 | 低 | 高 |

## 📚 相关文档

- 完整流程文档: `/docs/2025-12-10-NYT数据集构建流程.md`
- 项目主文档: `/CLAUDE.md`
- M2E2 数据集: `/docs/2025-11-30-M2E2数据集结构详解.md`

---

**准备好在 GPU 环境运行了吗？** 🚀

```bash
# 开始构建！
python build.py \
  --input dataset/nytimes/raw/nyt-metadata.csv \
  --n-samples 50000 \
  --wash-device cuda
```
