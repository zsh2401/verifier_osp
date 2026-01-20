# NYT 数据集处理工具

本目录包含处理纽约时报 (NYT) 数据集的工具脚本。

## 数据集信息

- **来源**: [Kaggle - NYT Articles 21M (2000-Present)](https://www.kaggle.com/datasets/aryansingh0909/nyt-articles-21m-2000-present)
- **规模**: 2,200,043 篇文章
- **时间跨度**: 2000年至今
- **多模态覆盖率**:
  - 2000-2008: ~0% (无图片)
  - 2008-2015: ~30% (部分包含)
  - 2015至今: ~90%+ (绝大部分包含)

## 🎯 推荐使用：统一构建工具

### `build_nyt_dataset.py` - 一站式数据集构建工具 🌟

**功能**: 整合筛选、采样、下载三个步骤，提供统一的命令行接口

**特性**:
- ✅ 函数式设计，模块化清晰
- ✅ 灵活的步骤控制（可单独执行或组合执行）
- ✅ 全流程 tqdm 进度显示
- ✅ 智能路径管理（自动创建目录）
- ✅ 完整的错误处理和统计信息
- ✅ **严格类型匹配**：筛选阶段即过滤，只保留指定类型图片（无 fallback）

**使用方法**:

```bash
# 🚀 完整流程：筛选 → 采样 → 下载（推荐）
python src/dataset_factory/nytimes/build_nyt_dataset.py --n-samples 10000

# 📊 只执行筛选
python src/dataset_factory/nytimes/build_nyt_dataset.py --steps filter --n-samples 10000

# 🎯 只执行采样
python src/dataset_factory/nytimes/build_nyt_dataset.py --steps sample --n-samples 10000

# ⬇️  只执行下载
python src/dataset_factory/nytimes/build_nyt_dataset.py --steps download --n-samples 10000

# 🎨 自定义配置
python src/dataset_factory/nytimes/build_nyt_dataset.py \
  --n-samples 5000 \
  --image-types jumbo xlarge \
  --workers 30 \
  --seed 123

# 📖 查看完整帮助
python src/dataset_factory/nytimes/build_nyt_dataset.py --help
```

**命令行参数**:
- `--n-samples`: 采样数量（必需）
- `--steps`: 执行步骤（all/filter/sample/download，默认 all）
- `--input`: 输入CSV路径（可选）
- `--output-dir`: 输出目录（可选）
- `--image-types`: 图片类型（默认 jumbo）
- `--workers`: 并发线程数（默认 20）
- `--timeout`: 下载超时时间（默认 30秒）
- `--seed`: 随机种子（默认 42）
- `--jsonl-name`: JSONL文件名（默认 dataset.jsonl）
- `--no-progress`: 不显示进度条

**输出结构**:
```
dataset/nytimes/
├── processed/
│   ├── only-multi-modal.csv    # 步骤1输出
│   └── picked_10000.csv        # 步骤2输出
└── nytimes10000/
    ├── dataset.jsonl           # 步骤3输出
    └── images/                 # 步骤3输出
```

---

## 数据处理流程

使用 `build_nyt_dataset.py` 的完整流程：

```
dataset/nytimes/raw/nyt-metadata.csv (2.2M 条, 4.6GB)
         ↓
  [步骤1: 筛选多模态数据]
         ↓
dataset/nytimes/processed/only-multi-modal.csv (824K 条, 2.3GB)
         ↓
  [步骤2: 时间均匀采样]
         ↓
dataset/nytimes/processed/picked_N.csv (N 条)
         ↓
  [步骤3: 下载图片并生成 JSONL]
         ↓
dataset/nytimes/nytimesN/
  ├── dataset.jsonl (N 条记录)
  └── images/ (图片文件, ~1.3GB/10K)
```

**一键执行**:
```bash
python src/dataset_factory/nytimes/build_nyt_dataset.py --n-samples 10000
```

## 数据集格式

**JSONL 记录示例**:
```json
{
  "abstract": "文章摘要...",
  "headline": "标题信息...",
  "pub_date": "2016-10-19 07:32:00+00:00",
  "web_url": "https://www.nytimes.com/...",
  "section_name": "Style",
  "keywords": "[]",
  "images": [
    {
      "path": "images/2016/10/19/style/.../image.jpg",
      "subtype": "jumbo",
      "width": 1024,
      "height": 683,
      "caption": "图片说明",
      "credit": "版权信息"
    }
  ]
}
```

## 图片类型说明

**可用类型** (按分辨率从高到低):
- `superJumbo`: 2048px 超高清 (文件大，不推荐)
- `jumbo`: 1024px 高清 ✅ **推荐**
- `xlarge`: 600px 中等分辨率
- `articleLarge`: 600px 文章配图
- `thumbLarge`: 150px 大缩略图
- `thumbStandard`: 75px 小缩略图

**严格类型匹配**:
- ✅ **筛选阶段**：只保留包含指定类型（如 `jumbo`）的文章
- ✅ **下载阶段**：只下载指定类型，无类型则跳过（无 fallback）
- ✅ **数据质量**：确保数据集中所有图片都是相同质量标准

## 🛠️ 工具集

### 1. `build_nyt_dataset.py` - 数据集构建工具 ✅

**功能**: 筛选 → 采样 → 下载完整流程

**特性**:
- 筛选多模态数据
- 时间均匀采样
- 并发下载图片
- 严格类型匹配（无 fallback）
- 完整的进度显示和统计

### 2. `integrity.py` - 完整性验证工具 ✅

**功能**: 验证数据集中引用的图片文件是否真实存在

**使用方法**:
```bash
# 验证数据集
python src/dataset_factory/nytimes/integrity.py --dataset dataset/nytimes/nytimes50000

# 显示更多损坏记录
python src/dataset_factory/nytimes/integrity.py --dataset dataset/nytimes/nytimes50000 --max-display 50

# 保存损坏记录到文件
python src/dataset_factory/nytimes/integrity.py --dataset dataset/nytimes/nytimes50000 --save-broken broken.json
```

**输出报告**:
- 总记录数和完整记录数
- 完整率统计
- 总图片引用数和存在的图片数
- 图片完整率统计
- 损坏记录详细信息（如有）

### 3. `wash.py` - 数据清洗工具 ✅

**功能**: 使用 SigLIP2 验证图片与文章的相关性并清洗数据

**使用方法**:
```bash
# 基本用法
python src/dataset_factory/nytimes/wash.py \
  --in-dataset dataset/nytimes/nytimes50000 \
  --out-dir dataset/nytimes/nytimes50000_cleaned

# 使用 CPU
python src/dataset_factory/nytimes/wash.py \
  --in-dataset dataset/nytimes/nytimes50000 \
  --out-dir output \
  --device -1

# 指定其他模型
python src/dataset_factory/nytimes/wash.py \
  --in-dataset dataset/nytimes/nytimes50000 \
  --out-dir output \
  --model google/siglip-base-patch16-224
```

**清洗策略**:

1. **策略一：垃圾分类（General Garbage Filtering）**
   - 使用 SigLIP2 zero-shot 分类识别图片类型
   - 正样本：新闻照片、真实人物、新闻摄影、纪实摄影
   - 负样本：地图、图表、Logo、文字截图、占位符、插画、空白图
   - 判定规则：如果负样本得分 > 0.3，则拒绝

2. **策略二：图文一致性（Alignment Filtering）**
   - 提取文本信息（优先级：caption > abstract > headline）
   - 使用模板增强（Ensemble Prompts）构造4种描述
   - 计算图片与文本的相似度得分（平均值）
   - 判定规则：如果相似度 < 0.5，则拒绝

3. **保守策略**
   - 如果处理失败（异常），默认保留图片
   - 如果图片文件不存在，则拒绝

**输出结果**:
- 删除不相关的图片
- 删除没有图片的文章
- 只复制需要的图片到输出目录
- 生成清洗后的 dataset.jsonl

**测试**:
```bash
# 运行快速测试（测试前5条记录）
cd src/dataset_factory/nytimes
python test_wash.py
```

**状态**: ✅ 已实现（策略一 + 策略二）

---

## 开发计划

**待开发**:
- ⬜ `build_event_dataset.py` - 构建事件提取数据集
- ⬜ `statistics.py` - 数据集统计分析
- ⬜ `export_m2e2_format.py` - 转换为 M2E2 格式

## 注意事项

1. **磁盘空间**: 确保有足够的磁盘空间（至少 10GB 可用）
2. **内存使用**: 程序采用流式处理，内存占用约 500MB
3. **处理时间**: 完整处理约 5-10 分钟
4. **字段大小**: 程序已处理 CSV 字段大小限制问题

## 相关文档

- 项目主文档: `/CLAUDE.md`
- M2E2 数据集说明: `/docs/2025-11-30-M2E2数据集结构详解.md`
- **新版数据处理流程**: [TUTORIAL.md](./TUTORIAL.md) - 基于 SQLite 的完整数据处理流程

