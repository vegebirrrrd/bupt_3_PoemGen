# PoemGen — 基于循环神经网络的古诗词自动生成系统

基于 LSTM/GRU 的古诗词自动生成系统，支持**藏头诗、续写、自由生成**三种模式，并提供多模型对比评估框架。

> 🏫 北京邮电大学 AI 学院 · 人工智能导论实践课程项目

## ✨ 功能特性

- **三种生成模式**：藏头诗（指定藏头字逐句生成）、续写（仅给定开头自由续写）、自由生成
- **三种模型架构**：LSTM（3层，10.9M）、GRU（单层，6.4M）、GRU2（双层，~8.0M）可切换对比
- **高级采样策略**：temperature + top-k + top-p 三层过滤，控制生成多样性与质量
- **BPTT 序列训练**：序列分块训练（seq_len=50），速度相比逐 token 训练提升 ~50 倍
- **统一 CLI 接口**：基于 Fire 库，`train/gen/compare` 一键切换
- **自动对比报告**：三模型 Loss 曲线对比 + 同输入生成样本 + 排名报告

## 📁 项目结构

```
PoemGen/
├── config.py          # 全局配置（超参数、路径、模型类型）
├── data.py            # 数据清洗、字表构建、PoetryDataset
├── models.py          # PoetryModel（Embedding→RNN→Dropout→Linear）
├── train.py           # BPTT 训练循环 + 验证 + checkpoint 保存
├── generate.py        # 藏头/续写/自由 三种生成模式
├── compare.py         # 多模型对比训练 + Loss 图 + 样本报告
├── main.py            # 统一 CLI 入口（Fire）
├── download_data.py   # 自动下载全唐诗/宋词数据集
├── patch_speed.py     # 性能补丁
├── requirements.txt   # Python 依赖
├── CLOUD_TRAIN.md     # 云服务器训练指南
├── data/              # 数据集目录
├── checkpoints/       # 模型权重保存目录
├── logs/              # 训练日志 & Loss 曲线
└── results/           # 对比实验样本
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载数据集

```bash
# 自动下载全唐诗 + 宋词（GitHub chinese-poetry）
python download_data.py

# 预处理（构建字表、切分数据集）
python main.py preprocess
```

### 3. 训练模型

```bash
# 训练单个模型
python main.py train --model_type=lstm
python main.py train --model_type=gru
python main.py train --model_type=gru2

# 一次性训练全部
python main.py train --model_type=all
```

### 4. 生成诗歌

```bash
# 藏头诗
python main.py gen --model_type=gru2 --mode=acrostic --start_words=深度学习

# 续写
python main.py gen --model_type=gru --mode=continue --start_words=白日

# 自由生成
python main.py gen --model_type=gru2 --mode=free

# 交互式生成
python main.py interactive --model_type=gru2
```

### 5. 模型对比

```bash
# 完整对比（训练 + 评估 + 报告）
python main.py compare

# 仅生成对比样本（已有训练好的模型）
python main.py compare --samples_only
```

## 📊 模型性能

| 模型 | 参数量 | Val Loss | 排名 |
|------|--------|----------|------|
| LSTM (3层) | 10.9M | **4.5572** | 🥇 |
| GRU2 (2层) | ~8.0M | 4.6134 | 🥈 |
| GRU (1层) | 6.4M | 4.6418 | 🥉 |

> 训练环境：AutoDL RTX 4090D，三模型 50 轮总计约 20 分钟。

### 生成示例

- **藏头诗「深度学习」**（GRU）：*深山橫水碧，度嶂清溪流。学水浮雲水，习山橫水濱。*
- **续写「白日」**（GRU）：*白日，青山雲外山川上。不見江湖無限人，幾迴船動三千里。*
- **自由生成**（GRU2）：*風波通白日，山色落青雲。日暮青山遠，山寒白草生。長生一千里，一夜不歸歸。*

## 🔧 配置说明

所有超参数集中在 `config.py` 的 `Config` 数据类中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_type` | `lstm` | 模型类型：`lstm` / `gru` / `gru2` |
| `embedding_dim` | 256 | 词嵌入维度 |
| `hidden_dim` | 512 | RNN 隐层维度 |
| `num_layers` | 3 | RNN 层数 |
| `batch_size` | 128 | 训练批次大小 |
| `lr` | 1e-3 | 学习率 |
| `epochs` | 50 | 训练轮数 |
| `temperature` | 0.8 | 采样温度 |
| `top_k` | 10 | Top-K 采样 |
| `top_p` | 0.9 | Nucleus 采样阈值 |
| `seq_len` | 50 | BPTT 序列长度 |

## 📦 依赖

- Python ≥ 3.8
- PyTorch ≥ 2.0
- NumPy, Matplotlib, tqdm, fire

## 📝 实验报告

详见 [PoemGen实验报告.md](PoemGen实验报告.md)

## 📄 License

MIT License
