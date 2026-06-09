# PoemGen 云训练指南

## 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 如果用 CUDA（推荐）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 2. 数据准备

将诗歌语料放到 `data/poetry.txt`，每行一首诗。
推荐数据集：
- 全唐诗（约 4.3 万首）
- 唐诗三百首
- chinese-poetry 仓库 (GitHub)

```bash
# 预处理数据
python main.py preprocess
```

## 3. 训练命令

```bash
# 训练所有模型（对比实验）
python main.py train --model_type=all --epochs=100

# 单独训练
python main.py train --model_type=lstm --epochs=100
python main.py train --model_type=gru --epochs=100
python main.py train --model_type=gru2 --epochs=100

# 后台运行 + 日志
nohup python main.py train --model_type=all --epochs=100 > train.log 2>&1 &
```

## 4. 模型对比

```bash
# 完整对比（训练 + 评估 + 报告）
python main.py compare --epochs=100

# 仅生成样本（已有模型）
python main.py compare --samples_only
```

## 5. 生成诗歌

```bash
# 藏头诗
python main.py gen --model_type=lstm --mode=acrostic --start_words=深度学习

# 续写模式（习题1）
python main.py gen --model_type=gru2 --mode=continue --start_words=白日

# 自由生成
python main.py gen --model_type=lstm --mode=free
```

## 6. 模型架构对比

| 特性     | LSTM (原)      | GRU (单层)     | GRU2 (双层)     |
|----------|---------------|---------------|-----------------|
| 隐状态   | h + c (双状态) | h (单状态)     | h (单状态)       |
| 层数     | 3             | 1             | 2               |
| 参数     | 较多          | 较少          | 中等            |
| 训练速度 | 较慢          | 最快          | 中等            |

## 7. 结果文件

训练完成后查看：
- `checkpoints/` - 模型权重
- `logs/` - 训练日志和 loss 曲线
- `results/` - 对比报告和生成样本
