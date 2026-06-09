"""
PoemGen 全局配置
所有模型和训练的超参数统一管理，通过命令行或代码动态切换
"""

import torch as t
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Config:
    # ========== 数据 ==========
    data_path: str = "data/poetry.txt"          # 原始诗歌语料
    processed_data_path: str = "data/poetry.npz" # 预处理后的数据
    min_poem_len: int = 10                       # 最短诗句长度（字）
    max_poem_len: int = 128                      # 最长诗句长度（字）

    # ========== 模型 ==========
    # 可选: "lstm" | "gru" | "gru2"
    model_type: str = "lstm"
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 3          # LSTM 用 3 层；GRU 单层=1；GRU2 双层=2
    dropout: float = 0.3

    # ========== 训练 ==========
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 50
    grad_clip: float = 5.0
    lr_step_size: int = 15       # 每 N 个 epoch 衰减学习率
    lr_gamma: float = 0.5

    # ========== 生成 ==========
    max_gen_len: int = 80        # 生成诗歌最长字数
    temperature: float = 0.8     # 温度采样（<1 偏保守，>1 偏多样）
    top_k: int = 10              # top-k 采样
    top_p: float = 0.9           # nucleus 采样阈值
    # 藏头诗起始字
    start_words: str = "深度学习"
    # 意境前缀（先送入模型建立隐状态，不输出）
    prefix_words: Optional[str] = "白日依山尽,黄河入海流。"

    # ========== 对比实验 ==========
    compare_models: List[str] = field(default_factory=lambda: ["lstm", "gru", "gru2"])
    compare_epochs: int = 30     # 对比训练轮数

    # ========== 设备 ==========
    device: str = "cuda" if t.cuda.is_available() else "cpu"

    # ========== 路径 ==========
    model_save_dir: str = "checkpoints"
    log_dir: str = "logs"
    result_dir: str = "results"


# 预设配置——方便快速切换
def get_lstm_config() -> Config:
    return Config(model_type="lstm", num_layers=3)


def get_gru_config() -> Config:
    return Config(model_type="gru", num_layers=1)


def get_gru2_config() -> Config:
    return Config(model_type="gru2", num_layers=2)
