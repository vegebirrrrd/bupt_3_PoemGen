"""
数据处理模块
- 读取原始诗歌语料 (data/poetry.txt)
- 构建字表 (word2ix, ix2word)
- 生成训练样本 (n-gram 方式)
- 保存/加载预处理数据 (poetry.npz)
"""

import os
import re
import numpy as np
import torch as t
from torch.utils.data import Dataset, DataLoader
from config import Config


class PoetryDataset(Dataset):
    """诗歌数据集：每个样本是长度为 seq_len 的序列块"""

    def __init__(self, data: np.ndarray, seq_len: int = 50):
        self.data = t.LongTensor(data)
        self.seq_len = seq_len
        self.num_seq = (len(self.data) - 1) // seq_len

    def __len__(self):
        return self.num_seq

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.data[start:end]
        return chunk[:-1], chunk[1:]


# ==================== 预处理函数 ====================

def clean_poem(line: str) -> str:
    """清洗单行诗歌：去空格、过滤无效字符"""
    line = line.strip()
    line = re.sub(r'[《》「」『』（）\(\)\[\]【】\s\d]', '', line)
    # 保留中文、常用标点
    line = re.sub(r'[^\u4e00-\u9fff，。！？、；：,.!?;:]', '', line)
    return line


def build_vocab(poems: list, min_freq: int = 2) -> tuple:
    """
    构建字表
    返回: (word2ix, ix2word)
    """
    from collections import Counter
    counter = Counter()
    for p in poems:
        counter.update(list(p))

    # 特殊符号
    specials = ['[PAD]', '[START]', '[END]', '[UNK]']
    word2ix = {w: i for i, w in enumerate(specials)}
    idx = len(specials)

    for char, freq in counter.most_common():
        if freq >= min_freq or char in '，。！？、；：':
            word2ix[char] = idx
            idx += 1

    ix2word = {v: k for k, v in word2ix.items()}
    return word2ix, ix2word


def poems_to_sequences(poems: list, word2ix: dict, max_len: int) -> np.ndarray:
    """
    将诗歌转换为 token 序列
    每首诗包装为: [START] + poem + [END]
    """
    sequences = []
    start_id = word2ix['[START]']
    end_id = word2ix['[END]']

    for p in poems:
        if len(p) < 2 or len(p) > max_len:
            continue
        seq = [start_id]
        for ch in p:
            seq.append(word2ix.get(ch, word2ix['[UNK]']))
        seq.append(end_id)
        sequences.append(seq)

    return np.array([token for seq in sequences for token in seq], dtype=np.int64)


def load_raw_poems(path: str, min_len: int = 10, max_len: int = 128) -> list:
    """加载原始诗歌文件，返回清洗后的诗句列表"""
    poems = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = clean_poem(line)
            if min_len <= len(line) <= max_len:
                poems.append(line)
    print(f"[Data] 加载诗歌 {len(poems)} 首")
    return poems


def process_data(config: Config, force: bool = False) -> tuple:
    """
    完整数据预处理流程
    返回: (word2ix, ix2word, train_loader, val_loader)
    """
    npz_path = config.processed_data_path

    if not force and os.path.exists(npz_path):
        print(f"[Data] 加载预处理数据: {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        word2ix = data['word2ix'].item()
        ix2word = data['ix2word'].item()
        train_data = data['train_data']
        val_data = data['val_data']
    else:
        # 1. 加载原始诗歌
        os.makedirs(os.path.dirname(config.data_path), exist_ok=True)
        if not os.path.exists(config.data_path):
            # 自动下载示例诗歌数据
            print(f"[Data] 原始数据不存在: {config.data_path}")
            print("[Data] 请将诗歌语料放在 data/poetry.txt，每行一首")
            print("[Data] 推荐使用全唐诗或唐诗三百首数据集")
            raise FileNotFoundError(f"请提供诗歌语料文件: {config.data_path}")

        poems = load_raw_poems(config.data_path, config.min_poem_len, config.max_poem_len)

        # 2. 构建字表
        word2ix, ix2word = build_vocab(poems)
        print(f"[Data] 字表大小: {len(word2ix)}")

        # 3. 转换序列
        sequences = poems_to_sequences(poems, word2ix, config.max_poem_len)

        # 4. 划分训练/验证集
        split = int(len(sequences) * 0.9)
        train_data = sequences[:split]
        val_data = sequences[split:]

        # 5. 保存
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        np.savez(npz_path,
                 word2ix=word2ix,
                 ix2word=ix2word,
                 train_data=train_data,
                 val_data=val_data)
        print(f"[Data] 预处理数据已保存: {npz_path}")

    # 构建 DataLoader
    train_dataset = PoetryDataset(train_data, seq_len=50)
    val_dataset = PoetryDataset(val_data, seq_len=50)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,  # 确保 batch 内长度一致 (每个 token 单独预测)
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )

    print(f"[Data] 训练 token 数: {len(train_data)}, 验证 token 数: {len(val_data)}")
    return word2ix, ix2word, train_loader, val_loader


def get_data_for_generation(npz_path: str) -> tuple:
    """加载字表用于生成（不构造 DataLoader）"""
    data = np.load(npz_path, allow_pickle=True)
    return data['word2ix'].item(), data['ix2word'].item()


if __name__ == "__main__":
    cfg = Config()
    word2ix, ix2word, train_ld, val_ld = process_data(cfg)
    print(f"词表大小: {len(word2ix)}")
    print(f"训练 batch 数: {len(train_ld)}, 验证 batch 数: {len(val_ld)}")
