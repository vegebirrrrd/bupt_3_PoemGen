import re

# ===== 1. 修改 data.py: PoetryDataset 改为序列模式 =====
with open("data.py", "r", encoding="utf-8") as f:
    data_code = f.read()

old_ds = '''class PoetryDataset(Dataset):
    """诗歌数据集：每个样本是 (input_seq, target_seq)，target 为 input 右移一位"""

    def __init__(self, data: np.ndarray):
        self.data = t.LongTensor(data)

    def __len__(self):
        return len(self.data) - 1

    def __getitem__(self, idx):
        return self.data[idx], self.data[idx + 1]'''

new_ds = '''class PoetryDataset(Dataset):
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
        return chunk[:-1], chunk[1:]'''

data_code = data_code.replace(old_ds, new_ds)

with open("data.py", "w", encoding="utf-8") as f:
    f.write(data_code)
print("✅ data.py 已修改（序列模式）")

# ===== 2. 修改 train.py: 移除 unsqueeze =====
with open("train.py", "r", encoding="utf-8") as f:
    train_code = f.read()

train_code = train_code.replace(
    'inputs = inputs.to(device).unsqueeze(0)     # (1, batch_size)',
    'inputs = inputs.to(device).T                # (seq_len, batch_size)'
)
train_code = train_code.replace(
    'targets = targets.to(device).unsqueeze(0)   # (1, batch_size)',
    'targets = targets.to(device).T              # (seq_len, batch_size)'
)

with open("train.py", "w", encoding="utf-8") as f:
    f.write(train_code)
print("✅ train.py 已修改（序列批处理）")
print("🎉 补丁完成！速度预计提升 50 倍")
