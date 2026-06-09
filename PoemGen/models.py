"""
模型定义模块
支持三种模型架构，统一接口，通过 model_type 切换：
- LSTM:   多层 LSTM（原参考模型，默认3层）
- GRU:    单层 GRU
- GRU2:   双层 GRU（习题要求）

所有模型结构：Embedding -> RNN -> Linear -> vocab_size
"""

import torch as t
import torch.nn as nn
from config import Config


class PoetryModel(nn.Module):
    """诗词生成基础模型——可插拔 RNN 单元"""

    def __init__(self, config: Config, vocab_size: int, pad_idx: int = 0):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size

        # Embedding
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=pad_idx)

        # RNN 单元
        rnn_type = config.model_type.lower()

        if rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=config.embedding_dim,
                hidden_size=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=config.dropout if config.num_layers > 1 else 0,
                batch_first=False,
            )
            self.rnn_type = "lstm"
        elif rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=config.embedding_dim,
                hidden_size=config.hidden_dim,
                num_layers=1,
                dropout=0,
                batch_first=False,
            )
            self.rnn_type = "gru"
        elif rnn_type == "gru2":
            self.rnn = nn.GRU(
                input_size=config.embedding_dim,
                hidden_size=config.hidden_dim,
                num_layers=2,
                dropout=config.dropout,
                batch_first=False,
            )
            self.rnn_type = "gru"
        else:
            raise ValueError(f"未知模型类型: {rnn_type}，选 'lstm' / 'gru' / 'gru2'")

        # 输出层
        self.fc = nn.Linear(config.hidden_dim, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: t.Tensor, hidden=None):
        """
        x: (seq_len, batch_size) 的 token id
        hidden: 初始隐状态
        返回: (output, hidden)
          - output: (seq_len, batch_size, vocab_size)
        """
        seq_len, batch_size = x.shape

        # Embedding
        emb = self.embedding(x)              # (seq, batch, embed_dim)
        emb = self.dropout(emb)

        # RNN
        rnn_out, hidden = self.rnn(emb, hidden)  # rnn_out: (seq, batch, hidden_dim)

        # 输出
        rnn_out = self.dropout(rnn_out)
        output = self.fc(rnn_out)            # (seq, batch, vocab_size)
        return output, hidden

    def init_hidden(self, batch_size: int, device: t.device):
        """创建初始隐状态"""
        num_layers = self.config.num_layers
        h = t.zeros(num_layers, batch_size, self.config.hidden_dim, device=device)

        if self.rnn_type == "lstm":
            c = t.zeros(num_layers, batch_size, self.config.hidden_dim, device=device)
            return (h, c)
        else:
            # GRU 只有一种隐状态
            return h

    def get_model_info(self) -> str:
        """获取模型信息字符串"""
        params = sum(p.numel() for p in self.parameters())
        return (
            f"PoetryModel(type={self.config.model_type}, "
            f"vocab={self.vocab_size}, embed={self.config.embedding_dim}, "
            f"hidden={self.config.hidden_dim}, layers={self.config.num_layers}, "
            f"params={params:,})"
        )


def create_model(config: Config, vocab_size: int, pad_idx: int = 0) -> PoetryModel:
    """工厂方法：根据配置创建模型"""
    model = PoetryModel(config, vocab_size, pad_idx)
    model.to(config.device)
    print(f"[Model] {model.get_model_info()}")
    return model
