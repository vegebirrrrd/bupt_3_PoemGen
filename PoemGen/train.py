"""
训练模块
- 支持 LSTM / GRU / 双层GRU 训练
- 自动保存最佳模型
- 记录训练日志和 loss 曲线数据（供对比使用）
"""

import os
import json
import torch as t
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import Config, get_lstm_config, get_gru_config, get_gru2_config
from data import process_data
from models import create_model


def train_epoch(model, dataloader, optimizer, criterion, device, grad_clip):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    total_tokens = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs = inputs.to(device).T                # (seq_len, batch_size)
        targets = targets.to(device).T              # (seq_len, batch_size)

        # 初始化隐状态
        hidden = model.init_hidden(inputs.size(1), device)

        optimizer.zero_grad()

        # 前向
        output, _ = model(inputs, hidden)
        # output: (1, batch_size, vocab_size), targets: (1, batch_size)
        loss = criterion(output.reshape(-1, output.size(-1)), targets.reshape(-1))

        # 反向
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * inputs.size(1)
        total_tokens += inputs.size(1)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_tokens, 1)


@t.no_grad()
def evaluate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in tqdm(dataloader, desc="Eval", leave=False):
        inputs = inputs.to(device).T
        targets = targets.to(device).T

        hidden = model.init_hidden(inputs.size(1), device)
        output, _ = model(inputs, hidden)
        loss = criterion(output.reshape(-1, output.size(-1)), targets.reshape(-1))

        total_loss += loss.item() * inputs.size(1)
        total_tokens += inputs.size(1)

    return total_loss / max(total_tokens, 1)


def save_model(model, config: Config, path: str):
    """保存模型"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'vocab_size': model.vocab_size,
        'model_type': config.model_type,
    }, path)
    print(f"[Train] 模型已保存: {path}")


def plot_losses(train_losses, val_losses, save_path: str, model_type: str):
    """绘制 loss 曲线"""
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=1.5)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Curve - {model_type.upper()}')
    plt.legend()
    plt.grid(alpha=0.3)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Train] Loss 曲线已保存: {save_path}")


def train(config: Config, save_prefix: str = ""):
    """
    完整训练流程
    save_prefix: 模型保存前缀（用于区分不同模型）
    """
    device = t.device(config.device)
    print(f"\n{'='*60}")
    print(f"[Train] 开始训练: {config.model_type.upper()}")
    print(f"[Train] 设备: {device}")
    print(f"[Train] Epochs: {config.epochs}, Batch: {config.batch_size}, LR: {config.lr}")
    print(f"{'='*60}\n")

    # 1. 数据准备
    word2ix, ix2word, train_loader, val_loader = process_data(config)
    vocab_size = len(word2ix)

    # 2. 模型
    model = create_model(config, vocab_size)
    model = model.to(device)

    # 3. 优化器和调度器
    optimizer = Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = StepLR(optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma)
    criterion = nn.CrossEntropyLoss(ignore_index=word2ix['[PAD]'])

    # 4. 训练循环
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    model_name = f"{save_prefix}{config.model_type}_best.pth"
    save_path = os.path.join(config.model_save_dir, model_name)

    for epoch in range(1, config.epochs + 1):
        print(f"\n--- Epoch {epoch}/{config.epochs} ---")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, config.grad_clip)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        current_lr = scheduler.get_last_lr()[0]
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.2e}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, config, save_path)
            print(f"  ✓ 最佳模型 (Val Loss: {best_val_loss:.4f})")

    # 5. 保存 loss 记录
    log_data = {
        'model_type': config.model_type,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
    }
    log_path = os.path.join(config.log_dir, f"{config.model_type}_log.json")
    os.makedirs(config.log_dir, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)

    # 6. 绘制 loss 曲线
    plot_path = os.path.join(config.log_dir, f"{config.model_type}_loss.png")
    plot_losses(train_losses, val_losses, plot_path, config.model_type)

    print(f"\n[Train] {config.model_type.upper()} 训练完成! 最佳 Val Loss: {best_val_loss:.4f}")
    return model, train_losses, val_losses, best_val_loss


# ==================== 便捷入口 ====================

def train_lstm():
    config = get_lstm_config()
    train(config)


def train_gru():
    config = get_gru_config()
    train(config)


def train_gru2():
    config = get_gru2_config()
    train(config)


def train_all():
    """依次训练所有模型"""
    for model_type in ["lstm", "gru", "gru2"]:
        print(f"\n{'#'*60}")
        print(f"# 训练 {model_type.upper()}")
        print(f"{'#'*60}")
        if model_type == "lstm":
            config = get_lstm_config()
        elif model_type == "gru":
            config = get_gru_config()
        else:
            config = get_gru2_config()
        train(config)


if __name__ == "__main__":
    import fire
    fire.Fire({
        'lstm': train_lstm,
        'gru': train_gru,
        'gru2': train_gru2,
        'all': train_all,
    })
