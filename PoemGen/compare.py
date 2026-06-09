"""
模型对比模块
- 自动训练 LSTM / GRU / 双层GRU
- 汇总训练 loss 曲线
- 使用相同输入生成对比样本
- 输出对比报告
"""

import os
import json
import torch as t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import Config, get_lstm_config, get_gru_config, get_gru2_config
from data import get_data_for_generation
from models import PoetryModel
from train import train
from generate import generate, process_word, format_poem


def run_all_training(config: Config = None):
    """
    依次训练三个模型并记录结果
    返回: {model_type: (train_losses, val_losses, best_val_loss)}
    """
    if config is None:
        config = Config()
        config.epochs = config.compare_epochs

    results = {}
    model_configs = {
        "lstm": get_lstm_config(),
        "gru": get_gru_config(),
        "gru2": get_gru2_config(),
    }

    for model_type in config.compare_models:
        print(f"\n{'#'*60}")
        print(f"# 对比训练: {model_type.upper()}")
        print(f"{'#'*60}")
        cfg = model_configs[model_type]
        cfg.epochs = config.compare_epochs
        cfg.device = config.device
        _, train_losses, val_losses, best_val = train(cfg)
        results[model_type] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val,
        }

    # 保存对比结果
    save_path = os.path.join(config.result_dir, "compare_results.json")
    os.makedirs(config.result_dir, exist_ok=True)
    # 转换 numpy 类型
    serializable = {}
    for k, v in results.items():
        serializable[k] = {
            'train_losses': [float(x) for x in v['train_losses']],
            'val_losses': [float(x) for x in v['val_losses']],
            'best_val_loss': float(v['best_val_loss']),
        }
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[Compare] 对比结果已保存: {save_path}")

    return results


def plot_compare_losses(results: dict, save_path: str):
    """
    绘制三模型 Loss 对比图
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {'lstm': '#2196F3', 'gru': '#FF9800', 'gru2': '#4CAF50'}
    line_styles = {'lstm': '-', 'gru': '--', 'gru2': '-.'}

    # 训练 Loss
    ax = axes[0]
    for model_type, data in results.items():
        epochs = range(1, len(data['train_losses']) + 1)
        ax.plot(epochs, data['train_losses'],
                color=colors.get(model_type, 'gray'),
                linestyle=line_styles.get(model_type, '-'),
                linewidth=1.5, label=f'{model_type.upper()} Train')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(alpha=0.3)

    # 验证 Loss
    ax = axes[1]
    for model_type, data in results.items():
        epochs = range(1, len(data['val_losses']) + 1)
        ax.plot(epochs, data['val_losses'],
                color=colors.get(model_type, 'gray'),
                linestyle=line_styles.get(model_type, '-'),
                linewidth=1.5, label=f'{model_type.upper()} Val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Validation Loss Comparison')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Compare] 对比图已保存: {save_path}")


def generate_comparison_samples(config: Config = None):
    """
    用相同输入从三个模型生成诗歌进行对比
    """
    if config is None:
        config = Config()

    word2ix, ix2word = get_data_for_generation(config.processed_data_path)
    vocab_size = len(word2ix)
    device = t.device(config.device)

    # 测试样例
    test_cases = [
        {"mode": "acrostic", "start": "深度学习"},
        {"mode": "acrostic", "start": "人工智能"},
        {"mode": "continue", "start": "白日"},
        {"mode": "continue", "start": "春风"},
        {"mode": "free", "start": ""},
    ]

    results = {}
    model_types = ["lstm", "gru", "gru2"]

    for mt in model_types:
        model_path = f"{config.model_save_dir}/{mt}_best.pth"
        if not os.path.exists(model_path):
            print(f"[Compare] ⚠ 模型不存在: {model_path}，跳过")
            continue

        checkpoint = t.load(model_path, map_location=device)
        # 根据 checkpoint 里的 model_type 创建正确架构
        mt_real = checkpoint.get('model_type', mt)
        cfg = Config()
        cfg.model_type = mt_real
        if mt_real == 'gru': cfg.num_layers = 1
        elif mt_real == 'gru2': cfg.num_layers = 2
        model = PoetryModel(cfg, vocab_size)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        results[mt] = []
        for tc in test_cases:
            mode = tc['mode']
            start = process_word(tc['start'], '春') if tc['start'] else tc['start']
            prefix = process_word(config.prefix_words, None) if config.prefix_words else None
            try:
                poem = generate(model, mode, start, prefix, ix2word, word2ix, config)
                results[mt].append({
                    'mode': mode,
                    'start': tc['start'],
                    'poem': poem,
                    'formatted': format_poem(poem),
                })
            except Exception as e:
                results[mt].append({
                    'mode': mode,
                    'start': tc['start'],
                    'poem': f'[ERROR] {e}',
                    'formatted': f'[ERROR] {e}',
                })

    # 保存样本
    save_path = os.path.join(config.result_dir, "compare_samples.json")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[Compare] 对比样本已保存: {save_path}")

    return results


def print_comparison_report(results: dict, training_results: dict = None):
    """打印对比报告"""
    print(f"\n{'='*70}")
    print(f"  诗词生成模型对比报告")
    print(f"{'='*70}")

    # 训练指标
    if training_results:
        print(f"\n{'─'*50}")
        print(f"  📊 训练指标对比")
        print(f"{'─'*50}")
        print(f"  {'模型':<10} {'最佳 Val Loss':<18}")
        print(f"  {'─'*40}")
        best_model = None
        best_loss = float('inf')
        for mt, data in training_results.items():
            best_val = data['best_val_loss']
            marker = " ← 最优" if best_val < best_loss else ""
            if best_val < best_loss:
                best_loss = best_val
                best_model = mt
            print(f"  {mt.upper():<10} {best_val:<18.4f}{marker}")
        print(f"  {'─'*40}")
        if best_model:
            print(f"  🏆 最佳模型: {best_model.upper()} (Val Loss: {best_loss:.4f})")

    # 生成样本
    print(f"\n{'─'*50}")
    print(f"  📝 生成样本对比")
    print(f"{'─'*50}")

    if not results:
        print("  无样本数据")
        return

    # 按测试用例分组
    num_cases = len(next(iter(results.values())))
    for i in range(num_cases):
        case_info = next(iter(results.values()))[i]
        print(f"\n  【{case_info['mode']}】 开头: '{case_info['start']}'")
        print(f"  {'─'*40}")
        for mt in results:
            if i < len(results[mt]):
                poem = results[mt][i]['formatted']
                # 缩进显示
                indented = '\n    '.join(poem.split('\n'))
                print(f"  [{mt.upper()}]")
                print(f"    {indented}")

    print(f"\n{'='*70}\n")


def compare_all(config: Config = None):
    """执行完整对比流程"""
    if config is None:
        config = Config()

    print("\n" + "=" * 70)
    print("  诗词生成模型对比实验")
    print("  模型: LSTM vs GRU vs 双层GRU")
    print("=" * 70)

    # Step 1: 训练所有模型
    print("\n[Step 1/3] 训练所有模型...")
    training_results = run_all_training(config)

    # Step 2: 绘制对比图
    print("\n[Step 2/3] 绘制 Loss 对比图...")
    plot_path = os.path.join(config.result_dir, "loss_comparison.png")
    plot_compare_losses(training_results, plot_path)

    # Step 3: 生成对比样本
    print("\n[Step 3/3] 生成对比样本...")
    sample_results = generate_comparison_samples(config)

    # 打印报告
    print_comparison_report(sample_results, training_results)


if __name__ == "__main__":
    import fire
    fire.Fire({
        'all': compare_all,
        'train': run_all_training,
        'samples': generate_comparison_samples,
    })
