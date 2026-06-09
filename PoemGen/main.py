"""
PoemGen 统一命令行入口

用法示例:
    # 数据预处理
    python main.py preprocess

    # 训练单个模型
    python main.py train --model_type=lstm
    python main.py train --model_type=gru
    python main.py train --model_type=gru2

    # 训练所有模型
    python main.py train --model_type=all

    # 生成诗歌
    python main.py gen --model_type=lstm --mode=acrostic --start_words=深度学习
    python main.py gen --model_type=gru2 --mode=continue --start_words=白日
    python main.py gen --model_type=lstm --mode=free

    # 模型对比（训练+生成+报告）
    python main.py compare

    # 仅生成对比样本（已有训练好的模型）
    python main.py compare --samples_only

    # 交互式生成
    python main.py interactive --model_type=lstm
"""

import os
import sys
import torch as t
from config import Config, get_lstm_config, get_gru_config, get_gru2_config


def cmd_preprocess(force: bool = False):
    """数据预处理"""
    from data import process_data
    cfg = Config()
    process_data(cfg, force=force)


def cmd_train(model_type: str = "lstm", epochs: int = None):
    """训练模型"""
    from train import train

    if model_type == "all":
        if model_type == "lstm":
            cfg = get_lstm_config()
        elif model_type == "gru":
            cfg = get_gru_config()
        elif model_type == "gru2":
            cfg = get_gru2_config()

        model_types = ["lstm", "gru", "gru2"]
        for mt in model_types:
            print(f"\n{'#'*60}")
            print(f"# 训练 {mt.upper()}")
            print(f"{'#'*60}")
            if mt == "lstm":
                cfg = get_lstm_config()
            elif mt == "gru":
                cfg = get_gru_config()
            else:
                cfg = get_gru2_config()
            if epochs:
                cfg.epochs = epochs
            train(cfg)
    else:
        if model_type == "lstm":
            cfg = get_lstm_config()
        elif model_type == "gru":
            cfg = get_gru_config()
        elif model_type == "gru2":
            cfg = get_gru2_config()
        else:
            print(f"未知模型类型: {model_type}，可选 lstm/gru/gru2/all")
            return
        if epochs:
            cfg.epochs = epochs
        train(cfg)


def cmd_gen(model_type: str = "lstm", mode: str = "acrostic",
            start_words: str = "深度学习", prefix_words: str = None,
            temperature: float = None, top_k: int = None, top_p: float = None):
    """生成诗歌"""
    from data import get_data_for_generation
    from models import PoetryModel
    from generate import generate, process_word, format_poem

    cfg = Config()
    cfg.model_type = model_type

    if temperature is not None:
        cfg.temperature = temperature
    if top_k is not None:
        cfg.top_k = top_k
    if top_p is not None:
        cfg.top_p = top_p

    # 加载字表
    word2ix, ix2word = get_data_for_generation(cfg.processed_data_path)
    vocab_size = len(word2ix)

    # 加载模型
    model_path = f"{cfg.model_save_dir}/{model_type}_best.pth"
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        print("   请先训练: python main.py train --model_type=" + model_type)
        return

    checkpoint = t.load(model_path, map_location=cfg.device)
    model = PoetryModel(cfg, vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(cfg.device)
    model.eval()

    # 规整输入
    start = process_word(start_words, defword='春')
    prefix = process_word(prefix_words, None) if prefix_words else None

    # 生成
    poem = generate(model, mode, start, prefix, ix2word, word2ix, cfg)

    print(f"\n{'='*50}")
    print(f"  🎨 模式: {mode} | 🤖 模型: {model_type.upper()}")
    if start_words:
        print(f"  📝 输入: {start_words}")
    print(f"{'='*50}")
    print(f"\n{format_poem(poem)}\n")
    print(f"{'='*50}")
    print(f"  原始: {poem}")


def cmd_compare(samples_only: bool = False, epochs: int = 30):
    """模型对比"""
    from compare import compare_all, generate_comparison_samples, print_comparison_report, run_all_training
    import json

    cfg = Config()
    cfg.compare_epochs = epochs

    if samples_only:
        # 仅用已有模型生成样本
        print("\n仅生成对比样本（不重新训练）...")
        results = generate_comparison_samples(cfg)
        # 加载训练日志（如果有的话）
        training_results = {}
        for mt in ["lstm", "gru", "gru2"]:
            log_path = f"{cfg.log_dir}/{mt}_log.json"
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
                training_results[mt] = log_data
        print_comparison_report(results, training_results if training_results else None)
    else:
        compare_all(cfg)


def cmd_interactive(model_type: str = "lstm"):
    """交互式诗歌生成"""
    from data import get_data_for_generation
    from models import PoetryModel
    from generate import generate, process_word, format_poem

    cfg = Config()
    cfg.model_type = model_type

    word2ix, ix2word = get_data_for_generation(cfg.processed_data_path)
    vocab_size = len(word2ix)

    model_path = f"{cfg.model_save_dir}/{model_type}_best.pth"
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        print("   请先训练: python main.py train --model_type=" + model_type)
        return

    checkpoint = t.load(model_path, map_location=cfg.device)
    model = PoetryModel(cfg, vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(cfg.device)
    model.eval()

    print(f"\n{'='*50}")
    print(f"  🎭 PoemGen 交互模式 [{model_type.upper()}]")
    print(f"  模式: acrostic(藏头) / continue(续写) / free(自由)")
    print(f"  输入 'q' 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            user_input = input("> ").strip()
            if user_input.lower() == 'q':
                print("再见！")
                break

            if not user_input:
                continue

            parts = user_input.split(maxsplit=1)
            mode = parts[0]
            start = parts[1] if len(parts) > 1 else ""

            if mode not in ("acrostic", "continue", "free"):
                print("模式错误，请使用: acrostic / continue / free")
                continue

            if mode != "free" and not start:
                if mode == "acrostic":
                    start = "深度学习"
                else:
                    start = "白日"

            start = process_word(start, '春')
            poem = generate(model, mode, start, None, ix2word, word2ix, cfg)
            print(f"\n{format_poem(poem)}\n")

        except KeyboardInterrupt:
            print("\n再见！")
            break
        except Exception as e:
            print(f"错误: {e}")


def cmd_info():
    """显示项目信息"""
    print(f"""
{'='*50}
  PoemGen - 诗词生成实验
{'='*50}

  项目结构:
    config.py     - 全局配置
    data.py       - 数据处理（预处理/字表/Dataset）
    models.py     - 模型定义（LSTM / GRU / 双层GRU）
    train.py      - 训练脚本
    generate.py   - 生成脚本（藏头/续写/自由）
    compare.py    - 模型对比脚本
    main.py       - 统一入口（当前文件）

  快速开始:
    1. 准备数据: 将诗歌语料放入 data/poetry.txt
    2. 预处理:   python main.py preprocess
    3. 训练:     python main.py train --model_type=all
    4. 生成:     python main.py gen --mode=acrostic --start_words=深度学习
    5. 对比:     python main.py compare

  云训练:
    修改 config.py 中的参数，上传项目到云服务器
    pip install -r requirements.txt
    python main.py train --model_type=all --epochs=100
{'='*50}
""")


if __name__ == "__main__":
    import fire

    commands = {
        'preprocess': cmd_preprocess,
        'train': cmd_train,
        'gen': cmd_gen,
        'compare': cmd_compare,
        'interactive': cmd_interactive,
        'info': cmd_info,
    }

    if len(sys.argv) == 1:
        cmd_info()
    else:
        fire.Fire(commands)
