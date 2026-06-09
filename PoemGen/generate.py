"""
诗词生成模块
支持三种生成模式，基于老师参考代码改进：
1. acrostic  - 藏头诗（原代码逻辑保留+增强）
2. continue  - 续写模式（习题1：给定开头自由续写）
3. free      - 完全自由生成

增强功能：
- 温度采样 (temperature)
- top-k / top-p (nucleus) 采样
- 批量生成
"""

import torch as t
import torch.nn.functional as F
import re
from config import Config


# ==================== 文本处理 ====================

def process_word(words: str, defword: str = '春') -> str:
    """
    规整输入文字（保留老师原逻辑）
    - 保证可打印
    - 半角标点转全角
    """
    if not words:
        return defword
    if words.isprintable():
        new_words = words
    else:
        try:
            new_words = words.encode('ascii', 'surrogateescape').decode('utf8')
        except Exception:
            new_words = defword
    # 半角→全角
    new_words = new_words.replace(',', '，').replace('.', '。').replace('?', '？')
    new_words = new_words.replace('!', '！').replace(';', '；').replace(':', '：')
    return new_words


# ==================== 采样策略 ====================

@t.no_grad()
def sample_token(logits: t.Tensor, temperature: float, top_k: int, top_p: float) -> int:
    """
    从 logits 采样一个 token
    支持: temperature scaling + top-k + top-p (nucleus)
    """
    # Temperature
    if temperature != 1.0 and temperature > 0:
        logits = logits / temperature

    # Top-k
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < t.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = -1e10

    # Top-p (nucleus)
    if top_p < 1.0:
        sorted_logits, sorted_indices = t.sort(logits, descending=True)
        cumulative_probs = t.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = -1e10

    probs = F.softmax(logits, dim=-1)
    token_id = t.multinomial(probs, 1).item()
    return token_id


# ==================== 生成核心 ====================

@t.no_grad()
def gen_acrostic(model, start_words: str, ix2word: dict, word2ix: dict,
                 prefix_words: str = None, config: Config = None):
    """
    藏头诗生成（习题原始逻辑，增强版）
    - 每句开头用藏头字
    - 可选意境前缀 (prefix_words) 预热模型隐状态
    """
    if config is None:
        config = Config()
    device = next(model.parameters()).device
    model.eval()

    results = []
    start_word_len = len(start_words)

    # 输入起始符
    input_ids = t.LongTensor([word2ix['[START]']]).unsqueeze(1).to(device)  # (1, 1)
    hidden = None

    # 意境预热
    if prefix_words:
        for word in prefix_words:
            if word not in word2ix:
                continue
            output, hidden = model(input_ids, hidden)
            token_id = t.LongTensor([word2ix[word]]).unsqueeze(1).to(device)
            input_ids = token_id

    index = 0               # 已生成的藏头字数
    pre_word = '[START]'    # 上一个词

    for _ in range(config.max_gen_len):
        output, hidden = model(input_ids, hidden)  # output: (1, 1, vocab_size)

        # 采样下一个字
        logits = output[0, 0, :]
        token_idx = sample_token(logits, config.temperature, config.top_k, config.top_p)
        w = ix2word.get(token_idx, '。')

        if w == '[END]':
            results.append('。')
            break

        # 遇到句首（上一词是标点或起始符），送入藏头字
        if pre_word in {'，', '。', '！', '？', '、', '；', '[START]'}:
            if index == start_word_len:
                # 藏头字用完
                results.append('。')
                break
            else:
                w = start_words[index]
                index += 1

        input_ids = t.LongTensor([word2ix.get(w, word2ix['[UNK]'])]).unsqueeze(1).to(device)
        results.append(w)
        pre_word = w

    return ''.join(results)


@t.no_grad()
def gen_continue(model, start_words: str, ix2word: dict, word2ix: dict,
                 prefix_words: str = None, config: Config = None):
    """
    续写模式（习题1 要求）
    - 只给定开头几个字，模型自由续写
    - 不同于藏头诗——不做强制替换，完全由模型生成
    """
    if config is None:
        config = Config()
    device = next(model.parameters()).device
    model.eval()

    results = list(start_words)  # 开头字直接加入结果
    input_ids = t.LongTensor([word2ix['[START]']]).unsqueeze(1).to(device)
    hidden = None

    # 意境预热
    if prefix_words:
        for word in prefix_words:
            if word not in word2ix:
                continue
            output, hidden = model(input_ids, hidden)
            input_ids = t.LongTensor([word2ix[word]]).unsqueeze(1).to(device)

    # 先喂入开头字，建立上下文
    for ch in start_words:
        if ch not in word2ix:
            ch = '[UNK]'
        token_id = t.LongTensor([word2ix[ch]]).unsqueeze(1).to(device)
        output, hidden = model(token_id, hidden)
        input_ids = token_id

    pre_word = start_words[-1] if start_words else '[START]'

    for _ in range(config.max_gen_len - len(start_words)):
        output, hidden = model(input_ids, hidden)
        logits = output[0, 0, :]
        token_idx = sample_token(logits, config.temperature, config.top_k, config.top_p)
        w = ix2word.get(token_idx, '。')

        if w == '[END]':
            results.append('。')
            break

        input_ids = t.LongTensor([word2ix.get(w, word2ix['[UNK]'])]).unsqueeze(1).to(device)
        results.append(w)
        pre_word = w

    return ''.join(results)


@t.no_grad()
def gen_free(model, ix2word: dict, word2ix: dict,
             prefix_words: str = None, config: Config = None):
    """
    完全自由生成模式
    - 不需要藏头字，也不需要开头字
    - 仅可选择意境前缀引导风格
    """
    if config is None:
        config = Config()
    device = next(model.parameters()).device
    model.eval()

    results = []
    input_ids = t.LongTensor([word2ix['[START]']]).unsqueeze(1).to(device)
    hidden = None

    # 意境预热
    if prefix_words:
        for word in prefix_words:
            if word not in word2ix:
                continue
            output, hidden = model(input_ids, hidden)
            input_ids = t.LongTensor([word2ix[word]]).unsqueeze(1).to(device)

    pre_word = '[START]'

    for _ in range(config.max_gen_len):
        output, hidden = model(input_ids, hidden)
        logits = output[0, 0, :]
        token_idx = sample_token(logits, config.temperature, config.top_k, config.top_p)
        w = ix2word.get(token_idx, '。')

        if w == '[END]':
            results.append('。')
            break

        input_ids = t.LongTensor([word2ix.get(w, word2ix['[UNK]'])]).unsqueeze(1).to(device)
        results.append(w)
        pre_word = w

    return ''.join(results)


# ==================== 格式美化 ====================

def format_poem(poem: str, line_len: int = 5) -> str:
    """
    将生成的连续字符串按标点断行
    """
    # 按标点切分并每 N 个字换行
    lines = re.split(r'([，。！？、；])', poem)
    result = []
    current = ""
    for part in lines:
        if part in '，。！？、；':
            current += part
            if part == '。':
                result.append(current)
                current = ""
        else:
            current += part
            if len(current) >= line_len:
                result.append(current)
                current = ""
    if current:
        result.append(current)

    # 每行最多 line_len*2 个字，超过则强制断行
    formatted = []
    for line in result:
        while len(line) > line_len * 2 + 1:
            formatted.append(line[:line_len * 2])
            line = line[line_len * 2:]
        formatted.append(line)

    return '\n'.join(formatted)


# ==================== 统一生成入口 ====================

def generate(model, mode: str, start_words: str = "",
             prefix_words: str = None, ix2word: dict = None, word2ix: dict = None,
             config: Config = None) -> str:
    """
    统一生成接口

    参数:
        model:      已加载的 PoetryModel
        mode:       生成模式 "acrostic" | "continue" | "free"
        start_words: 藏头字(acrostic) 或 开头字(continue)
        prefix_words: 意境前缀（可选）
        ix2word, word2ix: 字表
        config:     配置（可选）

    返回:
        生成的诗歌字符串
    """
    if config is None:
        config = Config()

    start_words = process_word(start_words, defword='春')
    if prefix_words:
        prefix_words = process_word(prefix_words, defword=None)

    if mode == "acrostic":
        poem = gen_acrostic(model, start_words, ix2word, word2ix, prefix_words, config)
    elif mode == "continue":
        poem = gen_continue(model, start_words, ix2word, word2ix, prefix_words, config)
    elif mode == "free":
        poem = gen_free(model, ix2word, word2ix, prefix_words, config)
    else:
        raise ValueError(f"未知生成模式: {mode}，可选 'acrostic' | 'continue' | 'free'")

    return poem


def generate_batch(model, mode: str, start_words_list: list,
                   prefix_words: str = None, ix2word: dict = None, word2ix: dict = None,
                   config: Config = None):
    """批量生成"""
    results = []
    for sw in start_words_list:
        poem = generate(model, mode, sw, prefix_words, ix2word, word2ix, config)
        results.append(poem)
    return results


# ==================== CLI ====================

def gen( **kwargs):
    """
    命令行入口（兼容老师原接口风格）

    Usage:
        python generate.py --model_type=lstm --mode=acrostic --start_words=深度学习
        python generate.py --model_type=gru2 --mode=continue --start_words=白日
        python generate.py --model_type=lstm --mode=free
    """
    from data import get_data_for_generation
    import torch as t

    # 构建配置
    cfg = Config()
    for k, v in kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    # 加载字表
    word2ix, ix2word = get_data_for_generation(cfg.processed_data_path)
    vocab_size = len(word2ix)

    # 加载模型
    from models import PoetryModel
    model_path = f"{cfg.model_save_dir}/{cfg.model_type}_best.pth"
    checkpoint = t.load(model_path, map_location=cfg.device)
    model = PoetryModel(cfg, vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(cfg.device)
    model.eval()

    # 规整输入
    mode = kwargs.get('mode', 'acrostic')
    start_words = process_word(kwargs.get('start_words', cfg.start_words))
    prefix_words = process_word(kwargs.get('prefix_words', cfg.prefix_words)) if cfg.prefix_words else None

    # 生成
    poem = generate(model, mode, start_words, prefix_words, ix2word, word2ix, cfg)

    print(f"\n{'='*40}")
    print(f"  模式: {mode} | 模型: {cfg.model_type.upper()}")
    print(f"  开头: {start_words}")
    print(f"{'='*40}")
    print(f"\n{format_poem(poem)}\n")
    print(f"{'='*40}")
    print(f"  原始输出: {poem}")


if __name__ == "__main__":
    import fire
    fire.Fire(gen)
