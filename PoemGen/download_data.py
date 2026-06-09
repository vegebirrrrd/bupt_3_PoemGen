"""
PoemGen 数据集自动下载
来源: GitHub chinese-poetry/chinese-poetry
唐诗: 全唐诗/poet.tang.[0-57000].json (58卷, ~5.5万首)
宋词: ci/ci.[0-21000].json (22卷, ~2.1万首)
"""

import os, re, json, time
import requests

BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master"

# 唐诗: 全唐诗目录, poet.tang.0.json ~ poet.tang.57000.json (step 1000)
TANG_FILES = [f"poet.tang.{i}.json" for i in range(0, 58000, 1000)]
TANG_DIR = "%E5%85%A8%E5%94%90%E8%AF%97"  # URL-encoded 全唐诗

# 宋词: ci 目录, ci.0.json ~ ci.21000.json (step 1000)
SONG_FILES = [f"ci.{i}.json" for i in range(0, 22000, 1000)]
SONG_DIR = "ci"

OUTPUT = "data/poetry.txt"
TIMEOUT = 30


def download(url: str) -> list:
    """下载单个 JSON 文件"""
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "PoemGen/1.0"})
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if r.status_code == 404:
                return []
        except Exception:
            if attempt < 2:
                time.sleep(1)
    return []


def extract(item: dict) -> str:
    lines = []
    for p in item.get("paragraphs", []):
        p = p.strip()
        if p.startswith("（") or p.startswith("("):
            continue
        lines.append(p)
    poem = "".join(lines)
    return re.sub(r"[^\u4e00-\u9fff，。！？、；：,.!?;:]", "", poem)


def main():
    print("=" * 55)
    print("  PoemGen — 诗歌数据集下载")
    print("=" * 55)
    os.makedirs("data", exist_ok=True)

    poems = set()

    # ===== 唐诗 =====
    print(f"\n[唐诗] {len(TANG_FILES)} 卷开始下载...")
    ok = 0
    for i, fname in enumerate(TANG_FILES):
        url = f"{BASE}/{TANG_DIR}/{fname}"
        data = download(url)
        if data:
            for item in data:
                p = extract(item)
                if 10 <= len(p) <= 200:
                    poems.add(p)
            ok += 1
        if (i + 1) % 10 == 0:
            print(f"  [{i+1:3d}/{len(TANG_FILES)}] 成功 {ok} 卷, 累计 {len(poems)} 首")
    print(f"  唐诗完成: {ok}/{len(TANG_FILES)} 卷, 共 {len(poems)} 首")

    # ===== 保存 =====
    print(f"\n📦 总计: {len(poems)} 首")
    if len(poems) < 100:
        print("❌ 数据太少，请检查网络")
        return

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for poem in sorted(poems):
            f.write(poem + "\n")

    for s in list(poems)[:3]:
        print(f"  {s[:70]}...")

    print(f"\n✅ 已保存到 {OUTPUT}")
    print(f"   运行: python main.py preprocess")


if __name__ == "__main__":
    main()
