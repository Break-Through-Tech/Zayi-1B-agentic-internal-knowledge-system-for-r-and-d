"""Regenerate the figures used in README.md.

Writes three PNGs to assets/readme/:
  eda_words_per_page.png     page lengths across the 218 extracted pages
  eda_chunk_tokens.png       word-sized vs token-sized chunks against the 512-token limit
  results_oct_vs_final.png   October baseline vs final evaluation (40 questions)

Run from the repository root:  python scripts/make_readme_figures.py
No API calls. Needs the embedding tokenizer (downloaded on first use).
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.chunking import ChunkingConfig, build_chunks, get_tokenizer  # noqa: E402
from src.cleaning import clean_pages  # noqa: E402
from src.data_io import load_pages  # noqa: E402

OUT = ROOT / "assets" / "readme"

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
TOKEN_LIMIT = 512

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def words_per_page(pages):
    words = [len(p["text"].split()) for p in pages]
    mean = statistics.mean(words)
    long_pages = [p for p, w in zip(pages, words) if w > 1000]
    survey = [p for p in long_pages if "A Survey" in p["paper_title"]]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.grid(axis="x", visible=False)
    ax.hist(words, bins=range(0, max(words) + 100, 100), color=BLUE,
            edgecolor="white", linewidth=2)
    ax.axvline(mean, color=INK, linestyle="--", linewidth=1.5)
    ax.text(mean - 20, ax.get_ylim()[1] * 0.93, f"mean {mean:.0f} words",
            color=INK, fontsize=10, ha="right",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.annotate(
        f"{len(long_pages)} pages over 1,000 words;\n{len(survey)} are the RAG survey's\n"
        "dense reference list",
        xy=(1350, 4.5), xytext=(1000, ax.get_ylim()[1] * 0.45),
        color=INK_2, fontsize=10,
        arrowprops={"arrowstyle": "->", "color": INK_2},
    )
    ax.set_title(f"Words per page across {len(pages)} pages of 10 papers")
    ax.set_xlabel("Words on the page")
    ax.set_ylabel("Pages")
    _save(fig, "eda_words_per_page.png")


def chunk_tokens(pages, tokenizer):
    # First attempt: 400-word windows with 80 words of overlap, within each page.
    word_chunks = []
    for p in pages:
        w = p["text"].split()
        for start in range(0, len(w), 320):
            word_chunks.append(" ".join(w[start:start + 400]))
            if start + 400 >= len(w):
                break
    word_tokens = [len(tokenizer(c)["input_ids"]) for c in word_chunks]
    over = sum(t > TOKEN_LIMIT for t in word_tokens)

    # Final pipeline: 512 tokens with 64 overlap, measured by the model's tokenizer.
    final = build_chunks(clean_pages(pages), ChunkingConfig())
    final_tokens = [c["metadata"]["token_count"] for c in final]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                      gridspec_kw={"hspace": 0.35})
    bins = range(0, max(word_tokens) + 64, 64)  # 512 falls on a bin edge
    panels = (
        (top, word_tokens, ORANGE,
         f"First attempt: 400-word chunks ({len(word_tokens)})",
         f"{over / len(word_tokens):.0%} run past the limit; the extra\n"
         "text would be silently dropped when embedded"),
        (bottom, final_tokens, BLUE,
         f"Final: chunks capped at 512 tokens, 64 overlap ({len(final_tokens)})",
         f"all fit (largest {max(final_tokens)} tokens),\nso every word is embedded"),
    )
    for ax, values, color, title, note in panels:
        ax.grid(axis="x", visible=False)
        ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=2)
        ax.axvline(TOKEN_LIMIT, color=INK, linestyle="--", linewidth=1.5)
        ax.set_title(title, fontsize=11, fontweight="normal")
        ax.set_ylabel("Chunks")
        ax.text(TOKEN_LIMIT + 240, ax.get_ylim()[1] * 0.55, note, color=INK_2,
                fontsize=10)
    top.text(TOKEN_LIMIT - 12, top.get_ylim()[1] * 0.92, "512-token model limit",
             color=INK, fontsize=10, ha="right")
    fig.suptitle("Why chunks are sized in tokens, not words", x=0.125, ha="left",
                 fontweight="bold", fontsize=13)
    bottom.set_xlabel("Tokens per chunk (bge-small tokenizer)")
    _save(fig, "eda_chunk_tokens.png")
    return over, len(word_tokens), len(final_tokens), max(final_tokens)


def results():
    data = json.loads((ROOT / "data/eval/final_comparison.json").read_text())
    oct_s, fin_s = data["october"]["summary"], data["final"]["summary"]
    metrics = [
        ("Fully correct answer", "correct"),
        ("Answer cites an evidence page", "cited_evidence_page"),
        ("Right page in the top 5", "page_hit_at_5"),
        ("All citation labels valid", "citation_valid"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.grid(axis="y", visible=False)
    h = 0.36
    for i, (label, key) in enumerate(metrics):
        y = len(metrics) - 1 - i
        for dy, val, color in ((h / 2, oct_s[key], ORANGE), (-h / 2, fin_s[key], BLUE)):
            ax.barh(y + dy, val, height=h - 0.04, color=color)
            ax.text(val + 0.4, y + dy, str(val), va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(metrics)), [m[0] for m in reversed(metrics)])
    ax.set_xlim(0, 43)
    ax.axvline(40, color=INK_2, linewidth=1, linestyle=":")
    ax.set_xlabel("Questions out of 40")
    ax.set_title("October baseline vs final pipeline, same 40 questions and model")
    ax.legend(handles=[Patch(color=ORANGE, label="October (vector search only)"),
                       Patch(color=BLUE, label="Final (FlashRank reranking)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _save(fig, "results_oct_vs_final.png")


def main():
    pages = load_pages()
    words_per_page(pages)
    over, n_word, n_final, max_final = chunk_tokens(pages, get_tokenizer())
    print(f"word chunks over limit: {over}/{n_word}; final chunks: {n_final}, max {max_final} tokens")
    results()


if __name__ == "__main__":
    main()
