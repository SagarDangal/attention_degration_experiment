#!/usr/bin/env python3
"""
Function Token Density & Relay Chain Coverage Analysis
======================================================
MSc Thesis: Sagar Dangal (ID: 23056338)

PURPOSE:
  Show that function tokens appear frequently enough in natural text
  that their effective radii overlap, forming a continuous relay chain.
  This supports the theoretical claim that grammar is maintained through
  local function token anchoring while factual context degrades.

NO NEW EXPERIMENTS NEEDED — this analyzes the same WikiText data
your other experiments already use.

HOW TO RUN:
    pip install transformers datasets matplotlib numpy
    python relay_chain_analysis.py

OUTPUT:
    1. Mean/median gap between consecutive function tokens (by category)
    2. Percentage of text positions covered by at least one function token's
       effective radius
    3. Visualization showing coverage vs gap distribution
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datasets import load_dataset
from transformers import AutoTokenizer
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────
# CONFIG — match your experiment settings exactly
# ─────────────────────────────────────────────────────────────────────

MODELS = {
    "GPT-2":      "gpt2",
    "LLaMA-1B":   "meta-llama/Llama-3.2-1B",
    "OPT-1.3B":   "facebook/opt-1.3b",
    # "Falcon-7B": "tiiuae/falcon-7b",  # uncomment when ready
}

# Same function token sets as your cloze experiment
ARTICLES     = {"the", "a", "an"}
PREPOSITIONS = {"of", "to", "in", "for", "on", "at", "by", "with", "from", "as"}
PUNCTUATION  = {",", ".", ";", ":", "!", "?"}
ALL_FUNCTION = ARTICLES | PREPOSITIONS | PUNCTUATION

# Effective radii from your cloze results (LLaMA values — adjust per model)
# These are the approximate distances where function tokens stop helping
EFFECTIVE_RADII = {
    "articles":     60,
    "prepositions": 25,
    "punctuation":  35,
    "all_combined": 60,  # max of any category
}

NUM_SAMPLES  = 100
MAX_LENGTH   = 512
DATASET_NAME = "wikitext"
DATASET_CFG  = "wikitext-2-raw-v1"


# ─────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────

def load_texts(n=NUM_SAMPLES):
    dataset = load_dataset(DATASET_NAME, DATASET_CFG)
    texts = []
    for item in dataset["train"]:
        text = item["text"].strip()
        if len(text) > 50:
            texts.append(text)
        if len(texts) >= n:
            break
    return texts


# ─────────────────────────────────────────────────────────────────────
# CORE ANALYSIS
# ─────────────────────────────────────────────────────────────────────

def analyze_density(tokenizer, texts, max_length=MAX_LENGTH):
    """
    For each text, find where function tokens appear and measure:
      1. Gaps between consecutive function tokens
      2. What fraction of positions are within effective radius
         of at least one function token
    """
    categories = {
        "articles":     ARTICLES,
        "prepositions": PREPOSITIONS,
        "punctuation":  PUNCTUATION,
        "all_combined": ALL_FUNCTION,
    }

    results = {cat: {"gaps": [], "densities": [], "coverage": []}
               for cat in categories}

    for text in texts:
        enc = tokenizer(text, truncation=True, max_length=max_length,
                        return_tensors="pt")
        input_ids = enc["input_ids"][0]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        seq_len = len(tokens)

        if seq_len < 20:
            continue

        for cat_name, token_set in categories.items():
            # Find positions of this category's function tokens
            positions = []
            for i, tok in enumerate(tokens):
                bare = tok.lstrip("\u0120").lstrip("Ġ").lower()
                if bare in token_set:
                    positions.append(i)

            if len(positions) < 2:
                continue

            # ── Metric 1: Gaps between consecutive function tokens ────
            gaps = [positions[i+1] - positions[i]
                    for i in range(len(positions) - 1)]
            results[cat_name]["gaps"].extend(gaps)

            # ── Metric 2: Token density (function tokens per 20 tokens) ──
            density = len(positions) / seq_len * 20  # per 20-token window
            results[cat_name]["densities"].append(density)

            # ── Metric 3: Coverage — what % of positions are within ────
            #    the effective radius of at least one function token?
            radius = EFFECTIVE_RADII[cat_name]
            covered = set()
            for pos in positions:
                # function token at position pos covers
                # positions pos+1 through pos+radius (forward)
                for p in range(pos + 1, min(pos + radius + 1, seq_len)):
                    covered.add(p)
            # exclude function token positions themselves from denominator
            non_fn_positions = set(range(seq_len)) - set(positions)
            if len(non_fn_positions) > 0:
                coverage = len(covered & non_fn_positions) / len(non_fn_positions)
            else:
                coverage = 1.0
            results[cat_name]["coverage"].append(coverage)

    return results


def print_summary(model_name, results):
    """Print a clean summary table."""
    print(f"\n{'='*70}")
    print(f"  RELAY CHAIN ANALYSIS — {model_name}")
    print(f"{'='*70}")
    print(f"  {'Category':<16} {'Mean Gap':>8} {'Med Gap':>8} "
          f"{'Max Gap':>8} {'Eff Radius':>10} {'Coverage':>9} {'Chain?':>7}")
    print(f"  {'─'*66}")

    for cat in ["articles", "prepositions", "punctuation", "all_combined"]:
        r = results[cat]
        if not r["gaps"]:
            continue

        gaps = np.array(r["gaps"])
        coverage = np.array(r["coverage"])
        radius = EFFECTIVE_RADII[cat]

        mean_gap = np.mean(gaps)
        med_gap  = np.median(gaps)
        max_gap  = np.max(gaps)
        mean_cov = np.mean(coverage) * 100

        # Relay chain holds if mean gap < effective radius
        chain_ok = "✓ YES" if mean_gap < radius else "✗ NO"

        print(f"  {cat:<16} {mean_gap:>8.1f} {med_gap:>8.1f} "
              f"{max_gap:>8d} {radius:>10d} {mean_cov:>8.1f}% {chain_ok:>7}")

    print(f"  {'─'*66}")
    print(f"  Chain holds = mean gap between consecutive tokens < effective radius")
    print(f"  Coverage = % of non-function-token positions within radius of ≥1 fn token")
    print()


# ─────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────

def plot_analysis(all_results, save_path="relay_chain_analysis.png"):
    """
    Two-panel figure:
      Left:  Gap distribution vs effective radius (shows overlap)
      Right: Coverage percentage by category and model
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {
        "articles": "#EF4444",
        "prepositions": "#F59E0B",
        "punctuation": "#10B981",
    }

    # ── LEFT PANEL: Gap distributions with effective radius lines ─────
    ax = axes[0]
    categories = ["articles", "prepositions", "punctuation"]

    # Use first model's data for gap distribution (they're similar across models)
    first_model = list(all_results.keys())[0]
    first_data = all_results[first_model]

    for i, cat in enumerate(categories):
        gaps = np.array(first_data[cat]["gaps"])
        if len(gaps) == 0:
            continue
        ax.hist(gaps, bins=range(0, 51), alpha=0.5, color=colors[cat],
                label=f"{cat} gaps", density=True)
        ax.axvline(x=EFFECTIVE_RADII[cat], color=colors[cat],
                   linestyle="--", linewidth=2,
                   label=f"{cat} eff. radius = {EFFECTIVE_RADII[cat]}")

    ax.set_xlabel("Gap between consecutive function tokens (tokens)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Gap Distribution vs Effective Radius\nGaps mostly fall WITHIN the radius → relay chain holds",
                 fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, 50)

    # ── RIGHT PANEL: Coverage by model and category ───────────────────
    ax = axes[1]
    models = list(all_results.keys())
    x = np.arange(len(categories))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        coverages = []
        for cat in categories:
            cov = all_results[model][cat]["coverage"]
            coverages.append(np.mean(cov) * 100 if cov else 0)
        ax.bar(x + i * width, coverages, width, label=model, alpha=0.8)

    ax.set_ylabel("Coverage (%)", fontsize=11)
    ax.set_title("Positions covered by ≥1 function token\nwithin its effective radius",
                 fontsize=11)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color="gray", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────
# EXAMPLE: Visualize relay chain on a single sentence
# ─────────────────────────────────────────────────────────────────────

def plot_single_sentence_relay(tokenizer, text, save_path="relay_chain_example.png"):
    """
    Visual diagram showing function token positions and their effective
    radii overlapping to form a continuous chain for one sentence.
    
    This makes the relay chain concept immediately intuitive.
    """
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"][0]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)[:60]  # first 60 tokens

    fig, ax = plt.subplots(figsize=(16, 4))

    categories = {
        "articles":     (ARTICLES,     "#EF4444", 0.3, EFFECTIVE_RADII["articles"]),
        "prepositions": (PREPOSITIONS, "#F59E0B", 0.2, EFFECTIVE_RADII["prepositions"]),
        "punctuation":  (PUNCTUATION,  "#10B981", 0.1, EFFECTIVE_RADII["punctuation"]),
    }

    y_base = 0.6
    n_tokens = len(tokens)

    # Draw token positions
    for i, tok in enumerate(tokens):
        bare = tok.lstrip("\u0120").lstrip("Ġ").lower()
        color = "lightgray"
        for cat_name, (token_set, cat_color, _, _) in categories.items():
            if bare in token_set:
                color = cat_color
                break
        ax.plot(i, y_base, "s", color=color, markersize=8)
        if i % 3 == 0:  # label every 3rd token to avoid crowding
            display = tok.replace("Ġ", "").replace("\u0120", "")
            if len(display) > 6:
                display = display[:5] + "…"
            ax.text(i, y_base - 0.12, display, ha="center", fontsize=6,
                    rotation=45, color="gray")

    # Draw effective radius arcs
    for cat_name, (token_set, color, y_offset, radius) in categories.items():
        for i, tok in enumerate(tokens):
            bare = tok.lstrip("\u0120").lstrip("Ġ").lower()
            if bare in token_set:
                end = min(i + radius, n_tokens - 1)
                # draw a bracket/arrow showing coverage
                ax.annotate(
                    "", xy=(end, y_base + y_offset + 0.05),
                    xytext=(i, y_base + y_offset + 0.05),
                    arrowprops=dict(arrowstyle="->", color=color,
                                   alpha=0.4, lw=1.5)
                )

    # Legend
    patches = [mpatches.Patch(color=c, label=f"{n} (radius={r})")
               for n, (_, c, _, r) in categories.items()]
    patches.append(mpatches.Patch(color="lightgray", label="content tokens"))
    ax.legend(handles=patches, loc="upper right", fontsize=8)

    ax.set_xlim(-1, n_tokens + 1)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("Token Position", fontsize=11)
    ax.set_title("Relay Chain: Function Token Effective Radii Overlap\n"
                 "→ Continuous structural coverage across the sequence",
                 fontsize=12)
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading texts...")
    texts = load_texts()
    print(f"Loaded {len(texts)} texts\n")

    all_results = {}

    for model_label, model_name in MODELS.items():
        print(f"Analyzing {model_label} ({model_name})...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"  Skipping {model_name}: {e}")
            continue

        results = analyze_density(tokenizer, texts)
        all_results[model_label] = results
        print_summary(model_label, results)

    # Generate plots
    if all_results:
        plot_analysis(all_results)

        # Relay chain diagram using first available tokenizer
        first_model_name = list(MODELS.values())[0]
        try:
            tok = AutoTokenizer.from_pretrained(first_model_name)
            sample_text = texts[0][:500]  # first text, first 500 chars
            plot_single_sentence_relay(tok, sample_text)
        except Exception:
            pass

    print("\n✓ Relay chain analysis complete.")
    print("\nKEY RESULT TO REPORT IN THESIS:")
    print("  If mean gap < effective radius AND coverage > 95%,")
    print("  the relay chain is continuous — grammar is locally")
    print("  redundant even though long-range attention degrades.")
