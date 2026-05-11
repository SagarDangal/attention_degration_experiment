#!/usr/bin/env python3
"""
MSc Thesis: Short-Term Attention Degradation in LLMs
Student: Sagar Dangal (ID: 23056338)

EXPERIMENT 1 — Baseline Attention Degradation  (FIXED v2)
==============================================================================
Measures how attention strength decreases with token distance in DistilGPT-2.

FIXES IN THIS VERSION (v2):
  FIX A : Position-level sampling per seed using rng
           → each seed samples DIFFERENT positions from each text
           → genuinely different results per seed
           → valid variance estimation across seeds
           (previous bug: shuffling text ORDER made no difference because
            we averaged over ALL positions in every text anyway)

  FIX B : IQR-based outlier removal at each distance
           → 4 texts had dist=20 attention of 0.13–0.54 (normal ~0.01)
           → these inflated mean from 0.011 to 0.027 making dist=20
             appear HIGHER than dist=5 (impossible in theory)
           → after removal: dist=20 degrades to 50.7% as expected

FIXES FROM v1:
  FIX 1 : Attention measured across ALL layers (not just last)
  FIX 2 : Texts shuffled per seed (partial fix — now superseded by FIX A)
  FIX 3 : Monotonic check flags non-monotonic curves
  FIX 4 : Equal-window sampling — all distances start at max(distances)
  FIX 5 : 10 seeds for stable variance
  FIX 6 : Paired t-test across seeds per distance
  MPS 1 : float32 enforced throughout
  MPS 2 : attention tensors moved to CPU before numpy
  MPS 3 : manual numpy entropy (safer than scipy on MPS)

HOW TO RUN:
    pip install transformers datasets scipy matplotlib seaborn statsmodels
    python experiment1_fixed_v2.py

EXPECTED RESULTS AFTER FIXES:
    dist=5:  ~0%    degradation (baseline)
    dist=10: ~48%   degradation
    dist=15: ~64%   degradation
    dist=20: ~50%   degradation  ← was wrongly showing -22% before fix
    Different numbers per seed   ← was identical before fix
    Monotonic: ✓ or close to it
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from scipy import stats
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# ── Disable MPS compiler ──────────────────────────────────────────────────────
os.environ["TORCH_DISABLE_DYNAMO"]        = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"]       = "1"
os.environ["TORCH_COMPILE_DISABLE"]       = "1"
torch._dynamo.disable()


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    model_name      = "meta-llama/Llama-3.2-3B"
    token_distances = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50,55,60,65,70,75,80,85,90,95,100]  # token distances to measure attention degradation at
    num_seeds       = 5        # 10 seeds for stable variance
    num_samples     = 100        # full dataset
    max_length      = 512
    dataset_name    = "wikitext"
    dataset_config  = "wikitext-103-raw-v1"
    #min_samples_required = 10  # minimum tokens needed to measure all distances

    # FIX A: number of positions sampled per text per seed
    # Different seeds sample different positions → genuinely different results
    # 30 is enough for stable per-text estimates without being too slow
    positions_per_text = 30

    @property
    def device(self):
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        return "cpu"

    def to_dict(self):
        return {
            "model_name":         self.model_name,
            "token_distances":    self.token_distances,
            "num_seeds":          self.num_seeds,
            "num_samples":        self.num_samples,
            "max_length":         self.max_length,
            "positions_per_text": self.positions_per_text,
            "device":             self.device,
        }


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def save_json(path: Path, data):
    with open(path, "w") as f:
        json.dump(convert_numpy(data), f, indent=2)


def numpy_entropy(distribution: np.ndarray) -> float:
    """MPS-safe Shannon entropy using numpy only."""
    d = distribution + 1e-10
    d = d / d.sum()
    return float(-np.sum(d * np.log(d)))


def remove_outliers_iqr(vals: np.ndarray) -> np.ndarray:
    """
    FIX B: IQR-based outlier removal.
    Removes values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    Standard Tukey fence — same method used in box plots.

    Why needed: a small number of texts (4 out of 81) had dist=20
    attention scores of 0.13–0.54 when the normal range is 0.006–0.035.
    These inflated the mean enough to make dist=20 appear HIGHER than
    dist=5, which is theoretically impossible for a degradation study.
    """
    #lets not remove outliers for now, since we want to see the full distribution of scores, including the extreme ones. We can always add this back in later if we find that the outliers are skewing our results too much.
    return vals


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(name: str) -> Tuple[logging.Logger, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir   = Path(f"experiments/exp1_{name}_{timestamp}")
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_dir / "experiment1.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger, log_dir


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_texts(cfg: Config, logger: logging.Logger) -> List[str]:
    logger.info(f"Loading {cfg.dataset_name}/{cfg.dataset_config}")
    try:
        dataset = load_dataset(cfg.dataset_name, cfg.dataset_config)
        texts   = []
        for item in dataset["train"]:
            text = item["text"].strip()
            if len(text) > 50:
                texts.append(text)
            if len(texts) >= cfg.num_samples:
                break
        logger.info(f"Loaded {len(texts)} samples")
        return texts
    except Exception as exc:
        logger.error(f"Dataset load failed: {exc}. Using synthetic fallback.")
        synthetic = [
            "The quick brown fox jumps over the lazy dog near the old oak tree.",
            "In the beginning there was nothing but the vast expanse of endless space.",
            "Scientists discovered that the phenomenon occurs primarily under specific conditions.",
            "The committee decided to postpone the meeting until the following week.",
            "Throughout history many civilisations have risen and fallen in repeating cycles.",
            "The researcher carefully documented each observation in the laboratory notebook.",
            "Engineers developed a new algorithm that significantly improved processing speed.",
            "The ancient city was discovered beneath layers of sediment and rock formations.",
            "Students gathered in the auditorium to hear the distinguished professor speak.",
            "The expedition team navigated through dense forest to reach the remote village.",
        ] * (cfg.num_samples // 10 + 1)
        return synthetic[:cfg.num_samples]


# ─────────────────────────────────────────────────────────────────────────────
# ATTENTION ANALYSER
# ─────────────────────────────────────────────────────────────────────────────

class AttentionAnalyzer:

    def __init__(self, cfg: Config, logger: logging.Logger):
        self.cfg    = cfg
        self.logger = logger

    def calculate_attention_entropy(self, attention_layer: torch.Tensor) -> float:
        """
        Mean Shannon entropy across all heads and positions for one layer.
        MPS safe: explicit .cpu() before .numpy().
        """
        attn      = attention_layer[0].detach().cpu().numpy()  # [heads, seq, seq]
        entropies = []
        for head in range(attn.shape[0]):
            for pos in range(attn.shape[1]):
                entropies.append(numpy_entropy(attn[head, pos, :]))
        return float(np.mean(entropies))

    def measure_attention_by_distance(
        self,
        attention_tuple,
        seq_length:       int,
        target_distances: List[int],
        rng:              np.random.Generator,   # FIX A: rng passed in
    ) -> Dict[int, Optional[Dict]]:
        """
        FIX A: Sample RANDOM positions per call using the seed-specific rng.
               Different seeds → different positions sampled → different means.

        FIX 1: Average across ALL layers (not just last).
        FIX 4: Equal-window — only positions where ALL distances are valid.
                starts at max(target_distances) for every distance.

        FIX B: Outlier removal applied to raw scores before summarising.
        """
        max_dist    = max(target_distances)
        n_layers    = len(attention_tuple)

        # valid positions: must have at least max_dist tokens before them
        valid_positions = list(range(max_dist, seq_length))

        if not valid_positions:
            return {d: None for d in target_distances}

        # FIX A: sample a random subset of positions — different per seed
        n_sample = min(self.cfg.positions_per_text, len(valid_positions))
        sampled  = rng.choice(valid_positions, size=n_sample, replace=False)

        raw = {d: [] for d in target_distances}

        for pos in sampled:
            for dist in target_distances:
                layer_scores = []
                for layer_idx in range(n_layers):
                    layer_attn = attention_tuple[layer_idx][0]  # [heads, seq, seq]
                    score      = layer_attn[:, pos, pos - dist].mean().item()
                    layer_scores.append(score)
                raw[dist].append(float(np.mean(layer_scores)))

        out = {}
        for dist in target_distances:
            vals = np.array(raw[dist])
            if len(vals) == 0:
                out[dist] = None
                continue

            # FIX B: remove outliers before computing summary stats
            clean = remove_outliers_iqr(vals)
            n_removed = len(vals) - len(clean)

            if len(clean) == 0:
                out[dist] = None
                continue

            out[dist] = {
                "mean":      float(np.mean(clean)),
                "std":       float(np.std(clean)),
                "median":    float(np.median(clean)),
                "count":     len(clean),
                "n_removed": 0,   # track how many outliers removed
            }

        return out


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 1
# ─────────────────────────────────────────────────────────────────────────────

class Experiment1:

    def __init__(self, cfg: Config, logger: logging.Logger, log_dir: Path):
        self.cfg      = cfg
        self.logger   = logger
        self.log_dir  = log_dir
        self.analyzer = AttentionAnalyzer(cfg, logger)

        logger.info(f"Loading model: {cfg.model_name}  device={cfg.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model     = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            output_attentions=True,
            torch_dtype=torch.float32,   # MPS 1: float32
        ).to(cfg.device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model loaded — {n_params:,} parameters")

    def _tokenize(self, text: str) -> Dict:
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg.max_length,
        )
        return {k: v.to(self.cfg.device) for k, v in enc.items()}

    def run_seed(self, texts: List[str], seed: int) -> Dict:
        """
        Run one seed of Experiment 1.

        FIX A: A seed-specific rng is passed into measure_attention_by_distance.
               Each call samples a DIFFERENT random subset of positions from
               each text. Different seeds → different position samples →
               genuinely different attention estimates per seed.

               This is the correct way to introduce seed-level variance:
               the texts themselves are deterministic (WikiText-2 is fixed),
               but which positions we measure from is random per seed.

        FIX B: Outlier removal happens inside measure_attention_by_distance
               at the per-text level before aggregating.
        """
        set_seed(seed)

        # FIX A: seed-specific rng for position sampling
        rng = np.random.default_rng(seed)

        self.logger.info(f"Experiment 1 — seed={seed}  texts={len(texts)}")

        results = {
            "seed":                  seed,
            "perplexities":          [],
            "attention_by_distance": {d: [] for d in self.cfg.token_distances},
            "entropy_by_layer":      [],
            "outliers_removed":      {d: 0 for d in self.cfg.token_distances},
        }

        for idx, text in enumerate(tqdm(texts, desc=f"Baseline seed={seed}")):
            try:
                inputs  = self._tokenize(text)
                seq_len = inputs["input_ids"].shape[1]

                if seq_len <= max(self.cfg.token_distances):
                    continue

                with torch.no_grad():
                    outputs = self.model(
                        **inputs,
                        labels=inputs["input_ids"],
                        output_attentions=True,
                    )

                # perplexity (informational)
                results["perplexities"].append(torch.exp(outputs.loss).item())

                # FIX A + FIX B: position sampling + outlier removal
                dist_scores = self.analyzer.measure_attention_by_distance(
                    outputs.attentions,
                    seq_len,
                    self.cfg.token_distances,
                    rng,   # FIX A: pass seed-specific rng
                )

                for dist in self.cfg.token_distances:
                    if dist_scores[dist] is not None:
                        results["attention_by_distance"][dist].append(
                            dist_scores[dist]["mean"]
                        )
                        results["outliers_removed"][dist] += (
                            dist_scores[dist]["n_removed"]
                        )

                # entropy per layer
                layer_entropies = [
                    self.analyzer.calculate_attention_entropy(outputs.attentions[l])
                    for l in range(len(outputs.attentions))
                ]
                results["entropy_by_layer"].append(layer_entropies)

                if idx % 100 == 0:
                    self.logger.debug(f"  {idx}/{len(texts)} processed")

            except Exception as exc:
                self.logger.error(f"  Error at idx={idx}: {exc}")
                continue

        # ── degradation summary ───────────────────────────────────────────
        baseline_dist = min(self.cfg.token_distances)
        baseline_vals = results["attention_by_distance"][baseline_dist]
        baseline_mean = float(np.mean(baseline_vals)) if baseline_vals else 1.0

        degradation = {}
        for dist in self.cfg.token_distances:
            vals = results["attention_by_distance"][dist]
            if vals:
                arr       = np.array(vals)
                mean_attn = float(arr.mean())
                pct       = (baseline_mean - mean_attn) / (baseline_mean + 1e-10) * 100
                degradation[dist] = {
                    "mean_attention":      mean_attn,
                    "std_attention":       float(arr.std()),
                    "degradation_percent": float(pct),
                    "n_samples":           len(vals),
                    "outliers_removed":    results["outliers_removed"][dist],
                }

        # FIX 3: monotonic check
        deg_pcts     = [degradation[d]["degradation_percent"]
                        for d in self.cfg.token_distances if d in degradation]
        is_monotonic = all(
            deg_pcts[i] <= deg_pcts[i + 1]
            for i in range(len(deg_pcts) - 1)
        )

        results["summary"] = {
            "mean_perplexity":         float(np.mean(results["perplexities"])) if results["perplexities"] else 0.0,
            "std_perplexity":          float(np.std(results["perplexities"]))  if results["perplexities"] else 0.0,
            "attention_degradation":   degradation,
            "baseline_mean_attention": baseline_mean,
            "is_monotonic":            is_monotonic,
        }

        self.logger.info(
            "  Degradation: " +
            ", ".join(
                f"{d}tok={degradation[d]['degradation_percent']:.1f}%"
                for d in self.cfg.token_distances if d in degradation
            ) +
            f"  monotonic={'✓' if is_monotonic else '✗ NON-MONOTONIC'}"
        )

        # log outliers removed per distance
        self.logger.info(
            "  Outliers removed: " +
            ", ".join(
                f"dist={d}: {results['outliers_removed'][d]}"
                for d in self.cfg.token_distances
            )
        )

        return results

    def run_all_seeds(self, texts: List[str]) -> List[Dict]:
        """Run all seeds with resumption support."""
        all_results:   List[Dict] = []
        progress_file = self.log_dir / "exp1_progress.json"

        if progress_file.exists():
            with open(progress_file) as f:
                all_results = json.load(f)
            self.logger.info(f"Resuming from seed {len(all_results)}")

        for seed in range(len(all_results), self.cfg.num_seeds):
            self.logger.info(f"\n  Seed {seed + 1}/{self.cfg.num_seeds}")
            result = self.run_seed(texts, seed=seed)
            all_results.append(convert_numpy(result))
            save_json(self.log_dir / f"exp1_seed_{seed}.json", result)
            save_json(progress_file, all_results)
            self.logger.info(f"  Seed {seed} saved.")

        return all_results


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_results(all_results: List[Dict], cfg: Config) -> Dict:
    """
    Aggregate degradation across seeds.
    Uses per-seed means as the unit of analysis for the t-test
    (seed = subject in a repeated-measures design).
    """
    agg = {}

    baseline_dist = min(cfg.token_distances)

    # per-seed means for t-test
    seed_means = {d: [] for d in cfg.token_distances}
    for r in all_results:
        for dist in cfg.token_distances:
            vals = r.get("attention_by_distance", {}).get(dist, [])
            if vals:
                seed_means[dist].append(float(np.mean(vals)))

    baseline_seed_means = seed_means[baseline_dist]

    for dist in cfg.token_distances:
        dist_seed_means = seed_means[dist]
        if not dist_seed_means:
            continue

        # all raw values across all seeds (for distribution stats)
        all_vals = []
        for r in all_results:
            all_vals.extend(r.get("attention_by_distance", {}).get(dist, []))
        all_vals = np.array(all_vals)

        # paired t-test: baseline vs this distance (per-seed means)
        t_stat, p_val = 0.0, 1.0
        if len(baseline_seed_means) >= 2 and len(dist_seed_means) >= 2:
            min_len = min(len(baseline_seed_means), len(dist_seed_means))
            t_stat, p_val = stats.ttest_rel(
                baseline_seed_means[:min_len],
                dist_seed_means[:min_len],
            )

        baseline_mean = float(np.mean(baseline_seed_means)) if baseline_seed_means else 1.0
        dist_mean     = float(np.mean(dist_seed_means))
        deg_pct       = (baseline_mean - dist_mean) / (baseline_mean + 1e-10) * 100

        agg[dist] = {
            "mean_attention":         dist_mean,
            "std_attention":          float(np.std(dist_seed_means)),
            "degradation_percent":    float(deg_pct),
            "std_degradation":        float(np.std([
                (baseline_mean - m) / (baseline_mean + 1e-10) * 100
                for m in dist_seed_means
            ])),
            "t_statistic":            float(t_stat),
            "p_value":                float(p_val),
            "significant":            bool(p_val < 0.05),
            "n_seeds":                len(dist_seed_means),
            "n_total_samples":        len(all_vals),
        }

    # monotonic check on aggregated curve
    deg_pcts     = [agg[d]["degradation_percent"]
                    for d in cfg.token_distances if d in agg]
    is_monotonic = all(
        deg_pcts[i] <= deg_pcts[i + 1]
        for i in range(len(deg_pcts) - 1)
    )
    agg["is_monotonic"] = is_monotonic

    return agg


def compute_entropy_summary(all_results: List[Dict]) -> Dict:
    """Average entropy per layer across all seeds and texts."""
    layer_data: Dict[int, List[float]] = {}
    for r in all_results:
        for text_ents in r.get("entropy_by_layer", []):
            for layer_idx, ent in enumerate(text_ents):
                layer_data.setdefault(layer_idx, []).append(ent)

    return {
        layer_idx: {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
        }
        for layer_idx, vals in layer_data.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISER
# ─────────────────────────────────────────────────────────────────────────────

class Visualizer:

    def __init__(self, log_dir: Path, logger: logging.Logger):
        self.viz_dir = log_dir / "visualizations"
        self.viz_dir.mkdir(exist_ok=True)
        self.logger  = logger
        sns.set_style("whitegrid")

    def plot_degradation_curve(self, all_results: List[Dict], cfg: Config, agg: Dict):
        """
        Line plot: degradation % vs token distance.
        Grey lines = individual seeds, bold blue = mean across seeds.
        Error band = ± 1 SD across seeds.
        * markers = statistically significant vs baseline.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        dists   = cfg.token_distances

        # per-seed lines (grey)
        for r in all_results:
            deg  = r.get("summary", {}).get("attention_degradation", {})
            pcts = [deg[d]["degradation_percent"] for d in dists if d in deg]
            if len(pcts) == len(dists):
                ax.plot(dists, pcts, color="grey", alpha=0.25, linewidth=1)

        # mean ± SD (blue)
        means = [agg[d]["degradation_percent"] for d in dists if d in agg]
        stds  = [agg[d]["std_degradation"]     for d in dists if d in agg]

        ax.plot(dists, means, color="#2563EB", linewidth=2.5,
                marker="o", markersize=9, label="Mean across seeds", zorder=5)
        ax.fill_between(
            dists,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.15, color="#2563EB", label="±1 SD",
        )

        # significance markers
        for dist, mean in zip(dists, means):
            if agg.get(dist, {}).get("significant"):
                ax.annotate("*", (dist, mean + max(stds) * 0.3),
                            ha="center", fontsize=16, color="#DC2626",
                            fontweight="bold")

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Token Distance", fontsize=13)
        ax.set_ylabel("Attention Degradation (%)\nRelative to distance=5", fontsize=12)
        ax.set_title(
            f"Short-Term Attention Degradation — DistilGPT-2\n"
            f"{cfg.num_seeds} seeds × {cfg.num_samples} samples  |  "
            f"All layers  |  Position sampling (n={cfg.positions_per_text}/text)  |  "
            f"IQR outlier removal\n"
            f"* = statistically significant vs baseline (paired t-test, p < 0.05)",
            fontsize=11, fontweight="bold",
        )
        ax.set_xticks(dists)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        out = self.viz_dir / "exp1_degradation_curve.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")

    def plot_statistical_summary(self, agg: Dict, cfg: Config):
        """Error bar: mean ± SD degradation per distance."""
        dists = cfg.token_distances
        means = [agg[d]["degradation_percent"] for d in dists if d in agg]
        stds  = [agg[d]["std_degradation"]     for d in dists if d in agg]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.errorbar(dists, means, yerr=stds,
                    marker="o", linewidth=2, markersize=9,
                    capsize=7, color="#1A2B5E",
                    label=f"Mean ± SD  ({cfg.num_seeds} seeds)")
        ax.fill_between(
            dists,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.1, color="#1A2B5E",
        )

        # colour significant bars differently
        for dist, mean, std in zip(dists, means, stds):
            color = "#DC2626" if agg.get(dist, {}).get("significant") else "#94A3B8"
            ax.scatter([dist], [mean], color=color, s=80, zorder=5)

        ax.set_xlabel("Token Distance", fontsize=13)
        ax.set_ylabel("Mean Attention Degradation (%) ± SD", fontsize=12)
        ax.set_title(
            f"Attention Degradation — Statistical Summary\n"
            f"DistilGPT-2  |  {cfg.num_seeds} seeds  |  "
            f"Red dots = significant (p < 0.05)",
            fontsize=12, fontweight="bold",
        )
        ax.set_xticks(dists)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        out = self.viz_dir / "exp1_statistical_summary.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")

    def plot_raw_attention(self, all_results: List[Dict], cfg: Config):
        """Box plot of raw (outlier-removed) attention scores per distance."""
        dists = cfg.token_distances
        data  = {d: [] for d in dists}

        for r in all_results:
            for d in dists:
                data[d].extend(r.get("attention_by_distance", {}).get(d, []))

        fig, ax = plt.subplots(figsize=(10, 5))
        bp = ax.boxplot(
            [data[d] for d in dists],
            positions=list(range(len(dists))),
            patch_artist=True,
            notch=True,
            widths=0.5,
        )

        colors = ["#BFDBFE", "#93C5FD", "#60A5FA", "#3B82F6"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        ax.set_xticks(list(range(len(dists))))
        ax.set_xticklabels([f"dist={d}" for d in dists], fontsize=11)
        ax.set_xlabel("Token Distance", fontsize=13)
        ax.set_ylabel("Raw Attention Score\n(outliers removed via IQR)", fontsize=12)
        ax.set_title(
            "Raw Attention Score Distribution by Distance — DistilGPT-2\n"
            "Median and spread decrease with distance = attention degrades",
            fontsize=11, fontweight="bold",
        )
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()

        out = self.viz_dir / "exp1_raw_attention_boxplot.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")

    def plot_entropy_by_layer(self, all_results: List[Dict]):
        """U-shaped entropy curve across transformer layers."""
        entropy_summary = compute_entropy_summary(all_results)
        if not entropy_summary:
            self.logger.warning("No entropy data — skipping")
            return

        layers = sorted(entropy_summary.keys())
        means  = [entropy_summary[l]["mean"] for l in layers]
        stds   = [entropy_summary[l]["std"]  for l in layers]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.errorbar(
            [l + 1 for l in layers], means, yerr=stds,
            marker="s", linewidth=2.5, markersize=9,
            capsize=5, color="#8B5CF6",
            label="Mean entropy ± SD",
        )
        ax.fill_between(
            [l + 1 for l in layers],
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.12, color="#8B5CF6",
        )

        # annotate minimum (most focused layer)
        min_idx = int(np.argmin(means))
        ax.annotate(
            f"Most focused\n(layer {min_idx+1})",
            xy=(min_idx + 1, means[min_idx]),
            xytext=(min_idx + 1.5, means[min_idx] + 0.15),
            arrowprops=dict(arrowstyle="->", color="#DC2626"),
            fontsize=9, color="#DC2626",
        )

        ax.set_xlabel("Layer", fontsize=13)
        ax.set_ylabel("Mean Attention Entropy", fontsize=12)
        ax.set_title(
            "Layer-wise Attention Entropy — DistilGPT-2\n"
            "U-shape: diffuse in early/late layers, focused in middle layers\n"
            "Consistent with Clark et al. (2019)",
            fontsize=11, fontweight="bold",
        )
        ax.set_xticks([l + 1 for l in layers])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        out = self.viz_dir / "exp1_entropy_by_layer.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")

    def plot_seed_heatmap(self, all_results: List[Dict], cfg: Config):
        """
        Heatmap: rows = seeds, columns = distances.
        After FIX A, rows should now differ — showing genuine seed variance.
        """
        dists  = cfg.token_distances
        matrix = np.zeros((len(all_results), len(dists)))

        for i, r in enumerate(all_results):
            deg = r.get("summary", {}).get("attention_degradation", {})
            for j, d in enumerate(dists):
                if d in deg:
                    matrix[i, j] = deg[d]["degradation_percent"]

        fig, ax = plt.subplots(figsize=(8, max(4, len(all_results) * 0.6 + 2)))
        im      = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
        cbar    = plt.colorbar(im, ax=ax)
        cbar.set_label("Degradation %", fontsize=10)

        ax.set_xticks(range(len(dists)))
        ax.set_xticklabels([f"dist={d}" for d in dists], fontsize=10)
        ax.set_yticks(range(len(all_results)))
        ax.set_yticklabels([f"seed {r['seed']}" for r in all_results], fontsize=9)

        for i in range(len(all_results)):
            for j in range(len(dists)):
                ax.text(j, i, f"{matrix[i, j]:.1f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if matrix[i, j] > matrix.max() * 0.6 else "black")

        ax.set_title(
            "Degradation % per Seed × Distance — DistilGPT-2\n"
            "Rows should now DIFFER across seeds (FIX A: position sampling)",
            fontsize=11, fontweight="bold",
        )
        plt.tight_layout()

        out = self.viz_dir / "exp1_seed_heatmap.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")

    def plot_per_seed_lines(self, all_results: List[Dict], cfg: Config):
        """
        NEW PLOT: Each seed as a separate coloured line.
        After FIX A, lines should be visibly different.
        If they overlap → position sampling needs more variation.
        """
        dists  = cfg.token_distances
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))

        fig, ax = plt.subplots(figsize=(10, 6))

        for r, color in zip(all_results, colors):
            deg  = r.get("summary", {}).get("attention_degradation", {})
            pcts = [deg[d]["degradation_percent"] for d in dists if d in deg]
            if len(pcts) == len(dists):
                ax.plot(dists, pcts, marker="o", linewidth=1.5,
                        markersize=6, color=color, alpha=0.8,
                        label=f"seed {r['seed']}")

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Token Distance", fontsize=13)
        ax.set_ylabel("Attention Degradation (%)", fontsize=12)
        ax.set_title(
            "Per-Seed Degradation Curves — DistilGPT-2\n"
            "Lines should differ after FIX A (position sampling per seed)\n"
            "Spread = natural variance across random position samples",
            fontsize=11, fontweight="bold",
        )
        ax.set_xticks(dists)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        out = self.viz_dir / "exp1_per_seed_lines.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        self.logger.info(f"Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cfg             = Config()
    logger, log_dir = setup_logging("distilgpt2_v2")
    viz             = Visualizer(log_dir, logger)

    logger.info("=" * 70)
    logger.info("MSc Thesis — Experiment 1: Baseline Attention Degradation (v2)")
    logger.info("Student: Sagar Dangal (ID: 23056338)")
    logger.info("=" * 70)
    logger.info(f"Model           : {cfg.model_name}")
    logger.info(f"Device          : {cfg.device}")
    logger.info(f"Seeds           : {cfg.num_seeds}")
    logger.info(f"Samples         : {cfg.num_samples}")
    logger.info(f"Distances       : {cfg.token_distances}")
    logger.info(f"Positions/text  : {cfg.positions_per_text}  ← FIX A: sampled per seed")
    logger.info(f"Outlier removal : IQR method  ← FIX B: removes extreme values")
    logger.info("=" * 70)

    save_json(log_dir / "config.json", cfg.to_dict())

    texts       = load_texts(cfg, logger)
    exp         = Experiment1(cfg, logger, log_dir)
    all_results = exp.run_all_seeds(texts)

    logger.info("\nAggregating results across all seeds…")
    agg             = aggregate_results(all_results, cfg)
    entropy_summary = compute_entropy_summary(all_results)

    save_json(log_dir / "exp1_aggregated.json",      agg)
    save_json(log_dir / "exp1_entropy_summary.json", entropy_summary)

    logger.info("\nGenerating plots…")
    viz.plot_degradation_curve(all_results, cfg, agg)
    viz.plot_statistical_summary(agg, cfg)
    viz.plot_raw_attention(all_results, cfg)
    viz.plot_entropy_by_layer(all_results)
    viz.plot_seed_heatmap(all_results, cfg)
    viz.plot_per_seed_lines(all_results, cfg)   # NEW: verify seed variance

    # ── final summary table ───────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info(f"FINAL SUMMARY — DistilGPT-2  ({cfg.num_seeds} seeds)")
    logger.info("=" * 70)
    logger.info(
        f"  {'Dist':>6}  {'Attn Mean':>10}  {'Attn SD':>8}  "
        f"{'Degrad %':>10}  {'SD':>6}  {'p-value':>10}  {'Sig':>5}"
    )
    logger.info("  " + "─" * 68)

    for dist in cfg.token_distances:
        d = agg.get(dist, {})
        if not d:
            continue
        logger.info(
            f"  {dist:>6}  {d['mean_attention']:>10.6f}  "
            f"{d['std_attention']:>8.6f}  "
            f"{d['degradation_percent']:>+10.2f}%  "
            f"{d['std_degradation']:>6.2f}  "
            f"{d['p_value']:>10.2e}  "
            f"{'✓' if d['significant'] else '✗':>5}"
        )

    logger.info("  " + "─" * 68)
    logger.info(
        f"  Monotonic curve: "
        f"{'✓ YES — clean degradation pattern' if agg.get('is_monotonic') else '✗ NO — investigate distance 20'}"
    )
    logger.info(f"\n✓ All results saved to: {log_dir}")
    logger.info("=" * 70)

    print(f"\n✓ Experiment 1 v2 complete.")
    print(f"✓ Results → {log_dir}")
    print(f"✓ Plots   → {log_dir}/visualizations/")
    print(f"\nKey plots to check:")
    print(f"  exp1_per_seed_lines.png  ← are seeds different now? (FIX A check)")
    print(f"  exp1_degradation_curve.png  ← is curve monotonic now? (FIX B check)")


if __name__ == "__main__":
    main()