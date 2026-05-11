
#!/usr/bin/env python3
"""
MSc Thesis: Sagar Dangal (ID: 23056338)

EXPERIMENT 4 — Function Token Insertion (Intervention)  v2
==========================================================

THREE INSERTION STRATEGIES:
  
  Strategy 1: BOUNDARY INSERTION (most natural)
    Insert commas after content words that precede other content words.
    "The cat sat near the old tree" → "The cat, sat, near the old, tree"
    This mimics natural comma usage — pauses between phrases.
    Linguistically plausible, model has seen similar patterns.
  
  Strategy 2: REGULAR INTERVAL INSERTION
    Insert a comma every N tokens regardless of context.
    "The cat sat near" → "The cat, sat near,"
    Less natural but tests pure density effect.
  
  Strategy 3: STRATEGIC INSERTION (at longest gaps)
    Find the longest stretch without any function token in the window
    and insert a comma in the middle of that gap.
    Directly tests: does filling relay chain gaps improve retrieval?
    This is the most theoretically motivated approach.

CONTROL for all three:
  Insert a random content token (e.g., "also", "very") at the same positions.
  If function token insertion helps but content token insertion doesn't,
  the effect is specific to structural anchoring.

HOW TO RUN:
    python intervention_experiment_v2.py
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

os.environ["TORCH_DISABLE_DYNAMO"]        = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TORCHINDUCTOR_DISABLE"]       = "1"
os.environ["TORCH_COMPILE_DISABLE"]       = "1"
torch._dynamo.disable()

PAD_TO = 512


class Config:
    model_name     = "meta-llama/Llama-3.2-3B"       # start with GPT-2, fastest
    num_seeds      = 5
    num_samples    = 100
    max_length     = 512
    dataset_name   = "wikitext"
    dataset_config = "wikitext-2-raw-v1"

    # Focus on the transition zone where relay chain gaps matter most
    token_distances = [10, 20, 30, 40, 50, 60, 70, 80]

    # For regular interval strategy
    insertion_intervals = [10, 20]

    # Function token sets (same as cloze experiment)
    articles     = {"the", "a", "an"}
    prepositions = {"of", "to", "in", "for", "on", "at", "by", "with", "from", "as"}
    punctuation  = {",", ".", ";", ":", "!", "?"}

    @property
    def all_function_tokens(self):
        return self.articles | self.prepositions | self.punctuation

    @property
    def device(self):
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        return "cpu"


class InterventionExperiment:

    def __init__(self, cfg: Config, logger: logging.Logger):
        self.cfg    = cfg
        self.logger = logger

        logger.info(f"Loading model: {cfg.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

        dtype = torch.float16 if cfg.device == "mps" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=dtype
        ).to(cfg.device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Comma token ID for insertion
        self.comma_id = self.tokenizer.encode(",", add_special_tokens=False)[0]

        # A pool of content tokens for control insertion
        self.control_tokens = self.tokenizer.encode(
            "also very much still quite rather indeed", add_special_tokens=False
        )

        logger.info(f"Comma token id: {self.comma_id}")
        logger.info(f"Control token pool: {len(self.control_tokens)} tokens")

    # ── prediction (same as cloze experiment) ────────────────────────

    def _predict(self, input_ids, mask_pos, true_token_id):
        context = input_ids[:mask_pos]
        L = context.shape[0]

        if L >= PAD_TO:
            padded = context[-PAD_TO:].unsqueeze(0).to(self.cfg.device)
        else:
            pad_id  = self.tokenizer.pad_token_id
            padding = torch.full((PAD_TO - L,), pad_id, dtype=torch.long)
            padded  = torch.cat([padding, context], dim=0).unsqueeze(0).to(self.cfg.device)

        with torch.inference_mode():
            logits = self.model(padded).logits[0, -1, :]

        probs      = torch.softmax(logits, dim=-1)
        sorted_ids = torch.argsort(logits, descending=True)

        rank_hits = (sorted_ids == true_token_id).nonzero(as_tuple=True)[0]
        rank      = int(rank_hits[0].item()) + 1 if len(rank_hits) > 0 else 50000
        prob      = float(probs[true_token_id].item())
        top5_hit  = true_token_id in sorted_ids[:5].tolist()

        return rank, prob, top5_hit

    # ── STRATEGY 1: Boundary insertion (natural positions) ───────────

    def _insert_at_boundaries(self, input_ids, tokens, mask_pos, dist, insert_id):
        """
        Insert token after content words that are followed by other content words.
        These are natural pause points where a comma could plausibly appear.
        """
        window_start = max(0, mask_pos - dist)
        fn_set = self.cfg.all_function_tokens

        new_ids  = []
        new_mpos = None
        n_inserted = 0

        for i, tid in enumerate(input_ids.tolist()):
            if i == mask_pos:
                new_mpos = len(new_ids)
            new_ids.append(tid)

            # Insert after this token if:
            #   - it's in the window
            #   - it's a content word (not function token)
            #   - the next token is also a content word
            #   - we haven't just inserted (avoid double insertion)
            if (window_start < i < mask_pos - 1 and
                    i + 1 < len(tokens)):
                bare_this = tokens[i].lstrip("\u0120").lstrip("Ġ").lower()
                bare_next = tokens[i + 1].lstrip("\u0120").lstrip("Ġ").lower()
                if (bare_this not in fn_set and bare_next not in fn_set and
                        len(bare_this) > 2 and n_inserted < dist // 5):
                    new_ids.append(insert_id)
                    n_inserted += 1

        if new_mpos is None or new_mpos < 2 or n_inserted == 0:
            return None

        return {
            "ids": torch.tensor(new_ids, dtype=torch.long),
            "mask_pos": new_mpos,
            "n_inserted": n_inserted,
        }

    # ── STRATEGY 2: Regular interval insertion ───────────────────────

    def _insert_at_interval(self, input_ids, tokens, mask_pos, dist, interval, insert_id):
        """Insert token every `interval` positions in the window."""
        window_start = max(0, mask_pos - dist)

        new_ids  = []
        new_mpos = None
        n_inserted = 0

        for i, tid in enumerate(input_ids.tolist()):
            if (window_start < i < mask_pos and
                    (i - window_start) % interval == 0 and
                    i != mask_pos):
                new_ids.append(insert_id)
                n_inserted += 1

            if i == mask_pos:
                new_mpos = len(new_ids)
            new_ids.append(tid)

        if new_mpos is None or new_mpos < 2 or n_inserted == 0:
            return None

        return {
            "ids": torch.tensor(new_ids, dtype=torch.long),
            "mask_pos": new_mpos,
            "n_inserted": n_inserted,
        }

    # ── STRATEGY 3: Gap-filling insertion (theoretically motivated) ──

    def _insert_at_gaps(self, input_ids, tokens, mask_pos, dist, insert_id):
        """
        Find the longest stretches without function tokens in the window
        and insert a comma in the middle of each gap.
        Directly tests: does filling relay chain gaps help?
        """
        window_start = max(0, mask_pos - dist)
        fn_set = self.cfg.all_function_tokens

        # Find function token positions in window
        fn_positions = []
        for i in range(window_start, mask_pos):
            bare = tokens[i].lstrip("\u0120").lstrip("Ġ").lower()
            if bare in fn_set:
                fn_positions.append(i)

        # Find gaps between consecutive function tokens
        boundaries = [window_start] + fn_positions + [mask_pos]
        gaps = []
        for j in range(len(boundaries) - 1):
            gap_start = boundaries[j]
            gap_end   = boundaries[j + 1]
            gap_size  = gap_end - gap_start
            if gap_size > 5:  # only fill gaps larger than 5 tokens
                midpoint = (gap_start + gap_end) // 2
                gaps.append((gap_size, midpoint))

        # Sort by gap size descending — fill biggest gaps first
        gaps.sort(reverse=True)
        # Insert at up to 3 biggest gaps
        insert_positions = set(pos for _, pos in gaps[:3])

        if not insert_positions:
            return None

        new_ids  = []
        new_mpos = None
        n_inserted = 0

        for i, tid in enumerate(input_ids.tolist()):
            if i in insert_positions:
                new_ids.append(insert_id)
                n_inserted += 1

            if i == mask_pos:
                new_mpos = len(new_ids)
            new_ids.append(tid)

        if new_mpos is None or new_mpos < 2 or n_inserted == 0:
            return None

        return {
            "ids": torch.tensor(new_ids, dtype=torch.long),
            "mask_pos": new_mpos,
            "n_inserted": n_inserted,
        }

    # ── Control: insert random content tokens at same positions ──────

    def _insert_control(self, input_ids, tokens, mask_pos, dist, n_to_insert, rng):
        """Insert random content tokens at random positions in the window."""
        window_start = max(0, mask_pos - dist)

        possible_positions = list(range(window_start + 1, mask_pos))
        if len(possible_positions) < n_to_insert:
            return None

        insert_positions = set(
            rng.choice(possible_positions, size=n_to_insert, replace=False).tolist()
        )
        chosen_ids = rng.choice(self.control_tokens, size=n_to_insert, replace=True).tolist()

        new_ids  = []
        new_mpos = None
        ctrl_idx = 0

        for i, tid in enumerate(input_ids.tolist()):
            if i in insert_positions and ctrl_idx < len(chosen_ids):
                new_ids.append(chosen_ids[ctrl_idx])
                ctrl_idx += 1

            if i == mask_pos:
                new_mpos = len(new_ids)
            new_ids.append(tid)

        if new_mpos is None or new_mpos < 2:
            return None

        return {
            "ids": torch.tensor(new_ids, dtype=torch.long),
            "mask_pos": new_mpos,
            "n_inserted": ctrl_idx,
        }

    # ── main loop ────────────────────────────────────────────────────

    def run(self, texts, seed):
        set_seed(seed)
        rng = np.random.default_rng(seed)
        seed_texts = [texts[i] for i in rng.permutation(len(texts))]

        self.logger.info(f"Intervention — seed={seed}")

        strategies = {
            "boundary":  {},   # strategy 1
            "interval_10": {}, # strategy 2, N=10
            "interval_20": {}, # strategy 2, N=20
            "gap_fill":  {},   # strategy 3
        }
        controls = {s: {} for s in strategies}

        for s in strategies:
            for d in self.cfg.token_distances:
                strategies[s][d] = []
                controls[s][d]   = []

        min_pos = max(self.cfg.token_distances) + 2

        for idx, text in enumerate(seed_texts):
            try:
                enc = self.tokenizer(
                    text, return_tensors="pt",
                    truncation=True, max_length=self.cfg.max_length,
                )
                input_ids = enc["input_ids"][0]
                seq_len   = input_ids.shape[0]

                if seq_len <= min_pos:
                    continue

                tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

                content_pos = [
                    pos for pos in range(min_pos, seq_len - 1)
                    if tokens[pos].lstrip("\u0120").lower()
                    not in self.cfg.all_function_tokens
                    and len(tokens[pos].lstrip("\u0120")) > 2
                ]

                if not content_pos:
                    continue

                mask_pos = int(rng.choice(content_pos))
                true_id  = input_ids[mask_pos].item()

                orig_rank, orig_prob, orig_top5 = self._predict(
                    input_ids, mask_pos, true_id
                )

                for dist in self.cfg.token_distances:

                    # ── Strategy 1: Boundary ──
                    ins = self._insert_at_boundaries(
                        input_ids, tokens, mask_pos, dist, self.comma_id
                    )
                    if ins:
                        r, p, t = self._predict(ins["ids"], ins["mask_pos"], true_id)
                        strategies["boundary"][dist].append({
                            "rank_change": r - orig_rank,
                            "prob_change": p - orig_prob,
                            "top5_change": int(t) - int(orig_top5),
                            "n_inserted":  ins["n_inserted"],
                        })
                        # control
                        ci = self._insert_control(
                            input_ids, tokens, mask_pos, dist,
                            ins["n_inserted"], rng
                        )
                        if ci:
                            cr, cp, ct = self._predict(ci["ids"], ci["mask_pos"], true_id)
                            controls["boundary"][dist].append({
                                "rank_change": cr - orig_rank,
                                "prob_change": cp - orig_prob,
                            })

                    # ── Strategy 2: Interval 10 ──
                    ins = self._insert_at_interval(
                        input_ids, tokens, mask_pos, dist, 10, self.comma_id
                    )
                    if ins:
                        r, p, t = self._predict(ins["ids"], ins["mask_pos"], true_id)
                        strategies["interval_10"][dist].append({
                            "rank_change": r - orig_rank,
                            "prob_change": p - orig_prob,
                            "top5_change": int(t) - int(orig_top5),
                            "n_inserted":  ins["n_inserted"],
                        })
                        ci = self._insert_control(
                            input_ids, tokens, mask_pos, dist,
                            ins["n_inserted"], rng
                        )
                        if ci:
                            cr, cp, ct = self._predict(ci["ids"], ci["mask_pos"], true_id)
                            controls["interval_10"][dist].append({
                                "rank_change": cr - orig_rank,
                                "prob_change": cp - orig_prob,
                            })

                    # ── Strategy 2: Interval 20 ──
                    ins = self._insert_at_interval(
                        input_ids, tokens, mask_pos, dist, 20, self.comma_id
                    )
                    if ins:
                        r, p, t = self._predict(ins["ids"], ins["mask_pos"], true_id)
                        strategies["interval_20"][dist].append({
                            "rank_change": r - orig_rank,
                            "prob_change": p - orig_prob,
                            "top5_change": int(t) - int(orig_top5),
                            "n_inserted":  ins["n_inserted"],
                        })
                        ci = self._insert_control(
                            input_ids, tokens, mask_pos, dist,
                            ins["n_inserted"], rng
                        )
                        if ci:
                            cr, cp, ct = self._predict(ci["ids"], ci["mask_pos"], true_id)
                            controls["interval_20"][dist].append({
                                "rank_change": cr - orig_rank,
                                "prob_change": cp - orig_prob,
                            })

                    # ── Strategy 3: Gap fill ──
                    ins = self._insert_at_gaps(
                        input_ids, tokens, mask_pos, dist, self.comma_id
                    )
                    if ins:
                        r, p, t = self._predict(ins["ids"], ins["mask_pos"], true_id)
                        strategies["gap_fill"][dist].append({
                            "rank_change": r - orig_rank,
                            "prob_change": p - orig_prob,
                            "top5_change": int(t) - int(orig_top5),
                            "n_inserted":  ins["n_inserted"],
                        })
                        ci = self._insert_control(
                            input_ids, tokens, mask_pos, dist,
                            ins["n_inserted"], rng
                        )
                        if ci:
                            cr, cp, ct = self._predict(ci["ids"], ci["mask_pos"], true_id)
                            controls["gap_fill"][dist].append({
                                "rank_change": cr - orig_rank,
                                "prob_change": cp - orig_prob,
                            })

            except Exception as exc:
                self.logger.error(f"Error idx={idx}: {exc}")
                continue

            if idx % 10 == 0:
                pct = idx / len(seed_texts) * 100
                self.logger.info(f"  {idx}/{len(seed_texts)} processed ({pct:.0f}%)")

        # ── Print results ─────────────────────────────────────────────
        self.logger.info("\n")
        self.logger.info("  INTERVENTION RESULTS — Comma Insertion")
        self.logger.info(f"  {'Strategy':<14} {'Dist':>5} │ "
                        f"{'rank_Δ':>9} {'prob_Δ':>11} {'top5_Δ':>8} {'N_ins':>5} │ "
                        f"{'CT rank_Δ':>9} {'CT prob_Δ':>11} │ {'Result':>8}")
        self.logger.info("  " + "─" * 85)

        for strat_name in ["boundary", "gap_fill", "interval_10", "interval_20"]:
            self.logger.info(f"  --- {strat_name} ---")
            for dist in self.cfg.token_distances:
                data = strategies[strat_name][dist]
                cdata = controls[strat_name][dist]

                if len(data) < 3:
                    continue

                fn_rank = np.mean([d["rank_change"] for d in data])
                fn_prob = np.mean([d["prob_change"] for d in data])
                fn_top5 = np.mean([d["top5_change"] for d in data])
                fn_nins = np.mean([d["n_inserted"]  for d in data])

                ct_rank = np.mean([d["rank_change"] for d in cdata]) if cdata else 0
                ct_prob = np.mean([d["prob_change"] for d in cdata]) if cdata else 0

                # Helped = rank went DOWN (better) or prob went UP (better)
                # Specific = function token insertion helped more than control
                helped = fn_rank < 0 or fn_prob > 0
                specific = fn_prob > ct_prob if cdata else False

                if helped and specific:
                    label = "✓✓ HELP"
                elif helped:
                    label = " ✓ help"
                elif fn_rank > 0 and fn_prob < 0:
                    label = " ✗ hurt"
                else:
                    label = " — none"

                self.logger.info(
                    f"  {strat_name:<14} {dist:>5} │ "
                    f"{fn_rank:>+9.1f} {fn_prob:>+11.6f} {fn_top5:>+8.3f} {fn_nins:>5.1f} │ "
                    f"{ct_rank:>+9.1f} {ct_prob:>+11.6f} │ {label:>8}"
                )

        return {"seed": seed, "strategies": strategies, "controls": controls}


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def load_texts(cfg):
    dataset = load_dataset(cfg.dataset_name, cfg.dataset_config)
    texts = []
    for item in dataset["train"]:
        text = item["text"].strip()
        if len(text) > 50:
            texts.append(text)
        if len(texts) >= cfg.num_samples:
            break
    return texts


if __name__ == "__main__":
    cfg = Config()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(f"experiments/intervention_v2_{timestamp}")
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("intervention")
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_dir / "intervention.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info("=" * 70)
    logger.info("MSc Thesis — Experiment 4: Function Token Insertion v2")
    logger.info("Student: Sagar Dangal (ID: 23056338)")
    logger.info("=" * 70)
    logger.info(f"Model:      {cfg.model_name}")
    logger.info(f"Device:     {cfg.device}")
    logger.info(f"Seeds:      {cfg.num_seeds}")
    logger.info(f"Samples:    {cfg.num_samples}")
    logger.info(f"Distances:  {cfg.token_distances}")
    logger.info(f"Strategies: boundary, gap_fill, interval_10, interval_20")

    texts = load_texts(cfg)
    logger.info(f"Loaded {len(texts)} texts\n")

    experiment = InterventionExperiment(cfg, logger)

    all_results = []
    for seed_idx in range(cfg.num_seeds):
        logger.info(f"\n  Seed {seed_idx + 1}/{cfg.num_seeds}")
        result = experiment.run(texts, seed=seed_idx)
        all_results.append(result)

        # Save per-seed
        with open(log_dir / f"seed_{seed_idx}.json", "w") as f:
            json.dump(result, f, default=str, indent=2)

    logger.info("\n" + "=" * 70)
    logger.info("✓ Intervention experiment complete.")
    logger.info(f"Results saved to: {log_dir}")
    logger.info("=" * 70)