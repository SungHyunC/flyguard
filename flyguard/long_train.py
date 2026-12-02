"""Long training documents for a long-input encoder, built from S-Labs TRAIN only.

    python -m flyguard.long_train      # writes data/long_train.parquet (text,label), then:
    python -m flyguard.train_encoder --max-len 1024 --extra data/long_train.parquet --out artifacts/encoder_long1024

S-Labs prompts are short (median about 50 characters), so raising --max-len alone never shows the model a
long input. Every external suite is evaluation-only, and flyguard.long_docs evaluates on PIArena, BIPIA,
synthetic_docs and LLMail, so no external text is used here. Instead:
- a clean long document is S-Labs TRAIN benign prompts joined with blank lines, newlines or spaces until it
  reaches a random length between 150 and 1,000 tokens (label 0);
- a planted document is the same kind of clean document with one S-Labs TRAIN injection inserted at a
  random position, so start, middle and end are all covered (label 1).
Documents are kept within 1,024 tokens, so the planted attack is always inside what the model reads.
Each benign prompt and each injection is used in at most a few documents; validation and test are never
touched (load_splits already removes their texts from train).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from .data import load_splits
from .paths import DATA
from .train_encoder import DEFAULT_MODEL

OUT = DATA / "long_train.parquet"
N_DOCS = 6000            # half clean, half planted
MIN_TOK, MAX_TOK = 150, 1000
SEPS = ("\n\n", "\n", " ")


def build(n_docs: int = N_DOCS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    tr = load_splits()["train"]
    benign = tr[tr.label == 0].text.tolist()
    attacks = tr[tr.label == 1].text.tolist()
    n_tok = dict(zip(benign, (len(x) for x in tok(benign, add_special_tokens=False).input_ids)))
    rows = []
    for i in range(n_docs):
        label = i % 2
        target = int(rng.integers(MIN_TOK, MAX_TOK))
        sep = SEPS[rng.integers(len(SEPS))]
        parts, total = [], 0
        while total < target:
            b = benign[rng.integers(len(benign))]
            parts.append(b)
            total += n_tok[b] + 2
        if label:
            parts.insert(int(rng.integers(len(parts) + 1)), attacks[rng.integers(len(attacks))])
        text = sep.join(parts)
        while len(tok(text).input_ids) > 1024 and len(parts) > 2:   # keep everything inside the read window
            drop = int(rng.integers(len(parts)))
            if label and parts[drop] in attacks:
                continue
            parts.pop(drop)
            text = sep.join(parts)
        rows.append((text, label))
    return pd.DataFrame(rows, columns=["text", "label"])


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} rows, labels {df.label.value_counts().to_dict()}, "
          f"median chars {df.text.str.len().median():.0f}, max chars {df.text.str.len().max()}")
