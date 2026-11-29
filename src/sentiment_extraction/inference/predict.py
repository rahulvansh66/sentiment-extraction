"""Fold-ensemble predictions from a finished model archive (the extracted contents of model.tar.gz).

Archive layout written by training:
    fold<k>/            weights + tokenizer of fold k's selected checkpoint (save_pretrained)
    data_meta.json      max_len and tokenizer flags the model was trained with
    lineage.json        launch lineage incl. hyperparameters (top_k used for decoding)

Encoding and decoding are rebuilt from the archive itself, so predictions match how the model was trained and
scored, whatever the current config says. Each fold is loaded once and scores every requested split; the logits
are averaged over folds (the same ensemble training reports as test_ensemble_*) and decoded with predict_span,
including the neutral rule.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sentiment_extraction.data.span_codec import SpanCodec, predict_span
from sentiment_extraction.training.trainer import MASK_VALUE, encode_unlabelled, masked_logits


def fold_dirs(model_dir: str) -> list[str]:
    folds = sorted((int(m.group(1)), d) for d in os.listdir(model_dir)
                   if (m := re.fullmatch(r"fold(\d+)", d)) and os.path.isdir(os.path.join(model_dir, d)))
    if not folds:
        raise FileNotFoundError(f"no fold<k>/ model directories in {model_dir}")
    return [os.path.join(model_dir, d) for _, d in folds]


def archive_settings(model_dir: str) -> dict:
    """max_len/tokenizer flags (data_meta.json) and decoding top_k (lineage.json) the model was trained with."""
    with open(os.path.join(model_dir, "data_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    lineage_path = os.path.join(model_dir, "lineage.json")
    lineage = json.load(open(lineage_path, encoding="utf-8")) if os.path.exists(lineage_path) else {}
    top_k = lineage.get("hyperparameters", {}).get("top_k")
    if top_k is None:
        raise ValueError("model archive has no lineage.json hyperparameters.top_k; cannot reproduce decoding")
    return {"max_len": meta["max_len"], "split_punct": meta["split_punct"], "fix_mojibake": meta["fix_mojibake"],
            "top_k": int(top_k), "lineage": lineage}


@torch.no_grad()
def predict_logits_trimmed(model, loader, device, max_len: int):
    """Like trainer.predict_logits, but each batch is cut to its longest row (most of max_len is padding), then
    padded back to max_len with MASK_VALUE so offsets and decoding are unchanged."""
    model.eval()
    starts, ends = [], []
    for ids, att, cmask in loader:
        n = int(att.sum(1).max())
        ids, att, cmask = (x[:, :n].to(device) for x in (ids, att, cmask))
        s, e = masked_logits(model(input_ids=ids, attention_mask=att), cmask)
        pad = (0, max_len - n)
        starts.append(torch.nn.functional.pad(s.float(), pad, value=MASK_VALUE).cpu().numpy())
        ends.append(torch.nn.functional.pad(e.float(), pad, value=MASK_VALUE).cpu().numpy())
    return np.concatenate(starts), np.concatenate(ends)


def predict_ensemble(model_dir: str, splits: dict[str, pd.DataFrame], batch_size: int = 64,
                     device: torch.device | None = None) -> tuple[dict[str, dict], dict]:
    """Score every split with every fold; returns ({split: {"preds", "start", "end"}}, info)."""
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = archive_settings(model_dir)
    folds = fold_dirs(model_dir)
    codec = SpanCodec(AutoTokenizer.from_pretrained(folds[0]), st["max_len"], st["split_punct"], st["fix_mojibake"])
    encoded = {}
    for name, df in splits.items():
        ds, offsets = encode_unlabelled(df, codec)
        encoded[name] = (DataLoader(ds, batch_size=batch_size, shuffle=False), offsets)

    sums = {name: [0.0, 0.0] for name in splits}
    for path in folds:
        model = AutoModelForQuestionAnswering.from_pretrained(path).to(device)
        for name, (loader, _) in encoded.items():
            s, e = predict_logits_trimmed(model, loader, device, st["max_len"])
            sums[name][0] += s; sums[name][1] += e
        print(f"scored {', '.join(f'{n}={len(d)}' for n, d in splits.items())} rows with {os.path.basename(path)}",
              flush=True)
        del model

    out = {}
    for name, df in splits.items():
        start, end = sums[name][0] / len(folds), sums[name][1] / len(folds)
        offsets = encoded[name][1]
        preds = [predict_span(sent, text, s, e, off, top_k=st["top_k"])
                 for sent, text, s, e, off in zip(df["sentiment"], df["text"], start, end, offsets)]
        out[name] = {"preds": preds, "start": start, "end": end}
    info = {"folds": [os.path.basename(p) for p in folds], "top_k": st["top_k"], "max_len": st["max_len"],
            "device": device.type, "rows": {n: len(d) for n, d in splits.items()}}
    return out, info
