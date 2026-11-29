"""Fine-tune RoBERTa + QA head (AutoModelForQuestionAnswering) on tweet spans.

- Loss: cross-entropy on start/end logits with non-context positions masked to -1e4.
- Selection: the best evaluation (word-level Jaccard + neutral rule) of each fold is kept.
- Spot-safe: per-epoch checkpoints in `checkpoint_dir`; a finished fold writes done.json and is skipped on restart.

Prints `key=value` lines that SageMaker MetricDefinitions parse; `log_fn` mirrors them to MLflow.
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sentiment_extraction.config import TrainConfig
from sentiment_extraction.data.span_codec import SpanCodec, predict_span
from sentiment_extraction.evaluation.metrics import jaccard

MASK_VALUE = -1e4  # not -inf, so fp16/AMP stays finite
LogFn = Callable[[dict, int | None], None]


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def pick_precision(requested: str, device: torch.device) -> str:
    if device.type != "cuda":
        return "fp32"
    if requested != "auto":
        return requested
    # Native bf16 needs Ampere+ (compute capability >= 8.0: A10G, L4, A100). is_bf16_supported() also returns
    # True on a T4 (7.5) via slow emulation, so check the hardware generation instead.
    return "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"


def encode_df(df: pd.DataFrame, codec: SpanCodec):
    encs = [codec.encode(s, t, a, b) for s, t, a, b in zip(df["sentiment"], df["text"], df["start_char"], df["end_char"])]
    keys = ("input_ids", "attention_mask", "context_mask", "start_position", "end_position")
    return TensorDataset(*[torch.tensor([e[k] for e in encs]) for k in keys]), [e["offsets"] for e in encs]


def masked_logits(out, context_mask):
    m = context_mask == 0
    return out.start_logits.masked_fill(m, MASK_VALUE), out.end_logits.masked_fill(m, MASK_VALUE)


def loss_fn(start_logits, end_logits, start_pos, end_pos):
    return (F.cross_entropy(start_logits.float(), start_pos) + F.cross_entropy(end_logits.float(), end_pos)) / 2


def format_metrics(metrics: dict) -> str:
    return " ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())


def print_log(metrics: dict, step: int | None = None) -> None:
    print(format_metrics(metrics), flush=True)


@torch.no_grad()
def evaluate(model, loader, val_df, offsets, device, autocast_kw, top_k):
    model.eval()
    starts, ends, loss_sum = [], [], 0.0
    for ids, att, cmask, sp, ep in loader:
        ids, att, cmask, sp, ep = (x.to(device) for x in (ids, att, cmask, sp, ep))
        with torch.autocast(**autocast_kw):
            out = model(input_ids=ids, attention_mask=att)
        s, e = masked_logits(out, cmask)
        loss_sum += loss_fn(s, e, sp, ep).item() * len(ids)
        starts.append(s.float().cpu().numpy()); ends.append(e.float().cpu().numpy())
    model.train()
    starts, ends = np.concatenate(starts), np.concatenate(ends)
    preds = [predict_span(sent, text, s, e, off, top_k=top_k)
             for sent, text, s, e, off in zip(val_df["sentiment"], val_df["text"], starts, ends, offsets)]
    scores = np.array([jaccard(p, g) for p, g in zip(preds, val_df["selected_text"])])
    by_sent = pd.Series(scores).groupby(val_df["sentiment"].values).mean().to_dict()
    metrics = {"val_loss": loss_sum / len(val_df), "val_jaccard": float(scores.mean()),
               **{f"val_jaccard_{k[:3]}": float(v) for k, v in by_sent.items()}}
    return metrics, preds, scores, starts, ends


class FoldTrainer:
    def __init__(self, cfg: TrainConfig, model_name: str, codec: SpanCodec, tokenizer, device: torch.device,
                 model_dir: str, output_dir: str, checkpoint_dir: str = "", log_fn: LogFn = print_log,
                 max_train_samples: int = 0, max_val_samples: int = 0):
        self.cfg, self.model_name, self.codec, self.tokenizer, self.device = cfg, model_name, codec, tokenizer, device
        self.model_dir, self.output_dir, self.checkpoint_dir = model_dir, output_dir, checkpoint_dir
        self.log_fn, self.max_train_samples, self.max_val_samples = log_fn, max_train_samples, max_val_samples

    def _split(self, df: pd.DataFrame, fold: int):
        c = self.cfg
        tr = df[df["kfold"] != fold].reset_index(drop=True)
        va = df[df["kfold"] == fold].reset_index(drop=True)
        if self.max_train_samples:
            tr = tr.sample(min(self.max_train_samples, len(tr)), random_state=c.seed).reset_index(drop=True)
        if self.max_val_samples:
            va = va.sample(min(self.max_val_samples, len(va)), random_state=c.seed).reset_index(drop=True)
        return tr, va

    def train_fold(self, df: pd.DataFrame, fold: int) -> dict:
        from transformers import AutoModelForQuestionAnswering, get_linear_schedule_with_warmup

        c, device = self.cfg, self.device
        ckpt_dir = os.path.join(self.checkpoint_dir, f"fold{fold}") if self.checkpoint_dir else ""
        done_path = os.path.join(ckpt_dir, "done.json") if ckpt_dir else ""
        if done_path and os.path.exists(done_path):
            print(f"fold {fold}: already done (checkpoint), skipping", flush=True)
            with open(done_path) as f:
                return json.load(f)

        set_seed(c.seed + fold)
        tr_df, va_df = self._split(df, fold)
        tr_ds, _ = encode_df(tr_df, self.codec)
        va_ds, va_offsets = encode_df(va_df, self.codec)
        tr_loader = DataLoader(tr_ds, batch_size=c.batch_size, shuffle=True, pin_memory=device.type == "cuda")
        va_loader = DataLoader(va_ds, batch_size=c.batch_size * 4, shuffle=False)
        print(f"fold {fold}: train {len(tr_df)} | val {len(va_df)}", flush=True)

        model = AutoModelForQuestionAnswering.from_pretrained(self.model_name).to(device)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
             "weight_decay": c.weight_decay},
            {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=c.lr, eps=1e-6)
        total_steps = len(tr_loader) * c.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(c.warmup_ratio * total_steps), total_steps)

        precision = pick_precision(c.precision, device)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        autocast_kw = {"device_type": device.type, "dtype": dtype, "enabled": precision != "fp32"}
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        print(f"precision={precision} total_steps={total_steps}", flush=True)

        start_epoch, best, best_state, best_oof, best_logits = 0, {"val_jaccard": -1.0}, None, None, None
        ckpt_path = os.path.join(ckpt_dir, "last.pt") if ckpt_dir else ""
        if ckpt_path and os.path.exists(ckpt_path):  # spot restart: resume at the last finished epoch
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
            start_epoch, best = ck["epoch"] + 1, ck["best"]
            best_path = os.path.join(ckpt_dir, "best.pt")
            best_state = torch.load(best_path, map_location="cpu") if os.path.exists(best_path) else None
            oof_path = os.path.join(ckpt_dir, "best_oof.pkl")
            if os.path.exists(oof_path):
                best_oof, best_logits = pd.read_pickle(oof_path)
            print(f"resumed fold {fold} from epoch {start_epoch}", flush=True)

        eval_at = set(np.linspace(0, len(tr_loader), c.evals_per_epoch + 1, dtype=int)[1:].tolist())
        global_step = start_epoch * len(tr_loader)
        model.train()
        for epoch in range(start_epoch, c.epochs):
            t0, run_loss = time.time(), 0.0
            for step, (ids, att, cmask, sp, ep) in enumerate(tr_loader, 1):
                ids, att, cmask, sp, ep = (x.to(device, non_blocking=True) for x in (ids, att, cmask, sp, ep))
                with torch.autocast(**autocast_kw):
                    out = model(input_ids=ids, attention_mask=att)
                s, e = masked_logits(out, cmask)
                loss = loss_fn(s, e, sp, ep)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                run_loss += loss.item(); global_step += 1

                if step in eval_at:
                    metrics, preds, scores, s_log, e_log = evaluate(model, va_loader, va_df, va_offsets, device,
                                                                    autocast_kw, c.top_k)
                    ep_pos = epoch + step / len(tr_loader)
                    self.log_fn({"fold": fold, "epoch": ep_pos, "train_loss": run_loss / step,
                                 "lr": scheduler.get_last_lr()[0], **metrics}, global_step)
                    if metrics["val_jaccard"] > best["val_jaccard"]:
                        best = {**metrics, "epoch": ep_pos}
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_oof = va_df.assign(pred=preds, jaccard=scores)
                        best_logits = (s_log, e_log)
            print(f"fold {fold} epoch {epoch + 1} took {time.time() - t0:.0f}s", flush=True)

            if ckpt_dir:
                os.makedirs(ckpt_dir, exist_ok=True)
                if best_state is not None:
                    torch.save(best_state, os.path.join(ckpt_dir, "best.pt"))
                    pd.to_pickle((best_oof, best_logits), os.path.join(ckpt_dir, "best_oof.pkl"))
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                            "epoch": epoch, "best": best}, ckpt_path)

        os.makedirs(self.output_dir, exist_ok=True)
        if best_oof is not None:
            best_oof.to_csv(os.path.join(self.output_dir, f"oof_fold{fold}.csv"), index=False)
            np.savez_compressed(os.path.join(self.output_dir, f"oof_logits_fold{fold}.npz"),
                                start=best_logits[0], end=best_logits[1], textID=best_oof["textID"].values)
        if c.save_model and best_state is not None:
            out_dir = os.path.join(self.model_dir, f"fold{fold}")
            model.load_state_dict(best_state)
            model.save_pretrained(out_dir)
            self.tokenizer.save_pretrained(out_dir)

        result = {"fold": fold, **best}
        if done_path:
            with open(done_path, "w") as f:
                json.dump(result, f)
            for name in ("last.pt", "best.pt", "best_oof.pkl"):  # keep S3 checkpoints small once done
                path = os.path.join(ckpt_dir, name)
                if os.path.exists(path):
                    os.remove(path)
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result


def run_training(cfg: TrainConfig, model_name: str, data_dir: str, model_dir: str, output_dir: str,
                 checkpoint_dir: str = "", log_fn: LogFn = print_log, max_train_samples: int = 0,
                 max_val_samples: int = 0) -> dict:
    """Train the configured fold(s); returns {"best_val_jaccard": mean over folds, "folds": [...]}."""
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), flush=True)
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    df = pd.read_csv(os.path.join(data_dir, "train_folds.csv"), keep_default_na=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    codec = SpanCodec(tokenizer, meta["max_len"], meta["split_punct"], meta["fix_mojibake"])

    trainer = FoldTrainer(cfg, model_name, codec, tokenizer, device, model_dir, output_dir, checkpoint_dir,
                          log_fn, max_train_samples, max_val_samples)
    folds = sorted(int(k) for k in df["kfold"].unique()) if cfg.fold == -1 else [cfg.fold]
    results = [trainer.train_fold(df, k) for k in folds]

    summary = {"best_val_jaccard": float(np.mean([r["val_jaccard"] for r in results])), "folds": results}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if cfg.save_model:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "data_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    log_fn({"best_val_jaccard": summary["best_val_jaccard"]}, None)  # AMT reads the last value
    return summary
