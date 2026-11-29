"""Fine-tune RoBERTa + QA head (AutoModelForQuestionAnswering) on tweet spans.

- Loss: cross-entropy on start/end logits with non-context positions masked to -1e4.
- Selection: the best evaluation on the validation fold (word-level Jaccard + neutral rule) is kept.
- Splits scored:
    val_*    validation fold, at every eval (drives model selection and AMT)
    train_*  fixed sample of the training folds, at every eval, same code path as val (overfitting gap)
    test_*   labelled holdout (data/processed/test.csv), ONCE per fold with the selected checkpoint;
             never used for selection. With several folds, test_ensemble_* scores the averaged logits.
- Inference: each fold's selected checkpoint also scores the unlabelled data/processed/inference.csv; the logits
  are averaged over the trained folds and decoded into submission.csv (`id,selected_text`).
- Spot-safe: per-epoch checkpoints in `checkpoint_dir`; a finished fold writes done.json and is skipped on restart.

Prints `key=value` lines that SageMaker MetricDefinitions parse; `log_fn` mirrors them to MLflow.
"""
from __future__ import annotations

import json
import math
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
from sentiment_extraction.evaluation.metrics import span_metrics
from sentiment_extraction.evaluation.submission import SOURCE_ID, SUBMISSION_FILE, with_output_id, write_submission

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


def encode_unlabelled(df: pd.DataFrame, codec: SpanCodec):
    encs = [codec.encode(s, t) for s, t in zip(df["sentiment"], df["text"])]
    keys = ("input_ids", "attention_mask", "context_mask")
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


def loss_key(prefix: str) -> str:
    # `train_loss` is already the running loss of the optimisation steps; the eval-mode loss on the train sample
    # gets its own name so the two never mix in a chart.
    return "train_eval_loss" if prefix == "train" else f"{prefix}_loss"


def decode_and_score(df: pd.DataFrame, offsets, starts, ends, top_k: int, prefix: str):
    """Logits -> spans (neutral rule included) -> span metrics. Returns (metrics, preds, scores)."""
    preds = [predict_span(sent, text, s, e, off, top_k=top_k)
             for sent, text, s, e, off in zip(df["sentiment"], df["text"], starts, ends, offsets)]
    metrics, scores = span_metrics(preds, df["selected_text"], df["sentiment"], prefix)
    return metrics, preds, scores


@torch.no_grad()
def evaluate(model, loader, df, offsets, device, autocast_kw, top_k, prefix="val"):
    """Eval-mode pass over one split. Returns (metrics, preds, per-row jaccard, start logits, end logits)."""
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
    metrics, preds, scores = decode_and_score(df, offsets, starts, ends, top_k, prefix)
    return {loss_key(prefix): loss_sum / len(df), **metrics}, preds, scores, starts, ends


@torch.no_grad()
def predict_logits(model, loader, device, autocast_kw):
    """Eval-mode pass over an unlabelled split. Returns masked (start logits, end logits)."""
    model.eval()
    starts, ends = [], []
    for ids, att, cmask in loader:
        ids, att, cmask = (x.to(device) for x in (ids, att, cmask))
        with torch.autocast(**autocast_kw):
            out = model(input_ids=ids, attention_mask=att)
        s, e = masked_logits(out, cmask)
        starts.append(s.float().cpu().numpy()); ends.append(e.float().cpu().numpy())
    model.train()
    return np.concatenate(starts), np.concatenate(ends)


def save_logits(name: str, starts, ends, ids, dirs) -> None:
    for d in filter(None, dirs):
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, name), start=starts, end=ends, id=np.asarray(ids))


class FoldTrainer:
    def __init__(self, cfg: TrainConfig, model_name: str, codec: SpanCodec, tokenizer, device: torch.device,
                 model_dir: str, output_dir: str, checkpoint_dir: str = "", log_fn: LogFn = print_log,
                 max_train_samples: int = 0, max_val_samples: int = 0, test_df: pd.DataFrame | None = None,
                 inference_df: pd.DataFrame | None = None):
        self.cfg, self.model_name, self.codec, self.tokenizer, self.device = cfg, model_name, codec, tokenizer, device
        self.model_dir, self.output_dir, self.checkpoint_dir = model_dir, output_dir, checkpoint_dir
        self.log_fn, self.max_train_samples, self.max_val_samples = log_fn, max_train_samples, max_val_samples
        self.test_df = test_df if test_df is not None and len(test_df) else None
        self.inference_df = inference_df if inference_df is not None and len(inference_df) else None
        self._test_enc = None  # encoded once, shared by every fold
        self._inference_loader = None

    def _split(self, df: pd.DataFrame, fold: int):
        c = self.cfg
        tr = df[df["kfold"] != fold].reset_index(drop=True)
        va = df[df["kfold"] == fold].reset_index(drop=True)
        if self.max_train_samples:
            tr = tr.sample(min(self.max_train_samples, len(tr)), random_state=c.seed).reset_index(drop=True)
        if self.max_val_samples:
            va = va.sample(min(self.max_val_samples, len(va)), random_state=c.seed).reset_index(drop=True)
        # Fixed sample of the training rows, scored at every eval: same rows every time, so the curve is comparable
        n = min(c.train_eval_samples, len(tr))
        tr_eval = tr.sample(n, random_state=c.seed).reset_index(drop=True) if n else None
        return tr, va, tr_eval

    def _loader(self, df: pd.DataFrame):
        ds, offsets = encode_df(df, self.codec)
        return DataLoader(ds, batch_size=self.cfg.batch_size * 4, shuffle=False), offsets

    def _test_loader(self):
        if self._test_enc is None:
            self._test_enc = self._loader(self.test_df)
        return self._test_enc

    def _save_test_outputs(self, fold: int, preds, scores, starts, ends, ckpt_dir: str) -> None:
        with_output_id(self.test_df.assign(pred=preds, jaccard=scores)).to_csv(
            os.path.join(self.output_dir, f"test_preds_fold{fold}.csv"), index=False)
        # logits are kept (also in the checkpoint dir, which survives spot restarts) for the fold ensemble
        save_logits(f"test_logits_fold{fold}.npz", starts, ends, self.test_df[SOURCE_ID].values,
                    (self.output_dir, ckpt_dir))

    def _predict_inference(self, model, fold: int, autocast_kw: dict, ckpt_dir: str) -> None:
        if self._inference_loader is None:
            ds, _ = encode_unlabelled(self.inference_df, self.codec)
            self._inference_loader = DataLoader(ds, batch_size=self.cfg.batch_size * 4, shuffle=False)
        starts, ends = predict_logits(model, self._inference_loader, self.device, autocast_kw)
        save_logits(f"inference_logits_fold{fold}.npz", starts, ends, self.inference_df[SOURCE_ID].values,
                    (self.output_dir, ckpt_dir))
        print(f"fold {fold}: scored {len(self.inference_df)} inference rows", flush=True)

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
        tr_df, va_df, tr_eval_df = self._split(df, fold)
        tr_ds, _ = encode_df(tr_df, self.codec)
        tr_loader = DataLoader(tr_ds, batch_size=c.batch_size, shuffle=True, pin_memory=device.type == "cuda")
        va_loader, va_offsets = self._loader(va_df)
        tr_eval_loader, tr_eval_offsets = self._loader(tr_eval_df) if tr_eval_df is not None else (None, None)
        print(f"fold {fold}: train {len(tr_df)} | val {len(va_df)} | train-eval sample "
              f"{0 if tr_eval_df is None else len(tr_eval_df)} | test {0 if self.test_df is None else len(self.test_df)}",
              flush=True)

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
            win_t0, win_samples, win_grad_norms = time.time(), 0, []
            for step, (ids, att, cmask, sp, ep) in enumerate(tr_loader, 1):
                ids, att, cmask, sp, ep = (x.to(device, non_blocking=True) for x in (ids, att, cmask, sp, ep))
                with torch.autocast(**autocast_kw):
                    out = model(input_ids=ids, attention_mask=att)
                s, e = masked_logits(out, cmask)
                loss = loss_fn(s, e, sp, ep)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm).item()
                if math.isfinite(grad_norm):  # fp16 overflow steps are skipped by the scaler; don't average them
                    win_grad_norms.append(grad_norm)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                run_loss += loss.item(); global_step += 1; win_samples += len(ids)

                if step in eval_at:
                    train_time = time.time() - win_t0
                    metrics, preds, scores, s_log, e_log = evaluate(model, va_loader, va_df, va_offsets, device,
                                                                    autocast_kw, c.top_k, "val")
                    if tr_eval_loader is not None:
                        metrics.update(evaluate(model, tr_eval_loader, tr_eval_df, tr_eval_offsets, device,
                                                autocast_kw, c.top_k, "train")[0])
                    ep_pos = epoch + step / len(tr_loader)
                    diag = {"lr": scheduler.get_last_lr()[0],
                            "grad_norm": float(np.mean(win_grad_norms)) if win_grad_norms else float("nan"),
                            "samples_per_s": win_samples / max(train_time, 1e-9)}
                    if precision == "fp16":
                        diag["loss_scale"] = float(scaler.get_scale())
                    if device.type == "cuda":
                        diag["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                    self.log_fn({"fold": fold, "epoch": ep_pos, "train_loss": run_loss / step, **diag, **metrics},
                                global_step)
                    if metrics["val_jaccard"] > best["val_jaccard"]:
                        best = {**metrics, "epoch": ep_pos}
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_oof = va_df.assign(pred=preds, jaccard=scores)
                        best_logits = (s_log, e_log)
                    win_t0, win_samples, win_grad_norms = time.time(), 0, []
            epoch_s = time.time() - t0
            print(f"fold {fold} epoch {epoch + 1} took {epoch_s:.0f}s", flush=True)
            self.log_fn({"fold": fold, "epoch_time_s": epoch_s}, global_step)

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
            with_output_id(best_oof).to_csv(os.path.join(self.output_dir, f"oof_fold{fold}.csv"), index=False)
            np.savez_compressed(os.path.join(self.output_dir, f"oof_logits_fold{fold}.npz"),
                                start=best_logits[0], end=best_logits[1], id=best_oof[SOURCE_ID].values)

        result = {"fold": fold}
        if best_state is not None:
            result.update({k: v for k, v in best.items() if k != "epoch"}, best_epoch=best["epoch"])
            model.load_state_dict(best_state)  # everything below uses the selected checkpoint
            if self.test_df is not None:
                test_loader, test_offsets = self._test_loader()
                test_metrics, preds, scores, s_log, e_log = evaluate(model, test_loader, self.test_df, test_offsets,
                                                                     device, autocast_kw, c.top_k, "test")
                self.log_fn({"fold": fold, **test_metrics}, global_step)
                self._save_test_outputs(fold, preds, scores, s_log, e_log, ckpt_dir)
                result.update(test_metrics)
            if self.inference_df is not None:
                self._predict_inference(model, fold, autocast_kw, ckpt_dir)
            if c.save_model:
                out_dir = os.path.join(self.model_dir, f"fold{fold}")
                model.save_pretrained(out_dir)
                self.tokenizer.save_pretrained(out_dir)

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


def mean_fold_logits(split: str, folds: list[int], dirs: list[str]):
    """Average `<split>_logits_fold<k>.npz` over the folds (output dir first, then the spot-safe checkpoint dirs).
    Returns (start, end) or None if any fold is missing."""
    starts, ends = [], []
    for k in folds:
        name = f"{split}_logits_fold{k}.npz"
        path = next((p for d in dirs if d and os.path.exists(p := os.path.join(d, name))), None)
        if path is None:
            print(f"ensemble: {split} logits for fold {k} missing, skipping {split} ensemble", flush=True)
            return None
        z = np.load(path, allow_pickle=True)
        starts.append(z["start"]); ends.append(z["end"])
    return np.mean(starts, 0), np.mean(ends, 0)


def ensemble_test(test_df: pd.DataFrame, codec: SpanCodec, folds: list[int], dirs: list[str], top_k: int) -> dict:
    """Average the folds' test logits (the usual way to use a K-fold model) and score once."""
    logits = mean_fold_logits("test", folds, dirs)
    if logits is None:
        return {}
    offsets = [codec.encode(s, t)["offsets"] for s, t in zip(test_df["sentiment"], test_df["text"])]
    metrics, _, _ = decode_and_score(test_df, offsets, *logits, top_k, "test_ensemble")
    return metrics


def write_inference_submission(inference_df: pd.DataFrame, codec: SpanCodec, folds: list[int], dirs: list[str],
                               top_k: int, output_dir: str) -> str:
    """Fold-averaged logits on the inference set -> spans (same decoding + neutral rule as every scored split)
    -> submission.csv. Returns the file path, or "" if a fold's logits are missing."""
    logits = mean_fold_logits("inference", folds, dirs)
    if logits is None:
        return ""
    offsets = [codec.encode(s, t)["offsets"] for s, t in zip(inference_df["sentiment"], inference_df["text"])]
    preds = [predict_span(sent, text, s, e, off, top_k=top_k)
             for sent, text, s, e, off in zip(inference_df["sentiment"], inference_df["text"], *logits, offsets)]
    path = os.path.join(output_dir, SUBMISSION_FILE)
    n = write_submission(inference_df[SOURCE_ID], preds, path)
    print(f"submission: {n} rows from {len(folds)} fold(s) -> {path}", flush=True)
    return path


def summarize(results: list[dict]) -> dict:
    """Run-level metrics (mean over trained folds). Top-level MLflow keys; per-fold ones are `fold<k>.<name>`."""
    def mean(key):
        vals = [r[key] for r in results if key in r]
        return float(np.mean(vals)) if vals else None

    out = {"best_val_jaccard": mean("val_jaccard")}  # AMT objective: keep this exact name
    for key in sorted({k for r in results for k in r}):
        if key.startswith(("val_", "train_jaccard", "train_exact", "train_eval_loss")) and key != "val_jaccard":
            out[f"best_{key}"] = mean(key)  # value at the selected checkpoint
        elif key.startswith("test_"):
            out[key] = mean(key)
    out["best_epoch"] = mean("best_epoch")
    if out.get("best_train_jaccard") is not None:
        out["overfit_gap_jaccard"] = out["best_train_jaccard"] - out["best_val_jaccard"]
    return {k: v for k, v in out.items() if v is not None}


def run_training(cfg: TrainConfig, model_name: str, data_dir: str, model_dir: str, output_dir: str,
                 checkpoint_dir: str = "", log_fn: LogFn = print_log, max_train_samples: int = 0,
                 max_val_samples: int = 0) -> dict:
    """Train the configured fold(s). Returns {<run-level metrics>, "folds": [per-fold results]}."""
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), flush=True)
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    df = pd.read_csv(os.path.join(data_dir, "train_folds.csv"), keep_default_na=False)
    test_path = os.path.join(data_dir, "test.csv")
    test_df = pd.read_csv(test_path, keep_default_na=False) if os.path.exists(test_path) else None
    if test_df is None:
        print("no test.csv in the data channel: test_* metrics are skipped", flush=True)
    inference_path = os.path.join(data_dir, "inference.csv")
    inference_df = pd.read_csv(inference_path, keep_default_na=False) if os.path.exists(inference_path) else None
    if inference_df is None:
        print("no inference.csv in the data channel: no submission file", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    codec = SpanCodec(tokenizer, meta["max_len"], meta["split_punct"], meta["fix_mojibake"])

    trainer = FoldTrainer(cfg, model_name, codec, tokenizer, device, model_dir, output_dir, checkpoint_dir,
                          log_fn, max_train_samples, max_val_samples, test_df, inference_df)
    folds = sorted(int(k) for k in df["kfold"].unique()) if cfg.fold == -1 else [cfg.fold]
    results = [trainer.train_fold(df, k) for k in folds]

    summary = summarize(results)
    ckpt_dirs = [os.path.join(checkpoint_dir, f"fold{k}") for k in folds] if checkpoint_dir else []
    if test_df is not None and len(folds) > 1:
        summary.update(ensemble_test(test_df, codec, folds, [output_dir, *ckpt_dirs], cfg.top_k))
    summary["folds"] = results

    os.makedirs(output_dir, exist_ok=True)
    if trainer.inference_df is not None:
        write_inference_submission(trainer.inference_df, codec, folds, [output_dir, *ckpt_dirs], cfg.top_k, output_dir)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if cfg.save_model:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "data_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    # One run-level line, printed last: AMT reads the final value of best_val_jaccard
    log_fn({k: v for k, v in summary.items() if k != "folds"}, None)
    return summary
