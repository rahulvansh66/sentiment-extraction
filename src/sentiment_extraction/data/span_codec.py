"""Encode / decode logic for QA-style span extraction (question = sentiment, context = " " + tweet).

Source of truth for what experiments/preprocessing.ipynb (§5-§8) prototyped. Behaviour must stay identical to the notebook:
offsets always point into the RAW context (" " + text), so predictions are sliced from the original tweet.

Tokenizer-agnostic: the two tokenizer conventions the codec depends on are detected once (`TokenizerProfile`), not
hardcoded. For RoBERTa (byte-level BPE) they equal the original constants, so its encodings are byte-identical
(pinned by tests/test_codec_golden.py). SentencePiece tokenizers (DeBERTa-v3) differ in both.
"""
from dataclasses import dataclass

import numpy as np

MOJIBAKE = "ï¿½"
CTX_SHIFT = 1


def make_context(text):
    return " " + text


def fix_mojibake(context):
    """Replace each MOJIBAKE with "'". Returns (clean_context, pos) where pos[i] is the raw index of clean
    character i, and pos[len(clean_context)] == len(context)."""
    out, pos, i = [], [], 0
    while i < len(context):
        if context.startswith(MOJIBAKE, i):
            out.append("'"); pos.append(i); i += len(MOJIBAKE)
        else:
            out.append(context[i]); pos.append(i); i += 1
    pos.append(len(context))
    return "".join(out), pos


@dataclass(frozen=True)
class TokenizerProfile:
    """Tokenizer conventions the codec depends on.

    space_marker:          prefix of a token that follows a space ("Ġ" byte-level BPE, "▁" SentencePiece)
    offsets_include_space: offsets of space-prefixed tokens start AT the space (SentencePiece) instead of after it
    """
    space_marker: str
    offsets_include_space: bool

    @classmethod
    def detect(cls, tokenizer) -> "TokenizerProfile":
        tokens = tokenizer.tokenize("a b")
        if len(tokens) != 2 or not tokens[1].endswith("b") or len(tokens[1]) < 2:
            raise ValueError(f"cannot detect the space marker of {type(tokenizer).__name__}: 'a b' -> {tokens}")
        enc = tokenizer("q", " word", return_offsets_mapping=True)
        first = next(o for o, sid in zip(enc["offset_mapping"], enc.sequence_ids()) if sid == 1)
        return cls(space_marker=tokens[1][:-1], offsets_include_space=first[0] == 0)


class SpanCodec:
    """Tokenizer wrapper holding the notebook's config (max_len, split_punct, fix_mojibake)."""

    def __init__(self, tokenizer, max_len, split_punct=True, fix_moji=True):
        self.tok = tokenizer
        self.max_len = max_len
        self.split_punct = split_punct
        self.fix_moji = fix_moji
        self.profile = TokenizerProfile.detect(tokenizer)
        marker = self.profile.space_marker
        # (plain id, space-prefixed id) for each punctuation character
        self.punct_ids = {c: (tokenizer.convert_tokens_to_ids(c), tokenizer.convert_tokens_to_ids(marker + c))
                          for c in ".?!"}

    def _split_punct_token(self, token_id, token_str, a, b):
        marker = self.profile.space_marker
        run, n = token_str.lstrip(marker), b - a
        if n >= 2 and len(run) == n and run[0] in self.punct_ids and run == run[0] * n:
            plain, spaced = self.punct_ids[run[0]]
            first = spaced if token_str.startswith(marker) else plain
            return [first] + [plain] * (n - 1), [(a + k, a + k + 1) for k in range(n)]
        return [token_id], [(a, b)]

    def tokenize(self, sentiment, text):
        """Unpadded ids + offsets into the RAW context. Non-context and zero-length tokens get (0, 0)."""
        context = make_context(text)
        model_context, pos = fix_mojibake(context) if self.fix_moji else (context, range(len(context) + 1))
        enc = self.tok(sentiment, model_context, return_offsets_mapping=True)
        tokens = self.tok.convert_ids_to_tokens(enc["input_ids"])
        ids, offsets = [], []
        for tid, t, (a, b), sid in zip(enc["input_ids"], tokens, enc["offset_mapping"], enc.sequence_ids()):
            if sid == 1 and self.profile.offsets_include_space:  # point at the word, not the space before it
                while a < b and model_context[a].isspace():
                    a += 1
            if sid != 1 or b <= a:
                ids.append(tid); offsets.append((0, 0)); continue
            new_ids, new_offs = self._split_punct_token(tid, t, a, b) if self.split_punct else ([tid], [(a, b)])
            ids += new_ids
            offsets += [(pos[x], pos[y]) for x, y in new_offs]
        return ids, offsets

    def encode(self, sentiment, text, start_char=None, end_char=None):
        ids, offsets = self.tokenize(sentiment, text)
        if len(ids) > self.max_len:
            raise ValueError(f"{len(ids)} tokens > max_len={self.max_len}: {text!r}")
        n_pad = self.max_len - len(ids)
        out = {
            "input_ids": ids + [self.tok.pad_token_id] * n_pad,
            "attention_mask": [1] * len(ids) + [0] * n_pad,
            "offsets": offsets + [(0, 0)] * n_pad,
        }
        out["context_mask"] = [int(b > a) for a, b in out["offsets"]]
        if start_char is not None:
            s, e = start_char + CTX_SHIFT, end_char + CTX_SHIFT
            hits = [i for i, (a, b) in enumerate(out["offsets"]) if b > a and a < e and b > s]
            if not hits:
                raise ValueError(f"span maps to no tokens: {text!r}")
            out["start_position"], out["end_position"] = hits[0], hits[-1]
        return out


def span_from_tokens(text, offsets, start_tok, end_tok):
    context = make_context(text)
    return context[offsets[start_tok][0]:offsets[end_tok][1]]


def decode_span(start_logits, end_logits, offsets, text, top_k=20, max_span_tokens=None):
    """Best valid (start, end) token pair with end >= start -> exact substring of the original tweet."""
    start_logits, end_logits = np.asarray(start_logits, float), np.asarray(end_logits, float)
    valid = np.array([b > a for a, b in offsets])
    if not valid.any():
        return text
    s_logits = np.where(valid, start_logits, -np.inf)
    e_logits = np.where(valid, end_logits, -np.inf)
    starts = np.argsort(s_logits)[::-1][:top_k]
    ends = np.argsort(e_logits)[::-1][:top_k]
    best, best_score = None, -np.inf
    for i in starts:
        if not valid[i]:
            continue
        for j in ends:
            if not valid[j] or j < i:
                continue
            if max_span_tokens is not None and j - i + 1 > max_span_tokens:
                continue
            score = s_logits[i] + e_logits[j]
            if score > best_score:
                best, best_score = (i, j), score
    if best is None:
        return text
    return span_from_tokens(text, offsets, *best)


def predict_span(sentiment, text, start_logits, end_logits, offsets, **kw):
    """Final rule: neutral -> full tweet, else decoded span."""
    if sentiment == "neutral":
        return text
    return decode_span(start_logits, end_logits, offsets, text, **kw)
