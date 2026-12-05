"""Train a tmodel model on RULER synthetic data or plain text.

Models (``--model``, built by ``tmodel/models.py``)
---------------------------------------------------
* ``transformer_mask``  encoder-decoder ``nn.Transformer`` with a per-head C/F encoder
  mask (``--encoder_mask``) and no positional encoding.
* ``roformer``          decoder-only, rotary position embeddings.
* ``alibi``             encoder-decoder (``nn.Transformer``, 4 + 4 layers), ALiBi.

transformer_mask and alibi use their library's default sizes (``nn.Transformer``,
``ALiBiConfig``); roformer is sized to match transformer_mask (512 wide, 14 layers).
Every model ties its input and output embeddings, and transformer_mask and alibi are
pre-norm (see ``tmodel/models.py``). There are no size flags. The decoder-only
model's maximum length is set to ``--src_len + --tgt_len``.

The decoder-only model sees prompt + answer as one sequence and is scored on the
answer tokens only, the same tokens an encoder-decoder's decoder is scored on.

Data formats
------------
* ``--data_format ruler``  (recommended for RULER experiments)
    Reads JSONL files produced by ``data/prepare.py``.  Each sample has a
    long ``input`` (encoder source) and short ``outputs`` (decoder target).
    Pass ``--data_dir`` pointing to the root that contains the generated
    ``*/data/*/validation.jsonl`` tree.

* ``--data_format text``
    Language-modelling on a HuggingFace dataset (e.g. WikiText-103).
    Source = token chunk, target = next chunk.

Usage
-----
    # Train on RULER data
    python train.py \\
        --data_format ruler --data_dir experiments/train_data \\
        --model transformer_mask --encoder_mask CCCCFFFF \\
        --output_dir experiments/transformer_mask_encCCCCFFFF

    # Train on WikiText
    python train.py \\
        --data_format text --dataset wikitext --dataset_subset wikitext-103-raw-v1 \\
        --model roformer --output_dir experiments/roformer_lm

Dependencies: torch, transformers (>=5 for --model roformer)
(+ datasets for --data_format text)
"""

import argparse
import collections
import functools
import glob
import json
import logging
import math
import os
import re
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# This file sits beside the tmodel package, and Python puts a script's own directory
# on sys.path, so `from tmodel import …` works regardless of cwd.
from tmodel.models import MODEL_TYPES, PE_TYPES, build_model

# stream=sys.stdout explicitly: logging.basicConfig defaults to stderr, which under
# Slurm sends the whole training log to the .err file while the evaluation steps,
# which use print(), go to .out. Splitting one run across two files makes it look
# like no training happened at all.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------

class RulerDataset(Dataset):
    """Load RULER JSONL data for supervised seq2seq training.

    Walks *data_dir* for every ``.jsonl`` file, reads ``input`` / ``outputs``
    pairs, and tokenizes them on the fly.

    The source string is ``input`` **plus** ``answer_prefix``. The task generators
    split the prefix out of ``input`` into its own field, and the prediction path
    concatenates it back on before calling the model (see ``pred/call_api.py``).
    Reading ``input`` alone here would train the model on a prompt that never occurs
    at evaluation time.

    *tasks*, if given, keeps only those task directories, and every one of them must
    have data: a curriculum stage that silently loads two of its three tasks would
    train on the wrong mixture without saying so.
    """

    def __init__(self, data_dir, tokenizer, max_src_len=2048, max_tgt_len=128,
                 tasks=None):
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.pad_id = tokenizer.pad_token_id
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id
        self.samples = []
        self.meta = []      # (task, gold outputs) per sample, for the epoch score

        n_missing_prefix = 0
        per_task = collections.Counter()
        pattern = os.path.join(data_dir, "**", "*.jsonl")
        for fpath in sorted(glob.glob(pattern, recursive=True)):
            # prepare.py writes <save_dir>/<task>/<subset>.jsonl, so the parent
            # directory names the task.
            task = os.path.basename(os.path.dirname(fpath))
            if tasks is not None and task not in tasks:
                continue
            with open(fpath, encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    outputs = item.get("outputs", [])
                    if outputs and outputs[0]:
                        prefix = item.get("answer_prefix", "")
                        if not prefix:
                            n_missing_prefix += 1
                        prompt, answer = self._build_pair(item["input"] + prefix, outputs)
                        self.samples.append((prompt, answer))
                        self.meta.append((task, outputs))
                        per_task[task] += 1

        missing = sorted(set(tasks or ()) - set(per_task))
        if missing:
            raise FileNotFoundError(
                f"no data for task(s) {', '.join(missing)} under {data_dir}. Generate "
                f"them with scripts/data/prepare.py --task <name>."
            )
        log.info("RulerDataset: loaded %d samples from %s", len(self.samples), data_dir)
        # Per task, not just the total. This glob is recursive over the whole data root,
        # so a task dropped from the suite keeps being trained on until its directory is
        # deleted -- the files are still there and still match. Naming each task and its
        # count makes that visible in the first ten lines of the log instead of never.
        for task, n in sorted(per_task.items()):
            log.info("  %-20s %7d samples", task, n)
        if n_missing_prefix:
            log.warning(
                "RulerDataset: %d samples had no answer_prefix field; those prompts will "
                "not match the ones used at prediction time.", n_missing_prefix,
            )
        self._report_copy_rate()

    @staticmethod
    def _build_pair(prompt, outputs):
        """Return (prompt, answer) such that the answer is a verbatim copy of the source.

        Two things matter here, and both were previously wrong.

        **Whitespace sits on the answer, not the prompt.** Every answer occurs in the
        haystack preceded by a space ("... is: 4527819."), and every answer_prefix ends
        on "are" or ":". So the continuation the model should emit is " 4527819", whose
        GPT-2 tokenisation is [' 45','278','19'] -- while encoding the bare "4527819"
        gives ['45','278','19']. The two differ in the *first* token, which is exactly
        where a copy circuit has to fire, so with the bare form the target is a sequence
        that never appears in the input and retrieval cannot be learned by copying.
        Trailing whitespace is stripped off the prompt for the same reason: a prompt
        ending in a space gives that space its own token and moves the boundary.

        **All answers are used, not just the first.** ``string_match_all`` credits each
        reference found, so training on outputs[0] alone caps cwe at 10%, vt at 20%,
        the multivalue/multiquery needles at 25% and fwe at 33%. The metric tests
        substring containment and ignores formatting, so a plain space join scores the
        same as RULER's numbered form while keeping the target short.
        """
        answer = " ".join(str(o) for o in outputs if str(o))
        return prompt.rstrip(), " " + answer.lstrip()

    def _encode_src(self, src_text):
        """Tokenize a prompt, keeping its LAST ``max_src_len`` tokens.

        RULER puts the question and answer_prefix at the end of the prompt, so the
        tokenizer's default right-side truncation would cut exactly what the model has to
        answer. Prediction truncates from the left too (pred/model_wrappers.py).
        Sliced here rather than by setting tokenizer.truncation_side, which would leak
        into the tokenizer that main() saves beside the checkpoint.
        """
        return self.tokenizer.encode(src_text)[-self.max_src_len:]

    def _report_copy_rate(self):
        """Log how often the target is a verbatim token subsequence of the source.

        This single number separates "this is a copy task the model can learn" from
        "this is not", and nothing in the pipeline reported it before. Measured on the
        truncated source the model actually sees, so a needle cut off by --src_len
        counts as not copyable. Sampled, since tokenising every source at 2048 tokens
        would be slow; the same sample estimates how often truncation happens.
        """
        if not self.samples:
            return
        step = max(1, len(self.samples) // 200)
        probe = self.samples[::step][:200]
        copyable = truncated = 0
        for src_text, tgt_text in probe:
            full = self.tokenizer.encode(src_text)
            truncated += len(full) > self.max_src_len
            src = full[-self.max_src_len:]
            tgt = self.tokenizer.encode(tgt_text)
            if tgt and any(src[i:i + len(tgt)] == tgt
                           for i in range(len(src) - len(tgt) + 1)):
                copyable += 1
        if truncated:
            log.warning("RulerDataset: %d of %d sampled prompts exceed --src_len %d and "
                        "lose their start (the end, with the question, is kept)",
                        truncated, len(probe), self.max_src_len)
        pct = 100.0 * copyable / len(probe)
        log.info("RulerDataset: target is a verbatim copy of the source in %.0f%% of "
                 "%d sampled examples", pct, len(probe))
        if pct < 50:
            log.warning(
                "Most targets are NOT copies of the source. The model cannot solve "
                "these by retrieval, only by memorisation -- check tokenisation"
                + (", and raise --src_len: truncation is cutting needles out."
                   if truncated else ".")
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        src_text, tgt_text = self.samples[idx]
        src_ids = self._encode_src(src_text)
        # Reserve two slots for the BOS/EOS wrapper below.
        tgt_ids = self.tokenizer.encode(tgt_text, truncation=True,
                                        max_length=max(1, self.max_tgt_len - 2))
        # Wrap the target so the shift in the training loop teaches the model both to
        # start from BOS (which is what generation feeds it) and to emit EOS (which is
        # what tells generation to stop).
        tgt_ids = [self.bos_id] + tgt_ids + [self.eos_id]
        return torch.tensor(src_ids, dtype=torch.long), \
               torch.tensor(tgt_ids, dtype=torch.long)


def ruler_collate(batch, pad_id=0):
    """Pad variable-length (src, tgt) pairs to the batch maximum."""
    src_list, tgt_list = zip(*batch)
    max_src = max(s.size(0) for s in src_list)
    max_tgt = max(t.size(0) for t in tgt_list)

    src = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src_list, tgt_list)):
        src[i, : s.size(0)] = s
        tgt[i, : t.size(0)] = t
    return src, tgt


# ------------------------------------------------------------------
# Per-epoch task score
# ------------------------------------------------------------------

# Training samples per task scored by greedy generation after every epoch (the same ones
# each epoch). 0 turns the score off; -1 scores the whole training split.
EPOCH_SCORE_SAMPLES = 500

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")


@functools.lru_cache(maxsize=None)
def _task_metric(task):
    """The metric evaluate.py applies to *task*: its synthetic.yaml family's metric_fn."""
    import importlib.util
    import yaml
    # Loaded by path: scripts/data/synthetic/constants.py has the same module name.
    spec = importlib.util.spec_from_file_location(
        "eval_synthetic_constants",
        os.path.join(_SCRIPTS_DIR, "eval", "synthetic", "constants.py"))
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    with open(os.path.join(_SCRIPTS_DIR, "synthetic.yaml")) as f:
        family = (yaml.safe_load(f).get(task) or {}).get("task")
    return constants.TASKS.get(family, {}).get("metric_fn", constants.string_match_all)


def build_score_probe(train_subset):
    """Per task, the fixed training-split indices to score each epoch (None: no score)."""
    base = getattr(train_subset, "dataset", None)
    if EPOCH_SCORE_SAMPLES == 0 or not isinstance(base, RulerDataset):
        return None
    by_task = collections.defaultdict(list)
    for i in train_subset.indices:          # random_split's seeded random order
        by_task[base.meta[i][0]].append(i)
    n = None if EPOCH_SCORE_SAMPLES < 0 else EPOCH_SCORE_SAMPLES
    return {task: idx[:n] for task, idx in sorted(by_task.items())}


@torch.no_grad()
def score_epoch(model, probe, base_ds, batch_size, device, amp_dtype):
    """Score *probe* by greedy generation the way the eval pipeline scores predictions.

    Same answer cap as run_seed_experiments.sh (longest gold answer + 16 tokens), same
    decoding as pred/model_wrappers.py, same cleaning and per-task metric as
    eval/evaluate.py. Returns ``score/<task>``, ``score/mean`` (over tasks) and
    ``score_seconds``.
    """
    t0 = time.time()
    model.eval()
    tok = base_ds.tokenizer
    out = {}
    for task, indices in probe.items():
        items = [base_ds[i] for i in indices]
        cap = max(t.size(0) - 2 for _, t in items) + 16      # tgt is BOS + answer + EOS
        preds = []
        for b in range(0, len(items), batch_size):
            src, _ = ruler_collate(items[b:b + batch_size], pad_id=base_ds.pad_id)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                ids = model.generate(src.to(device), cap, base_ds.bos_id, base_ds.eos_id)
            for row in ids[:, 1:].tolist():
                text = tok.decode(row, skip_special_tokens=True).strip()
                preds.append(re.sub(r"[\x00-\x1f]", "\n", text).strip())
        out[f"score/{task}"] = _task_metric(task)(preds, [base_ds.meta[i][1] for i in indices])
    out["score/mean"] = sum(out.values()) / len(out)
    out["score_seconds"] = time.time() - t0
    log.info("  score on training samples: %s | mean %.1f (%.0fs)",
             " | ".join(f"{task} {out[f'score/{task}']:.1f} (n={len(idx)})"
                        for task, idx in probe.items()),
             out["score/mean"], out["score_seconds"])
    return out


class ChunkedTextDataset(Dataset):
    """Slice a flat token-id list into fixed-length (src, tgt) pairs."""

    def __init__(self, token_ids, src_len: int, tgt_len: int, stride: int = 0):
        self.token_ids = token_ids
        self.src_len = src_len
        self.tgt_len = tgt_len
        self.stride = stride or src_len
        self.n_samples = max(0, (len(token_ids) - src_len - tgt_len) // self.stride)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        s = idx * self.stride
        src = self.token_ids[s : s + self.src_len]
        tgt = self.token_ids[s + self.src_len : s + self.src_len + self.tgt_len]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def tokenize_split(tokenizer, dataset_name, subset, split, max_tokens=None):
    """Download *split*, tokenize every non-empty line, return flat id list."""
    from datasets import load_dataset

    log.info("Loading %s/%s [%s] ...", dataset_name, subset, split)
    ds = load_dataset(dataset_name, subset, split=split, trust_remote_code=True)
    ids = []
    for row in ds:
        text = row.get("text", "")
        if text.strip():
            ids.extend(tokenizer.encode(text))
            if max_tokens and len(ids) >= max_tokens:
                ids = ids[:max_tokens]
                break
    log.info("  -> %s tokens", f"{len(ids):,}")
    return ids


# ------------------------------------------------------------------
# Training & evaluation loops
# ------------------------------------------------------------------

# A batch loss this far above the uniform baseline ln(vocab_size) ~= 10.8 is not a hard
# example, it is a blow-up: even a model that has learned nothing scores ln(V), and only
# confident wrongness with large logits gets past this. Reported per epoch so a spike is
# visible as a spike, rather than reaching the log only as a raised epoch average.
LOSS_SPIKE_FACTOR = 3.0

# How many recent batches the windowed loss averages over. The epoch average alone is a
# cumulative mean over thousands of batches: by mid-epoch it barely moves, so a recovery
# is invisible and one catastrophic batch keeps it pinned high for the rest of the epoch.
RECENT_WINDOW = 200

# Consecutive zero-gradient optimizer steps tolerated before the run is declared dead.
#
# Under AMP this is the terminal state of a diverged run, and it is silent: the loss is
# still finite (so the non-finite guard never fires), but the gradient scaler has backed
# off so far that fp16 gradients underflow to zero in backward. unscale_ then turns zero
# into zero, no inf is found, and scaler.step applies a ZERO update -- forever. Observed
# in practice as `gnorm 0.00` for thousands of batches at loss ~17, burning GPU on a
# model that cannot move. GradScaler only retries growing the scale every 2000 steps, so
# waiting it out is not a strategy either.
#
# 50 steps is comfortably more than any transient: a healthy run never produces two in a
# row, because a zero gradient over a whole accumulation group means every micro-batch
# underflowed.
MAX_ZERO_GRAD_STEPS = 50

# Consecutive optimizer steps skipped for a non-finite gradient (bf16/fp32) before the
# run is declared dead. An isolated bad batch is skipped and training carries on; a long
# unbroken streak means every update is being discarded, so the run cannot learn.
MAX_NONFINITE_GRAD_STEPS = 50


def run_epoch(model, loader, criterion, vocab_size, device, optimizer=None,
              scheduler=None, scaler=None, grad_clip=1.0, log_every=100, lr=0,
              accum_steps=1, amp_dtype=None, wandb_run=None, step_offset=0):
    """Run one training or validation epoch.  Pass *optimizer=None* for eval.

    If *wandb_run* is given, every ``log_every`` training batches are also logged to
    it, at wandb step ``step_offset + batch`` (the global batch count).

    ``accum_steps`` batches are accumulated before each optimizer step, so the
    effective batch size is ``batch_size * accum_steps`` at the memory cost of one
    batch. The learning-rate scheduler advances once per optimizer step, not once
    per batch.

    Returns:
        ``(mean_loss, stats)`` where *mean_loss* is the token-weighted mean over the
        finite batches and *stats* carries what the mean hides: the count of non-finite
        and spiking batches, the worst batch loss, and the last windowed mean. The
        caller logs these; a NaN batch that is silently averaged in is what turned a
        recoverable blip into an unreadable run.

    Raises:
        RuntimeError: if every batch was non-finite, which would otherwise return a
            vacuous 0.0 and read as a perfect epoch.
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_tokens = 0
    # Autocast is driven by amp_dtype, NOT by the presence of a scaler. bf16 wants
    # autocast with no scaler at all: it has fp32's exponent range, so there is nothing
    # to scale away from and no scale that could collapse.
    use_amp = amp_dtype is not None
    n_batches = len(loader)
    spike_threshold = LOSS_SPIKE_FACTOR * math.log(vocab_size)

    recent = collections.deque(maxlen=RECENT_WINDOW)   # (loss, n_tok) per finite batch
    stats = dict(n_nonfinite=0, n_spikes=0, max_loss=float("-inf"),
                 first_nonfinite_step=None, last_grad_norm=float("nan"),
                 n_opt_steps=0, n_skipped_steps=0, n_zero_grad=0,
                 scale=float("nan"))
    grad_norm = float("nan")
    zero_grad_streak = 0
    nonfinite_grad_streak = 0

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    for step, (src, tgt) in enumerate(loader, 1):
        src, tgt = src.to(device), tgt.to(device)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        # A fresh autocast context per batch; reusing one instance across the loop
        # relies on re-entrancy that is not guaranteed.
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))

        n_tok = (tgt_out != criterion.ignore_index).sum().item()
        loss_val = loss.item()

        # A non-finite batch is dropped, not averaged in. `total_loss` is a running sum,
        # so a single NaN makes every later log line, the epoch loss and the val loss NaN
        # for good -- and a NaN val loss never satisfies `val_loss < best_val`, so the run
        # goes on to finish without ever writing best.pt and the whole cell is lost.
        # Backward is skipped too: the gradients would be NaN throughout, and with AMP the
        # scaler would discard the entire accumulation group, including the batches either
        # side of this one that were perfectly fine.
        if not math.isfinite(loss_val):
            stats["n_nonfinite"] += 1
            if stats["first_nonfinite_step"] is None:
                stats["first_nonfinite_step"] = step
            if stats["n_nonfinite"] <= 5:
                pad_frac = src.eq(model.pad_token_id).float().mean().item()
                log.warning(
                    "  step %d: non-finite loss (%s), batch skipped. "
                    "src %s (%.0f%% padding), tgt %s, logits finite=%s",
                    step, loss_val, tuple(src.shape), 100 * pad_frac, tuple(tgt.shape),
                    bool(torch.isfinite(logits).all()),
                )
            del logits, loss
            continue

        total_loss += loss_val * n_tok
        total_tokens += n_tok
        recent.append((loss_val, n_tok))
        if loss_val > stats["max_loss"]:
            stats["max_loss"] = loss_val
        if loss_val > spike_threshold:
            stats["n_spikes"] += 1
            if stats["n_spikes"] <= 5:
                log.warning("  step %d: loss %.1f is %.0fx the uniform baseline %.2f",
                            step, loss_val, loss_val / math.log(vocab_size),
                            math.log(vocab_size))

        if is_train:
            # Scale down so accumulated gradients average rather than sum.
            scaled_loss = loss / accum_steps
            if scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_last_batch = step == n_batches
            if step % accum_steps == 0 or is_last_batch:
                if scaler:
                    scaler.unscale_(optimizer)
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    # GradScaler halves its scale exactly when unscale_ found a non-finite
                    # gradient, and that is also when it skips the step -- so comparing the
                    # scale across update() is how a skipped step is detected without
                    # touching private attributes.
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    stats["scale"] = scaler.get_scale()
                    if stats["scale"] < scale_before:
                        stats["n_skipped_steps"] += 1
                else:
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    # bf16/fp32 have no GradScaler to skip a non-finite gradient, and
                    # clipping does not remove one: it scales an inf entry by 0, giving
                    # NaN, and a single AdamW step then writes NaN into the weights, after
                    # which every batch is non-finite for the rest of the run. Skip the
                    # update instead, as GradScaler does for fp16.
                    if torch.isfinite(grad_norm):
                        optimizer.step()
                        nonfinite_grad_streak = 0
                    else:
                        stats["n_skipped_steps"] += 1
                        nonfinite_grad_streak += 1
                        if stats["n_skipped_steps"] <= 5:
                            log.warning("  step %d: gradient norm is %s (loss %.4f); "
                                        "optimizer step skipped.", step,
                                        float(grad_norm), loss_val)
                        if nonfinite_grad_streak >= MAX_NONFINITE_GRAD_STEPS:
                            raise RuntimeError(
                                f"{nonfinite_grad_streak} consecutive optimizer steps had "
                                f"a non-finite gradient norm, so every update is being "
                                f"skipped and the model is not training. Stopping "
                                f"instead of burning the time limit; lower --lr."
                            )
                grad_norm = float(grad_norm)
                stats["last_grad_norm"] = grad_norm
                stats["n_opt_steps"] += 1

                # A zero gradient over an entire accumulation group is not a small
                # gradient, it is arithmetic that produced nothing -- see
                # MAX_ZERO_GRAD_STEPS. Fail here rather than let the job run to its time
                # limit applying zero updates.
                if grad_norm == 0.0:
                    stats["n_zero_grad"] += 1
                    zero_grad_streak += 1
                    if zero_grad_streak == 1:
                        log.warning(
                            "  step %d: gradient norm is exactly 0 (loss %.4f, scaler "
                            "scale %s). If this persists the scaler has collapsed and no "
                            "learning is happening.", step, loss_val, stats["scale"])
                    if zero_grad_streak >= MAX_ZERO_GRAD_STEPS:
                        raise RuntimeError(
                            f"{zero_grad_streak} consecutive optimizer steps had a "
                            f"gradient norm of exactly 0 while the loss was "
                            f"{loss_val:.4f} (scaler scale {stats['scale']}). The "
                            f"gradient scaler has backed off far enough that gradients "
                            f"underflow to zero, so every step is a no-op. Training "
                            f"cannot recover; stopping instead of burning the time limit."
                        )
                else:
                    zero_grad_streak = 0
                optimizer.zero_grad(set_to_none=True)
                if scheduler:
                    scheduler.step()

            if step % log_every == 0:
                avg = total_loss / max(total_tokens, 1)
                # The windowed mean is what says whether the model is learning NOW. The
                # cumulative one is kept beside it because it is what the epoch summary
                # and early stopping use, and seeing the two diverge is the signal that
                # something early in the epoch is still dominating the average.
                win_tok = sum(t for _, t in recent)
                win = sum(l * t for l, t in recent) / max(win_tok, 1)
                cur_lr = scheduler.get_last_lr()[0] if scheduler else lr
                log.info(
                    "  step %5d/%d | loss %.4f (last %d: %.4f) | ppl %7.1f | "
                    "gnorm %.2f | lr %.2e%s",
                    step, n_batches, avg, len(recent), win, math.exp(min(win, 20)),
                    grad_norm, cur_lr,
                    # %g, not %.0f: a collapsing scale passes through 0.5, 0.25, ...
                    # and %.0f printed every one of those as "0".
                    (f" | scale {stats['scale']:g}"
                     if math.isfinite(stats["scale"]) else "")
                    + (f" | {stats['n_skipped_steps']} step(s) skipped"
                       if stats["n_skipped_steps"] else "")
                    + (f" | SKIPPED {stats['n_nonfinite']} non-finite batch(es)"
                       if stats["n_nonfinite"] else ""),
                )
                if wandb_run is not None:
                    wandb_run.log({"train/loss_window": win, "train/loss_epoch_avg": avg,
                                   "train/ppl_window": math.exp(min(win, 20)),
                                   "train/grad_norm": grad_norm, "train/lr": cur_lr,
                                   "train/nonfinite_batches": stats["n_nonfinite"]},
                                  step=step_offset + step)

    if total_tokens == 0:
        raise RuntimeError(
            f"every one of the {n_batches} batches in this epoch produced a non-finite "
            f"loss; there is nothing to average and training cannot continue."
        )
    stats["recent_loss"] = (sum(l * t for l, t in recent)
                            / max(sum(t for _, t in recent), 1))
    return total_loss / max(total_tokens, 1), stats


# ------------------------------------------------------------------
# Data builder
# ------------------------------------------------------------------

def build_dataloaders(args, tokenizer, pad_id, tasks=None):
    """Return (train_loader, val_loader) based on ``args.data_format``.

    *tasks* restricts RULER data to those task directories (see :class:`RulerDataset`).
    """
    if args.data_format == "ruler":
        train_ds = RulerDataset(args.data_dir, tokenizer,
                                max_src_len=args.src_len, max_tgt_len=args.tgt_len,
                                tasks=tasks)
        # Use 10 % of samples as validation (deterministic split)
        n_val = max(1, len(train_ds) // 10)
        n_train = len(train_ds) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            train_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(args.seed),
        )
        # functools.partial, not a lambda: with num_workers > 0 the collate_fn is
        # pickled to the worker processes, and a local lambda cannot be pickled under
        # the spawn start method (the default on macOS; Linux forks, so this only
        # shows up off-cluster).
        collate = functools.partial(ruler_collate, pad_id=pad_id)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, pin_memory=True,
                                  collate_fn=collate)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                num_workers=args.workers, pin_memory=True,
                                collate_fn=collate)
    else:  # text
        train_ids = tokenize_split(tokenizer, args.dataset, args.dataset_subset,
                                   "train", args.max_train_tokens)
        val_ids = tokenize_split(tokenizer, args.dataset, args.dataset_subset,
                                 "validation", args.max_train_tokens // 10)
        train_ds = ChunkedTextDataset(train_ids, args.src_len, args.tgt_len)
        val_ds = ChunkedTextDataset(val_ids, args.src_len, args.tgt_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                num_workers=args.workers, pin_memory=True)

    log.info("Samples: train=%d  val=%d", len(train_ds), len(val_ds))
    return train_loader, val_loader


# ------------------------------------------------------------------
# Tokenizer and model
# ------------------------------------------------------------------

def build_tokenizer(name):
    """Load *name* and give it a dedicated pad token and a BOS token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)

    # GPT-2 ships no pad token. Aliasing pad to EOS (the previous behaviour) makes the
    # pad id, the BOS id and the EOS id all the same token -- and since the loss ignores
    # the pad id, the model could never be taught to emit EOS and so never learned to
    # stop. Add a dedicated pad token instead.
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError(
            "pad_token_id must differ from eos_token_id, otherwise the loss ignores "
            "every EOS and the model cannot learn to stop generating."
        )
    return tokenizer


def build_model_from_args(args, vocab_size, pad_id):
    """Build ``args.model`` from the flags added by :func:`add_model_args`."""
    # Sizes are fixed in tmodel/models.py. max_len is the one thing
    # the data dictates: by default the longest prompt + answer the loaders produce.
    return build_model(
        args.model, vocab_size, pad_id,
        mask_spec=args.encoder_mask,
        pe=args.pe,
        max_len=args.max_len or args.src_len + args.tgt_len,
        dropout=args.dropout,
    )


def build_optimizer(args, model, n_batches, epochs, warmup=None):
    """Return ``(optimizer, scheduler, warmup)`` for *epochs* of *n_batches* each.

    *warmup* defaults to ``min(--warmup_steps, total_steps // 10)``. A stage that
    continues another (train_full.py after train_start.py) passes the earlier stage's
    value instead, because the inverse-sqrt decay depends on it and a different value
    would make the learning rate jump at the switch.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay, betas=(0.9, 0.98))
    # The scheduler counts optimizer steps, not batches, so accumulation divides it.
    steps_per_epoch = math.ceil(n_batches / args.grad_accum)
    total_steps = steps_per_epoch * epochs
    if warmup is None:
        warmup = min(args.warmup_steps, total_steps // 10)
    log.info(
        "Schedule: %d batches/epoch | accum %d -> %d steps/epoch | %d total | warmup %d "
        "| effective batch %d",
        n_batches, args.grad_accum, steps_per_epoch, total_steps, warmup,
        args.batch_size * args.grad_accum,
    )
    # Inverse square root (transformers' implementation, with its defaults): linear
    # warmup to --lr over `warmup` steps, then lr = peak * sqrt(warmup / step). It does
    # not depend on total_steps, so an early stop never cuts a schedule short.
    from transformers import get_inverse_sqrt_schedule
    scheduler = get_inverse_sqrt_schedule(optimizer, num_warmup_steps=warmup)
    return optimizer, scheduler, warmup


def resolve_precision(args, device):
    """Return ``(amp_dtype, scaler)`` for --bf16 / --fp16; ``amp_dtype`` None is fp32.

    bf16 is preferred and is what --bf16 selects: it carries fp32's exponent range (max
    ~3.4e38 against fp16's 65504), so neither activations nor intermediates in the
    attention backward overflow, and it needs no GradScaler.

    That last point is the one that matters here. GradScaler responds to ANY non-finite
    gradient by halving its scale, but it only grows back after 2000 CONSECUTIVE clean
    steps -- so a sustained non-finite rate above 1/2000 = 0.05% drives the scale
    monotonically to zero, after which fp16 gradients underflow and every optimizer
    step becomes a no-op. Observed here: 4 skips/epoch took the scale from 65536 to
    below 1 in four epochs, at which point a run sitting at ppl 1.7 came apart. Worse,
    halving cannot fix a non-finite gradient that is not a scaling overflow, and at
    scale 2 a final gradient would have to exceed 32,752 to be one.
    """
    amp_dtype = None
    if args.bf16 and args.fp16:
        raise ValueError("pass --bf16 or --fp16, not both")
    if device.type != "cuda":
        if args.bf16 or args.fp16:
            log.warning("Mixed precision requested but no CUDA device; running fp32.")
    elif args.bf16:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "--bf16 requested but this GPU does not support bfloat16. Use --fp16, "
                "and watch the per-epoch 'amp:' line for a falling scaler scale."
            )
        amp_dtype = torch.bfloat16
    elif args.fp16:
        amp_dtype = torch.float16
    # A scaler is needed for fp16 only. Under bf16 it would be a no-op at best and a
    # source of the collapse above at worst.
    scaler = (torch.cuda.amp.GradScaler() if amp_dtype is torch.float16 else None)
    log.info("Precision: %s",
             "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", ""))
    return amp_dtype, scaler


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main(args, wandb_run=None, init_state=None):
    """Train. *wandb_run*, if given, receives step, epoch and summary metrics.

    *init_state*, if given, is a ``starter.pt`` dict from train_start.py: training
    continues its model weights, AdamW state and learning-rate schedule instead of
    starting fresh. train_full.py checks that the two stages are compatible.
    """
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ---- tokenizer ------------------------------------------------
    tokenizer = build_tokenizer(args.tokenizer)
    # NOTE: len(tokenizer) counts added special tokens; tokenizer.vocab_size does not.
    # The embedding must be sized from the former or the new pad id is out of range.
    vocab_size = len(tokenizer)
    pad_id = tokenizer.pad_token_id
    log.info(
        "Tokenizer: vocab=%d pad=%d bos=%d eos=%d",
        vocab_size, pad_id, tokenizer.bos_token_id, tokenizer.eos_token_id,
    )

    # ---- model ----------------------------------------------------
    model = build_model_from_args(args, vocab_size, pad_id)
    if init_state is not None:
        model.load_state_dict(init_state["model"])
        log.info("Continuing from the starter stage: %d epoch(s) on %s, %d optimizer "
                 "steps, final val_loss %.4f",
                 init_state["starter_epochs"], ", ".join(init_state["starter_tasks"]),
                 init_state["scheduler"]["last_epoch"], init_state["val_loss"])
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("Model: %.1fM params | %s", n_params, model.description)
    if wandb_run is not None:
        wandb_run.config.update(dict(description=model.description, vocab_size=vocab_size,
                                     n_params=round(n_params * 1e6)))
        wandb_run.summary["n_params_M"] = n_params

    # ---- data -----------------------------------------------------
    train_loader, val_loader = build_dataloaders(args, tokenizer, pad_id, tasks=args.tasks)

    # ---- optimiser ------------------------------------------------
    optimizer, scheduler, _ = build_optimizer(
        args, model, len(train_loader), args.epochs,
        warmup=init_state["warmup"] if init_state is not None else None)
    if init_state is not None:
        # One continuous run: the AdamW moments and the schedule's step count carry
        # over, so the switch is a change of data and nothing else.
        optimizer.load_state_dict(init_state["optimizer"])
        scheduler.load_state_dict(init_state["scheduler"])
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    # Sanity-check the initialisation before spending hours on it. An untrained model
    # predicts roughly uniformly over the vocabulary, so its loss must start near
    # ln(vocab_size). A much larger value means the output logits are badly scaled --
    # which costs most of the training budget to undo and is invisible in the logs,
    # because perplexity saturates at exp(20) and then reads as a frozen constant.
    expected = math.log(vocab_size)
    src0, tgt0 = next(iter(train_loader))
    model.eval()
    with torch.no_grad():
        logits0 = model(src0.to(device), tgt0[:, :-1].to(device))
        init_loss = criterion(logits0.reshape(-1, vocab_size),
                              tgt0[:, 1:].reshape(-1).to(device)).item()
    model.train()
    log.info("Initial loss %.2f (expected ~%.2f for a uniform model over %d tokens)",
             init_loss, expected, vocab_size)
    if wandb_run is not None:
        wandb_run.summary["init_loss"] = init_loss
    if init_loss > 3 * expected:
        log.warning(
            "Initial loss is %.0fx the uniform baseline. The model is badly "
            "initialised; training will mostly undo this rather than learn the task.",
            init_loss / expected,
        )

    amp_dtype, scaler = resolve_precision(args, device)
    use_amp = amp_dtype is not None

    # ---- output dir -----------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    # Save the tokenizer beside the checkpoint. It carries the added pad token, so
    # rebuilding it from the bare model name at inference would give a different
    # vocabulary size and a different pad id.
    tokenizer.save_pretrained(args.output_dir)

    # Recorded in every checkpoint so the prediction path can rebuild the model exactly
    # rather than re-deriving these from a tokenizer it constructed independently.
    token_config = dict(
        vocab_size=vocab_size,
        pad_token_id=pad_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # ---- train ----------------------------------------------------
    best_val = float("inf")
    best_epoch = 0
    stale = 0            # consecutive epochs without a meaningful val improvement
    stop_reason = "epoch cap"
    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    # Continuing a curriculum stage: its wandb steps continue the earlier stages', which
    # logged to the same wandb run (train_start.py saves where it stopped).
    step_base = init_state.get("wandb_step", 0) if init_state is not None else 0
    score_probe = build_score_probe(train_loader.dataset)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_stats = run_epoch(
            model, train_loader, criterion, vocab_size, device,
            optimizer=optimizer, scheduler=scheduler,
            scaler=scaler,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip, log_every=args.log_every,
            lr=args.lr, accum_steps=args.grad_accum,
            wandb_run=wandb_run, step_offset=step_base + (epoch - 1) * len(train_loader))
        with torch.no_grad():
            val_loss, val_stats = run_epoch(model, val_loader, criterion,
                                            vocab_size, device)
        elapsed = time.time() - t0

        train_ppl = math.exp(min(train_loss, 20))
        val_ppl = math.exp(min(val_loss, 20))
        log.info("Epoch %d/%d | train %.4f (ppl %.1f) | val %.4f (ppl %.1f) | %.0fs",
                 epoch, args.epochs, train_loss, train_ppl, val_loss, val_ppl, elapsed)
        # The epoch mean is a mean: it cannot distinguish a model sitting at loss 38
        # from one training normally at 3 with a handful of catastrophic batches early
        # on, and those call for opposite responses. Print what separates them.
        log.info("  train: last %d batches %.4f | worst batch %.1f | %d spike(s) | "
                 "%d non-finite batch(es) skipped%s",
                 RECENT_WINDOW, train_stats["recent_loss"], train_stats["max_loss"],
                 train_stats["n_spikes"], train_stats["n_nonfinite"],
                 f" (first at step {train_stats['first_nonfinite_step']})"
                 if train_stats["n_nonfinite"] else "")
        # AMP health, separate from loss health. A rising skip count with a falling scale
        # is the scaler backing off, which precedes the zero-gradient collapse; both are
        # invisible in the loss, which stays finite throughout.
        if use_amp:
            # Under bf16 there is no scale to report, but the skipped/zero-gradient
            # counts still matter: they are now the only way a non-finite gradient shows
            # up at all, since nothing backs off in response to one.
            scale_note = (f" | scaler scale {train_stats['scale']:g}"
                          if math.isfinite(train_stats["scale"]) else "")
            log.info("  amp: %d optimizer step(s), %d skipped for non-finite grads "
                     "(%.2f%%), %d with zero gradient%s",
                     train_stats["n_opt_steps"], train_stats["n_skipped_steps"],
                     100.0 * train_stats["n_skipped_steps"] / max(train_stats["n_opt_steps"], 1),
                     train_stats["n_zero_grad"], scale_note)
        if val_stats["n_nonfinite"]:
            log.warning("  val: %d non-finite batch(es) excluded from val_loss; the "
                        "checkpoint decision below is made on the rest",
                        val_stats["n_nonfinite"])

        # Checkpoint. Weights only by default: the optimizer state is roughly twice
        # the size of the weights again, and nothing reads it back -- there is no
        # resume path, and prediction needs only the weights plus the token config.
        ckpt = dict(epoch=epoch, model=model.state_dict(), val_loss=val_loss,
                    args=vars(args), **token_config)
        if args.save_optimizer:
            ckpt["optimizer"] = optimizer.state_dict()

        # last.pt is not read by anything downstream; prediction loads best.pt.
        if args.save_last:
            torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
        # Two separate questions, deliberately not conflated:
        #   * is this the best model so far?          -> any improvement, checkpoint it
        #   * has training stopped making progress?   -> improvement must beat min_delta,
        #                                                so noise does not reset patience
        prev_best = best_val
        # Belt and braces. run_epoch already drops non-finite batches, so val_loss
        # should be finite; if it is not, say so, because `NaN < best_val` is False and
        # the run would otherwise sail on to completion having never written best.pt --
        # a silent total loss of the cell, discovered only when prediction cannot find
        # a checkpoint to load.
        if not math.isfinite(val_loss):
            log.error("  val_loss is %s; no checkpoint can be selected this epoch",
                      val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))
            log.info("  * new best checkpoint (val_loss=%.4f)", val_loss)

        if val_loss < prev_best - args.early_stop_min_delta:
            stale = 0
        else:
            stale += 1

        record = dict(epoch=epoch, train_loss=train_loss,
                      train_ppl=train_ppl, val_loss=val_loss,
                      val_ppl=val_ppl, stale=stale,
                      train_recent_loss=train_stats["recent_loss"],
                      train_max_batch_loss=train_stats["max_loss"],
                      train_spikes=train_stats["n_spikes"],
                      train_nonfinite=train_stats["n_nonfinite"],
                      val_nonfinite=val_stats["n_nonfinite"],
                      opt_steps=train_stats["n_opt_steps"],
                      skipped_steps=train_stats["n_skipped_steps"],
                      zero_grad_steps=train_stats["n_zero_grad"],
                      scaler_scale=train_stats["scale"])
        if score_probe:
            record.update(score_epoch(model, score_probe, train_loader.dataset.dataset,
                                      args.batch_size, device, amp_dtype))
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if wandb_run is not None:
            # Same record as metrics.jsonl, at the step of this epoch's last batch.
            wandb_run.log({f"epoch/{k}": v for k, v in record.items()}
                          | {"epoch/seconds": elapsed},
                          step=step_base + epoch * len(train_loader))
            wandb_run.summary.update(dict(best_val_loss=best_val, best_epoch=best_epoch))

        if args.early_stop_patience > 0 and stale >= args.early_stop_patience:
            # The floor exists because "flat" does not always mean "finished". An arm
            # whose retrieval circuit has not formed yet sits at the answer-prior loss
            # for a long stretch and then drops sharply; absolute positional encodings
            # do exactly this at long context. Stopping during that stretch would
            # record a converged-looking failure that is really a premature halt.
            if epoch < args.early_stop_min_epochs:
                log.info("  (val flat for %d epochs, but below the %d-epoch floor; "
                         "continuing)", stale, args.early_stop_min_epochs)
            else:
                stop_reason = (f"val loss flat for {stale} epochs "
                               f"(min_delta={args.early_stop_min_delta})")
                log.info("Early stop at epoch %d: %s", epoch, stop_reason)
                break

    log.info("Done (%s). Best val_loss=%.4f at epoch %d/%d  Saved to %s",
             stop_reason, best_val, best_epoch, args.epochs, args.output_dir)
    if best_epoch == 0:
        raise RuntimeError(
            "no checkpoint was ever written: val loss never improved on its initial "
            "value of +inf, which means every epoch's val loss was non-finite. "
            "Prediction would fail later with a missing best.pt; failing here instead."
        )
    # A marker that training RAN TO COMPLETION, as opposed to a checkpoint merely
    # existing. best.pt is rewritten at every improvement, so a job killed mid-training
    # leaves one behind too -- and reusing that to skip training would silently evaluate
    # an undertrained model. Written last, so it can only exist if the loop finished.
    complete = dict(best_val_loss=best_val, best_epoch=best_epoch,
                    epochs_run=epoch, epoch_cap=args.epochs, stop_reason=stop_reason)
    with open(os.path.join(args.output_dir, "TRAINING_COMPLETE.json"), "w") as f:
        json.dump(complete, f, indent=2)
    if wandb_run is not None:
        wandb_run.summary.update(complete)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def add_model_args(p):
    """Model flags."""
    g = p.add_argument_group("model")
    g.add_argument("--model", choices=MODEL_TYPES, default="transformer_mask",
                   help="transformer_mask: encoder-decoder with per-head C/F encoder "
                        "masks and no positional encoding. alibi: encoder-decoder "
                        "with the ALiBi attention bias. roformer: decoder-only "
                        "with RoPE. See tmodel/models.py.")
    g.add_argument("--encoder_mask", default="B",
                   help="transformer_mask only. Per-head encoder mask spec: one code "
                        "per attention head, e.g. CCCCFFFF for four causal and four "
                        "future-only heads. A single code (B/C/F) applies to every "
                        "head. The model has 8 heads. The decoder is always causal.")
    g.add_argument("--pe", default="none", choices=PE_TYPES,
                   help="transformer_mask only. 'sinusoidal' adds the sinusoidal encoding "
                        "of 'Attention Is All You Need' (torch_geometric) to the encoder "
                        "and decoder inputs; 'none' leaves position to the masks.")
    g.add_argument("--dropout", type=float, default=None,
                   help="Override every dropout rate in the model (attention included). "
                        "Default: each library's own (0.1 for all three).")
    g.add_argument("--max_len", type=int, default=None,
                   help="roformer only: longest prompt + answer the model accepts. "
                        "Default --src_len + --tgt_len. Set it to the longest EVAL length "
                        "+ --tgt_len if the model will be evaluated on longer prompts.")
    # No size flags: transformer_mask and alibi use their library's default sizes
    # (nn.Transformer, ALiBiConfig); roformer is sized to match transformer_mask.
    # All tie their embeddings. See tmodel/models.py.


def build_parser():
    """All train.py flags. train_wandb.py extends this with its wandb flags."""
    p = argparse.ArgumentParser(description="Train a tmodel model")
    add_model_args(p)

    # Data
    g = p.add_argument_group("data")
    g.add_argument("--data_format", default="ruler", choices=["ruler", "text"],
                   help="'ruler' = JSONL from data/prepare.py; 'text' = HF dataset")
    g.add_argument("--data_dir", default=None,
                   help="Root dir with RULER JSONL files (for --data_format ruler)")
    g.add_argument("--tasks", nargs="+", default=None,
                   help="RULER task directories under --data_dir to train on; each must "
                        "exist. Default: every task found. One data root can then serve "
                        "several task lists, e.g. the starter and full curriculum stages.")
    g.add_argument("--tokenizer", default="gpt2")
    g.add_argument("--dataset", default="wikitext",
                   help="HuggingFace dataset name (for --data_format text)")
    g.add_argument("--dataset_subset", default="wikitext-103-raw-v1")
    g.add_argument("--src_len", type=int, default=2048,
                   help="Max encoder input length (tokens)")
    g.add_argument("--tgt_len", type=int, default=128,
                   help="Max decoder target length (tokens)")
    g.add_argument("--max_train_tokens", type=int, default=50_000_000,
                   help="Cap on training tokens (for --data_format text)")

    # Training
    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=10)
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--early_stop_patience", type=int, default=0,
                   help="Stop after this many consecutive epochs without a val-loss "
                        "improvement larger than --early_stop_min_delta. 0 disables it, "
                        "and training runs to --epochs.")
    g.add_argument("--early_stop_min_delta", type=float, default=1e-2,
                   help="An improvement smaller than this counts as no improvement, so "
                        "epoch-to-epoch noise does not keep resetting the patience "
                        "counter.")
    g.add_argument("--early_stop_min_epochs", type=int, default=14,
                   help="Never stop before this epoch, however flat val loss looks. An "
                        "arm whose retrieval circuit has not formed yet sits at the "
                        "answer-prior loss for a long stretch before dropping sharply; "
                        "stopping there would record a premature halt as convergence.")
    g.add_argument("--grad_accum", type=int, default=1,
                   help="Batches to accumulate before each optimizer step. Effective "
                        "batch size is batch_size * grad_accum.")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--warmup_steps", type=int, default=1000)
    g.add_argument("--fp16", action="store_true",
                   help="Mixed precision in float16, with a GradScaler. Prefer --bf16: "
                        "fp16's 65504 ceiling makes the scaler back off, and it only "
                        "recovers after 2000 consecutive clean steps, so a sustained "
                        "non-finite rate above 0.05%% drives the scale to zero and "
                        "training silently becomes a no-op.")
    g.add_argument("--bf16", action="store_true",
                   help="Mixed precision in bfloat16 (no GradScaler needed). Requires a "
                        "GPU with bf16 support; Ampere and later, including H100.")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--log_every", type=int, default=100)

    # Output
    p.add_argument("--output_dir", required=True)
    p.add_argument("--save_optimizer", action="store_true",
                   help="Include AdamW state in the checkpoint. Roughly triples its "
                        "size and is only useful for resuming training, which this "
                        "pipeline does not do.")
    p.add_argument("--save_last", action="store_true",
                   help="Also write last.pt each epoch. Nothing downstream reads it; "
                        "prediction loads best.pt.")
    return p


def parse_args():
    return build_parser().parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
