"""Train a tmodel model with Weights & Biases tracking.

Takes every ``train.py`` flag plus the wandb flags below, opens one wandb run, and
trains into it. ``train.py`` does the training; the run receives

* every ``--log_every`` batches: ``train/loss_window``, ``train/loss_epoch_avg``,
  ``train/ppl_window``, ``train/grad_norm``, ``train/lr``, ``train/nonfinite_batches``
* every epoch: ``epoch/*``, the same record ``train.py`` writes to ``metrics.jsonl``
  (train/val loss and perplexity, spikes, skipped and zero-gradient steps, ...)
* in the summary: parameter count, initial loss, best val loss and epoch, stop reason.

The wandb step is the global training-batch count, so step and epoch metrics share
one x-axis.

``--stage starter`` / ``mid`` / ``full`` run the curriculum stages (``train_start.py``,
``train_start.py --init_from``, ``train_full.py``) instead. Give every stage of one
curriculum the same ``--run_id`` and they all log to that one wandb run: each stage
resumes it, and its steps continue where the previous stage stopped (the checkpoint
carries the step), so the ``train/*`` curves run unbroken across the switches. Per
epoch the starter stage logs ``starter/*``, the mid stage ``mid/*`` and the full stage
``epoch/*``; ``stage/<name>`` in the config records each stage's tasks and epochs.
Without ``--run_id`` each stage is its own run, with the step restarting at 0.

Usage
-----
    wandb login        # once per machine (or export WANDB_API_KEY)

    python train_wandb.py --model transformer_mask --pe sinusoidal --encoder_mask CCCCFFFF \\
        --data_dir experiments/train_data --output_dir experiments/tm_sin_CCCCFFFF_s42 \\
        --seed 42 --group seed_sweep
    python train_wandb.py --model alibi --data_dir ... --output_dir ... --mode offline
"""

import argparse

import wandb

import train
import train_full
import train_start

WANDB_FLAGS = ("project", "entity", "group", "tags", "run_name", "mode", "run_id")

# --stage picks the entry point and the extra flags it takes. "scratch" is a plain
# train.py run; "starter", "mid" and "full" are the curriculum stages, which share one
# wandb run when given the same --run_id.
STAGES = {
    "scratch": (train.main, None),
    "starter": (train_start.main, train_start.add_starter_args),
    "mid":     (train_start.main, train_start.add_starter_args),   # with --init_from
    "full":    (train_full.main, train_full.add_full_args),
}


def default_run_name(args):
    """Model, plus pe and mask for transformer_mask, plus the seed, plus the stage when
    the stage is a run of its own (no shared --run_id)."""
    if args.model == "transformer_mask":
        name = f"transformer_mask-pe{args.pe}-enc{args.encoder_mask}-s{args.seed}"
    else:
        name = f"{args.model}-s{args.seed}"
    own_run = args.stage in ("starter", "mid") and args.run_id is None
    return name + (f"-{args.stage}" if own_run else "")


def stage_summary(args):
    """The tasks and epoch count of this stage, kept apart per stage in the run config."""
    if args.stage in ("starter", "mid"):
        return dict(tasks=list(args.starter_tasks), epochs=args.starter_epochs)
    return dict(tasks=list(args.tasks or []), epochs=args.epochs)


def run_config(args):
    """Every train.py flag, minus the wandb ones and those this model does not use."""
    config = {k: v for k, v in vars(args).items() if k not in WANDB_FLAGS}
    if args.model != "transformer_mask":
        config.pop("encoder_mask")   # only transformer_mask has these two
        config.pop("pe")
    return config


def parse_args():
    # --stage first: it decides which flags the rest of the command line may carry.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--stage", choices=STAGES, default="scratch")
    stage = pre.parse_known_args()[0].stage

    p = train.build_parser()
    p.description = "Train a tmodel model with wandb tracking"
    p.add_argument("--stage", choices=STAGES, default="scratch",
                   help="scratch: train.py from scratch. starter / mid / full: the "
                        "curriculum stages (train_start.py, train_start.py --init_from, "
                        "train_full.py).")
    add_stage_args = STAGES[stage][1]
    if add_stage_args is not None:
        add_stage_args(p)
    g = p.add_argument_group("wandb")
    g.add_argument("--project", default="Ruler_nopos")
    g.add_argument("--entity", default=None, help="wandb team or user; default is yours.")
    g.add_argument("--group", default=None, help="Group runs together in the UI, e.g. one sweep.")
    g.add_argument("--tags", nargs="*", default=None)
    g.add_argument("--run_name", default=None,
                   help="Default: model, pe and mask (transformer_mask), and seed.")
    g.add_argument("--mode", default="online", choices=["online", "offline", "disabled"],
                   help="offline writes the run locally for a later `wandb sync`.")
    g.add_argument("--run_id", default=None,
                   help="Log to the wandb run with this id, resuming it if it exists. Give "
                        "all curriculum stages of one model the same id to collate them "
                        "into one run.")
    return p.parse_args()


def main():
    args = parse_args()
    # Leaving the block finishes the run; if training raises, wandb marks it failed
    # and the exception still propagates, so the job exits non-zero.
    shared = args.run_id is not None
    with wandb.init(project=args.project, entity=args.entity, group=args.group,
                    name=args.run_name or default_run_name(args), tags=args.tags,
                    job_type="curriculum" if shared else args.stage, mode=args.mode,
                    id=args.run_id, resume="allow" if shared else None) as run:
        # A resumed run already holds the earlier stages' config, and some values differ
        # by stage (tasks, epochs), which wandb refuses to change without this flag. The
        # top level ends up as the last stage's settings; stage/<name> keeps every stage's.
        run.config.update(run_config(args), allow_val_change=True)
        run.config.update({f"stage/{args.stage}": stage_summary(args)}, allow_val_change=True)
        STAGES[args.stage][0](args, wandb_run=run)


if __name__ == "__main__":
    main()
