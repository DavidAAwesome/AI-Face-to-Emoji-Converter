"""Per-class calibration: make under-predicted expressions (sad, fear, ...) easier to trigger.

The classifier's scores are shifted by a per-class bias, ``probs ~ softmax(log(p) + bias)``.
The biases are tuned on the validation split to maximise macro-F1 (every expression
counts equally, so rare and hard classes are not drowned out by happy/neutral), then
checked once on the untouched test split. The result is saved next to the checkpoint
as ``<checkpoint>.calibration.json``; ExpressionPipeline loads it automatically
(disable with ``python app.py --no-calibration``).

Example:
    python calibrate.py --data data/fer2013 [--checkpoint checkpoints/best_model.pt]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from emoji_converter.config import DEFAULT_CHECKPOINT
from emoji_converter.data import load_splits
from emoji_converter.model import load_checkpoint
from evaluate import predict

GRID = np.round(np.arange(-1.5, 1.51, 0.1), 2)


def calibration_path(checkpoint):
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.stem + ".calibration.json")


def apply_bias(probs, bias):
    logits = np.log(np.clip(probs, 1e-8, 1)) + bias
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_bias(probs, labels, n_classes, rounds=4, keep_up=()):
    """Coordinate ascent on per-class log-biases to maximise macro-F1.

    Classes in `keep_up` are never made less likely than the other classes' average.
    """
    log_p = np.log(np.clip(probs, 1e-8, 1))
    bias = np.zeros(n_classes)
    score = lambda b: f1_score(labels, (log_p + b).argmax(1), average="macro")
    best = score(bias)
    for _ in range(rounds):
        improved = False
        for c in range(n_classes):
            for v in GRID:
                trial = bias.copy()
                trial[c] = v
                others = np.delete(trial, list(keep_up)).mean() if keep_up else 0.0
                if any(trial[k] < others for k in keep_up):
                    continue
                s = score(trial)
                if s > best + 1e-6:
                    best, bias, improved = s, trial, True
        if not improved:
            break
    return bias - bias.mean(), best


def table(name, labels, probs, classes):
    pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(labels, pred, labels=range(len(classes)), zero_division=0)
    print(f"\n{name}: accuracy {np.mean(pred == labels):.3f}, macro-F1 {f.mean():.3f}")
    print("  " + " ".join(f"{c:>9s}" for c in ["", *classes]))
    for row_name, row in (("recall", r), ("precision", p), ("F1", f)):
        print("  " + f"{row_name:>9s}" + " ".join(f"{v:9.2f}" for v in row))
    return {"accuracy": float(np.mean(pred == labels)), "macro_f1": float(f.mean()),
            "recall": dict(zip(classes, map(float, r))), "precision": dict(zip(classes, map(float, p)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="fer2013.csv or a folder with train/ and test/")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--merge", nargs="*", default=[], help="same --merge used for training, if any")
    ap.add_argument("--boost", nargs="*", default=["sad", "fear", "disgust"],
                    help="classes that may only be made easier to trigger (default: sad fear disgust; "
                         "pass --boost with nothing after it for plain macro-F1 tuning)")
    args = ap.parse_args()

    model, meta = load_checkpoint(args.checkpoint)
    splits, classes = load_splits(args.data, merge=args.merge)
    if classes != meta["classes"]:
        raise SystemExit(f"Dataset classes {classes} do not match the checkpoint's {meta['classes']}")

    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]
    val_p = predict(model, val_x, meta["input_size"], "cpu")
    test_p = predict(model, test_x, meta["input_size"], "cpu")

    keep_up = [classes.index(c) for c in args.boost if c in classes]
    bias, val_f1 = fit_bias(val_p, val_y, len(classes), keep_up=keep_up)
    print("Per-class bias (added to log-probabilities):")
    print("  " + ", ".join(f"{c} {b:+.2f}" for c, b in zip(classes, bias)))
    print(f"Validation macro-F1: {f1_score(val_y, val_p.argmax(1), average='macro'):.3f} -> {val_f1:.3f}")

    before = table("Test set, before calibration", test_y, test_p, classes)
    after = table("Test set, after calibration", test_y, apply_bias(test_p, bias), classes)

    out = calibration_path(args.checkpoint)
    out.write_text(json.dumps({"classes": classes, "bias": [float(b) for b in bias],
                               "fitted_on": "validation split, maximising macro-F1",
                               "boosted": [classes[k] for k in keep_up],
                               "test_before": before, "test_after": after}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
