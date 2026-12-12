"""Bounded, per-criterion calibration of a frozen, target-blind MoE."""
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

CHECKPOINT = "9a0348f147fe4fce580bcbb38bafc282f820c11affbf24e27da520a17582b77f"
CODES = ("TR", "CC", "LR", "GRA")


def apply(scores, coefficients):
    def adjust(x, slope, intercept):
        delta = min(1.0, max(-1.0, x * slope + intercept - x))
        return math.floor(min(9, max(0, x + delta)) * 2 + 0.5) / 2

    return [adjust(x, *pair) for x, pair in zip(scores, coefficients, strict=True)]


def validate(model):
    metrics = model["metrics"]
    errors = metrics["mae_by_criterion"]
    weights = model["coefficients"]
    if (model["checkpoint"] != CHECKPOINT or model["criteria"] != list(CODES)
            or model["fit_n"] < 256 or model["eval_n"] < 128
            or len(weights) != 4 or any(len(pair) != 2 or not all(map(math.isfinite, pair))
                                        or pair[0] <= 0 for pair in weights)
            or len(errors) != 4 or not all(0 <= v <= 1.5 for v in errors)
            or not math.isclose(sum(errors) / 4, metrics["mae"])
            or not 0 <= metrics["mae"] <= 1.2
            or not metrics["mae"] <= metrics["baseline_mae"] <= 9):
        raise ValueError("MS5 calibration release rejected")
    return model


@lru_cache
def load():
    path = os.getenv("STEPWISE_CALIBRATION")
    if not path:
        return None
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ["STEPWISE_CALIBRATION_SHA256"]:
        raise ValueError("Calibration file changed")
    return validate(json.loads(raw))
