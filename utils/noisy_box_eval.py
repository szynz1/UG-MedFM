"""Deterministic prompt noise and case-level statistics (no model/GPU imports)."""

import hashlib

import numpy as np


NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20)


def case_noise(dataset_id, case_id, seed=42):
    """Stable across processes, directory ordering and Python hash randomization."""
    key = f"{seed}\0{dataset_id}\0{case_id}".encode("utf-8")
    case_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
    return case_seed, np.random.default_rng(case_seed).uniform(-1.0, 1.0, 6)


def perturb_box(box, shape, alpha, offsets):
    """Inclusive voxel-center endpoints, as returned by generate_box.

    A one-voxel axis has extent 1 for noise scaling. Its noisy endpoints are
    minimally repaired if they cross; the 0% box is always left unchanged.
    """
    original = np.asarray(box, dtype=np.float64).reshape(6)
    shape = np.asarray(shape, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.float64).reshape(6)
    if shape.shape != (3,) or np.any(shape < 1):
        raise ValueError("Expected a positive 3D prompt shape")
    if not np.isfinite(original).all() or not np.isfinite(offsets).all():
        raise ValueError("Non-finite prompt or noise")
    if not np.isfinite(alpha) or alpha < 0 or np.any(np.abs(offsets) > 1):
        raise ValueError("Invalid noise strength/offsets")
    if np.any(original[:3] < 0) or np.any(original[3:] >= shape) or np.any(original[:3] > original[3:]):
        raise ValueError("Original box is outside the inclusive prompt grid")
    lengths = np.maximum(original[3:] - original[:3] + 1, 1)
    raw = original + alpha * np.tile(lengths, 2) * offsets
    result = np.clip(raw, 0, np.tile(shape - 1, 2))
    clipped = bool(np.any(raw != result))
    repaired_axes = []
    for axis in range(3):
        if result[axis] > result[axis + 3]:
            midpoint = (result[axis] + result[axis + 3]) / 2
            result[axis] = result[axis + 3] = midpoint
            repaired_axes.append(axis)
    return result, {"clipped": clipped, "repaired_axes": repaired_axes,
                    "axis_lengths": lengths.tolist()}


def flip_box(box, shape, axes):
    """Reflect a floating point inclusive box on the zoom-out prompt grid."""
    result = np.asarray(box, dtype=np.float64).reshape(6).copy()
    for axis in axes:
        if axis not in (0, 1, 2):
            raise ValueError(f"Invalid spatial flip axis: {axis}")
        lower, upper = result[axis], result[axis + 3]
        result[axis] = shape[axis] - 1 - upper
        result[axis + 3] = shape[axis] - 1 - lower
    return result


def independent_summary(records, dataset_id, bootstrap_samples=5000, seed=42):
    """Summarize each available level using only its own successful cases."""
    from scipy.stats import spearmanr

    grouped = {}
    for record in records:
        if record["dataset"] != dataset_id:
            continue
        alpha = record["noise_fraction"]
        if alpha not in NOISE_LEVELS:
            raise ValueError(f"Unexpected noise level {alpha}")
        grouped.setdefault(alpha, {})
        if record["case"] in grouped[alpha]:
            raise ValueError("Duplicate case/condition record")
        grouped[alpha][record["case"]] = record
    rows, valid_cases = [], {}
    for alpha, group in sorted(grouped.items()):
        valid = sorted(case for case, row in group.items()
                       if row["status"] == "ok" and row.get("n_tta") == 10
                       and np.isfinite([row["dice"], row["pdd"]]).all())
        valid_cases[str(alpha)] = valid
        dice = np.array([group[case]["dice"] for case in valid])
        pdd = np.array([group[case]["pdd"] for case in valid])
        rho, p_value = None, None
        boot = []
        if len(valid) >= 3 and np.unique(dice).size > 1 and np.unique(pdd).size > 1:
            rho, p_value = (float(v) for v in spearmanr(pdd, dice))
            rng = np.random.default_rng(seed)
            for _ in range(bootstrap_samples):
                indices = rng.integers(0, len(valid), len(valid))
                if np.unique(dice[indices]).size > 1 and np.unique(pdd[indices]).size > 1:
                    value = float(spearmanr(pdd[indices], dice[indices])[0])
                    if np.isfinite(value):
                        boot.append(value)
        ci = np.percentile(boot, [2.5, 97.5]).tolist() if boot else [None, None]
        rows.append({
            "dataset": dataset_id, "noise_fraction": alpha,
            "n_requested": len(group), "n_valid": len(valid), "n_failed": len(group) - len(valid),
            "dice_mean_percent": float(dice.mean() * 100) if len(dice) else None,
            "dice_std_percent": float(dice.std(ddof=0) * 100) if len(dice) else None,
            "spearman_rho": rho, "p_value": p_value,
            "ci_95_low": ci[0], "ci_95_high": ci[1], "n_valid_bootstrap": len(boot),
            "n_direct_empty": sum(group[c].get("direct_empty", False) for c in valid),
            "n_all_tta_empty": sum(group[c].get("tta_empty_predictions", 0) == 10 for c in valid),
        })
    return rows, valid_cases
