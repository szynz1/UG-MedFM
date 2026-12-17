"""Table 2 prompt-noise experiment. Use --dry-run before GPU inference."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np

from utils.noisy_box_eval import NOISE_LEVELS, case_noise, independent_summary, perturb_box


def read_json(path):
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)


def resolve_path(value, parent):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def case_id(value):
    name = Path(value).name
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def load_manifest(path):
    """Discover NIfTI cases in ct_dir and require same-name labels in label_dir."""
    path = Path(path).resolve()
    config = read_json(path)
    datasets = config.get("datasets", [])
    if not datasets:
        raise ValueError("Manifest must contain datasets")
    seen_datasets = set()
    for dataset in datasets:
        identifier = dataset["id"]
        if not identifier or identifier in seen_datasets:
            raise ValueError("Dataset IDs must be nonempty and unique")
        seen_datasets.add(identifier)
        if not dataset.get("category"):
            raise ValueError(f"{identifier}: missing text category")
        ct_dir = resolve_path(dataset["ct_dir"], path.parent)
        label_dir = resolve_path(dataset["label_dir"], path.parent)
        for directory in (ct_dir, label_dir):
            if not directory.is_dir():
                raise NotADirectoryError(str(directory))
        entries = sorted(p for p in ct_dir.iterdir()
                         if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz")))
        if not entries:
            raise ValueError(f"{identifier}: no NIfTI files found in {ct_dir}")
        dataset["ct_dir"] = str(ct_dir)
        dataset["label_dir"] = str(label_dir)
        normalized, seen = [], set()
        for ct_path in entries:
            identifier_case = case_id(ct_path.name)
            if not identifier_case or identifier_case in seen:
                raise ValueError(f"{identifier}: duplicate/empty case {identifier_case}")
            seen.add(identifier_case)
            label_path = label_dir / ct_path.name
            if not label_path.is_file():
                raise FileNotFoundError(f"{identifier}: missing same-name label: {label_path}")
            normalized.append({"case": identifier_case, "ct": str(ct_path), "label": str(label_path)})
        dataset["cases"] = normalized
    return config


def evaluate_condition(analyzer, args, data, category, box, strategies):
    """Same fixed box for direct prediction and all aligned TTA predictions."""
    import torch
    from case_uncertainty_correlation import compute_pairwise_dice

    image = data["image"].float().unsqueeze(0)
    zoom = data["zoom_out_image"].float().unsqueeze(0)
    gt = data["label"].unsqueeze(0)
    gt_zoom = data["zoom_out_label"].unsqueeze(0)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    analyzer.last_tta_status = {"completed": 0, "empty_predictions": 0}
    probability, dice = analyzer.baseline_prediction(
        image, zoom, gt, gt_zoom, [category], box_prompt=box
    )
    if probability is None or not torch.isfinite(probability).all():
        raise RuntimeError("Direct prediction missing or non-finite")
    result = analyzer.predict_with_tta(
        image, zoom, gt, gt_zoom, [category], n_tta=10,
        strategies=strategies, seed=123, box_prompt=box, strict=True,
    )
    if result is None or len(result) != 5 or result[4] is None or len(result[4]) != 10:
        raise RuntimeError("Exactly 10 TTA predictions are required")
    predictions = result[4]
    if not torch.isfinite(predictions).all() or not np.isfinite(dice):
        raise RuntimeError("Non-finite predictions/metrics")
    # Use the same half-precision stored masks and pairwise Dice routine as the
    # existing correlation evaluator, including Dice(empty, empty) = 1.
    return {"dice": float(dice), "pdd": float(1 - compute_pairwise_dice(predictions)),
            "n_tta": 10, "direct_empty": not bool(torch.any(probability > 0.5)),
            "tta_empty_predictions": int((~(predictions >= 0.5).flatten(1).any(1)).sum().item())}


def run_condition(analyzer, args, data, dataset, case, alpha, strategies, original):
    seed, offsets = case_noise(dataset["id"], case["case"], args.seed)
    shape = tuple(int(v) for v in data["zoom_out_label"].shape[-3:])
    box, diagnostics = perturb_box(original, shape, alpha, offsets)
    record = {"dataset": dataset["id"], "case": case["case"],
              "noise_fraction": alpha, "case_seed": seed,
              "original_box": np.asarray(original).tolist(), "noisy_box": box.tolist(),
              "noise_offsets": offsets.tolist(), "prompt_grid_shape": list(shape),
              "box_diagnostics": diagnostics, "status": "failed", "n_tta": 0,
              "attempt_errors": []}
    for attempt in range(args.retries + 1):
        try:
            record.update(evaluate_condition(analyzer, args, data, dataset["category"], box, strategies))
            record.update(status="ok", attempts=attempt + 1)
            return record
        except Exception:
            record["attempt_errors"].append(traceback.format_exc())
            record["n_tta"] = getattr(analyzer, "last_tta_status", {}).get("completed", 0)
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    record["attempts"] = args.retries + 1
    return record


def export_results(records, out_dir, dataset_ids, bootstrap_samples=5000, seed=42):
    rows, cohorts = [], {}
    for identifier in dataset_ids:
        summary, valid = independent_summary(records, identifier, bootstrap_samples, seed)
        rows.extend(summary)
        cohorts[identifier] = valid
    write_json(out_dir / "summary.json", rows)
    write_json(out_dir / "valid_cases.json", cohorts)
    write_csv(out_dir / "supplementary_summary.csv", rows)
    for alpha in sorted({row["noise_fraction"] for row in rows}):
        write_csv(out_dir / f"summary_noise_{alpha * 100:g}pct.csv",
                  [row for row in rows if row["noise_fraction"] == alpha])
    table2 = [row for row in rows if row["noise_fraction"] == 0.10]
    write_csv(out_dir / "table2_noisy_box_10pct.csv", table2)
    # Flatten audit fields as JSON strings for interoperable CSV inspection.
    flat_records = [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                     for key, value in record.items()} for record in records]
    write_csv(out_dir / "case_records.csv", flat_records)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args, config, out_dir):
    import torch
    from case_uncertainty_correlation import build_model, set_inference_defaults
    from data_process.demo_data_process import process_ct_gt
    from tta_uncertainty import UncertaintyAnalyzer
    from utils.monai_inferers_utils import generate_box

    if not torch.cuda.is_available():
        raise RuntimeError("SegVol inference requires an available CUDA device")
    torch.cuda.set_device(args.gpu)
    set_inference_defaults(args)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = build_model(args)
    analyzer = UncertaintyAnalyzer(model, args, device=f"cuda:{args.gpu}")
    strategies = analyzer.tta_transforms.generate_combination_strategies(10, seed=42)
    records = []

    def evaluate_case(dataset, case, levels):
        preprocessing_errors = []
        for _ in range(args.retries + 1):
            try:
                data = process_ct_gt(case["ct"], case["label"], [dataset["category"]], args.spatial_size)
                if not torch.any(data["label"]):
                    raise ValueError("Target GT is empty; check binary target-label preprocessing")
                if not torch.any(data["zoom_out_label"]):
                    raise ValueError("Target disappeared on zoom-out grid")
                original = generate_box(data["zoom_out_label"][0]).cpu().numpy()
                break
            except Exception:
                preprocessing_errors.append(traceback.format_exc())
        else:
            for alpha in levels:
                records.append({"dataset": dataset["id"], "case": case["case"],
                                "noise_fraction": alpha, "status": "preprocessing_failed",
                                "n_tta": 0, "attempt_errors": preprocessing_errors})
            write_json(out_dir / "case_records.json", records)
            return
        for alpha in levels:
            print(f"{dataset['id']}/{case['case']}: noise={alpha:.0%}", flush=True)
            row = run_condition(analyzer, args, data, dataset, case, alpha, strategies, original)
            row["preprocessing_attempt_errors"] = preprocessing_errors
            records.append(row)
            write_json(out_dir / "case_records.json", records)
            print(f"  {row['status']}: Dice={row.get('dice')}, PDD={row.get('pdd')}", flush=True)
        del data
        torch.cuda.empty_cache()

    for dataset in config["datasets"]:
        for case in dataset["cases"]:
            evaluate_case(dataset, case, args.noise_levels)
    export_results(records, out_dir, [d["id"] for d in config["datasets"]], args.bootstrap_samples, args.seed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Dataset categories and CT/label directories")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", help="SegVol checkpoint (same meaning as existing evaluation script)")
    parser.add_argument("--clip_ckpt", default="./config/clip")
    parser.add_argument("--spatial-size", type=int, nargs=3, default=(32, 256, 256))
    parser.add_argument("--patch-size", type=int, nargs=3, default=(4, 16, 16))
    parser.add_argument("--infer-overlap", type=float, default=0.5)
    parser.add_argument("--no-zoom-in", action="store_false", dest="use_zoom_in", default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42, help="Prompt noise and bootstrap seed; TTA stays at legacy seeds")
    parser.add_argument("--retries", type=int, default=1, help="Retries after first failed condition attempt")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true", help="Discover CT files and validate same-name labels without model loading")
    levels_group = parser.add_mutually_exclusive_group()
    levels_group.add_argument("--noise-levels", type=float, nargs="+", choices=NOISE_LEVELS,
                              help="Fractions to run, e.g. 0.05 or 0.05 0.10 0.20; default: all four")
    levels_group.add_argument("--baseline-only", action="store_true", help="Alias for --noise-levels 0")
    parser.add_argument("--summarize-only", action="store_true", help="Regenerate independent per-level statistics from saved case records")
    args = parser.parse_args()
    if args.retries < 0 or args.bootstrap_samples < 1:
        parser.error("Invalid retries/bootstrap count")
    if args.summarize_only and (args.dry_run or args.baseline_only or args.noise_levels is not None):
        parser.error("--summarize-only uses the saved run's levels; do not combine with run selection flags")
    args.noise_levels = [0.0] if args.baseline_only else sorted(set(args.noise_levels or NOISE_LEVELS))
    if not args.summarize_only and not args.manifest:
        parser.error("--manifest is required")
    if not (args.dry_run or args.summarize_only) and not args.resume:
        parser.error("--resume checkpoint is required for inference")
    return args


def main():
    args = parse_args()
    out_dir = args.out_dir.resolve()
    if args.summarize_only:
        records = read_json(out_dir / "case_records.json")
        snapshot = read_json(out_dir / "run_config.json")
        saved_levels = ([0.0] if snapshot["settings"].get("baseline_only")
                        else snapshot.get("noise_levels", NOISE_LEVELS))
        expected = {(d["id"], c["case"], alpha) for d in snapshot["manifest"]["datasets"]
                    for c in d["cases"] for alpha in saved_levels}
        if {(r["dataset"], r["case"], r["noise_fraction"]) for r in records} != expected:
            raise ValueError("Incomplete run: every requested case/level needs a success or failure record")
        export_results(records, out_dir, [d["id"] for d in snapshot["manifest"]["datasets"]],
                       args.bootstrap_samples, snapshot["settings"]["seed"])
        return
    config = load_manifest(args.manifest)
    for dataset in config["datasets"]:
        count = len(dataset["cases"])
        print(f"{dataset['id']}: {count} directory-matched cases, noise levels={args.noise_levels}, "
              f"{count * 11 * len(args.noise_levels)} planned inference calls")
    if args.dry_run:
        print("Dataset directories, NIfTI files, same-name labels and case IDs validated. No inference or output writes.")
        return
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Use an empty output directory; existing experiment outputs are never overwritten")
    if not Path(args.resume).is_file():
        raise FileNotFoundError(args.resume)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("tta_uncertainty.py", "noisy_box_uncertainty.py", "case_uncertainty_correlation.py")}
    source_hashes["utils/noisy_box_eval.py"] = hashlib.sha256(
        Path(__file__).with_name("utils").joinpath("noisy_box_eval.py").read_bytes()).hexdigest()
    checkpoint = Path(args.resume).resolve()
    versions = {}
    for package in ("numpy", "scipy", "torch", "monai", "matplotlib", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    write_json(out_dir / "run_config.json", {"manifest": config, "settings": settings,
               "python": sys.version, "packages": versions, "source_sha256": source_hashes,
               "checkpoint": {"path": str(checkpoint), "size": checkpoint.stat().st_size,
                              "mtime_ns": checkpoint.stat().st_mtime_ns},
               "noise_levels": args.noise_levels, "tta_strategy_seed": 42, "tta_prediction_seed": 123,
               "threshold": 0.5, "dice_std_ddof": 0})
    run(args, config, out_dir)


if __name__ == "__main__":
    main()
