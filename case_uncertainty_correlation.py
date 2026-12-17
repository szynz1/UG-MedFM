import argparse
import csv
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from data_process.demo_data_process import process_ct_gt
from network.model import SegVol
from segment_anything_volumetric import sam_model_registry
from tta_uncertainty import UncertaintyAnalyzer


UNCERTAINTY_METHODS = {
    "random_uncertainty": "Random uncertainty",
    "entropy_uncertainty": "Entropy",
    "tta_entropy_uncertainty": "TTA predictive entropy",
    "tta_variance_uncertainty": "TTA predictive variance",
    "tta_mi_uncertainty": "TTA mutual information",
    "tta_pdd_uncertainty": "TTA-PDD, ours",
}


def parse_tuple(value: str) -> Tuple[int, ...]:
    value = value.strip().strip("()[]")
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args():
    parser = argparse.ArgumentParser("Case-level uncertainty correlation analysis")
    parser.add_argument("--resume", type=str, required=True, help="Model checkpoint path.")
    parser.add_argument("--clip_ckpt", type=str, default="./config/clip")
    parser.add_argument("-spatial_size", type=parse_tuple, default=(32, 256, 256))
    parser.add_argument("-patch_size", type=parse_tuple, default=(4, 16, 16))
    parser.add_argument("-infer_overlap", type=float, default=0.5)
    parser.add_argument("--ct_dir", type=str, required=True, help="Directory containing CT NIfTI files.")
    parser.add_argument("--label_dir", type=str, required=True, help="Directory containing label NIfTI files.")
    parser.add_argument("--out_dir", type=str, default="./case_uncertainty_results")
    parser.add_argument("--category", type=str, default="lung tumor")
    parser.add_argument("--n_tta", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_zoom_in", type=str2bool, default=True)
    parser.add_argument("--case_uncertainty_top_percent", type=float, default=5.0)
    parser.add_argument("--bootstrap_samples", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def ensure_dir(path: str):
    os.makedirs(os.path.normpath(path), exist_ok=True)


def list_cases(ct_dir: str) -> List[str]:
    files = [f for f in os.listdir(ct_dir) if f.endswith(".nii") or f.endswith(".nii.gz")]
    files.sort()
    return files


def case_name_from_file(filename: str) -> str:
    return os.path.splitext(os.path.splitext(filename)[0])[0]


def build_model(args) -> torch.nn.Module:
    sam = sam_model_registry["vit"](args=args)
    model = SegVol(
        image_encoder=sam.image_encoder,
        mask_decoder=sam.mask_decoder,
        prompt_encoder=sam.prompt_encoder,
        clip_ckpt=args.clip_ckpt,
        roi_size=args.spatial_size,
        patch_size=args.patch_size,
        test_mode=True,
    ).cuda()
    model = torch.nn.DataParallel(model, device_ids=[args.gpu])

    if not os.path.isfile(args.resume):
        raise FileNotFoundError(f"Checkpoint not found: {args.resume}")

    loc = f"cuda:{args.gpu}"
    ckpt = torch.load(args.resume, map_location=loc)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    print(f"Loaded checkpoint: {args.resume}")
    return model


def clean_probability_map(prob: torch.Tensor) -> torch.Tensor:
    prob = prob.detach().float().cpu()
    prob = torch.nan_to_num(prob, nan=0.5, posinf=1.0, neginf=0.0)
    return torch.clamp(prob, 0.0, 1.0)


def clean_uncertainty_map(uncertainty: torch.Tensor) -> torch.Tensor:
    uncertainty = uncertainty.detach().float().cpu()
    uncertainty = torch.nan_to_num(uncertainty, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(uncertainty, min=0.0)


def top_percent_mean(
    values: torch.Tensor,
    top_percent: float = 5.0,
    mask: Optional[torch.Tensor] = None,
) -> float:
    values = clean_uncertainty_map(values).squeeze()
    if mask is not None:
        mask = mask.detach().bool().cpu().squeeze()
        if mask.shape != values.shape:
            raise ValueError(f"ROI mask shape {tuple(mask.shape)} does not match values shape {tuple(values.shape)}.")
        values = values[mask]
    else:
        values = values.flatten()

    if values.numel() == 0:
        return 0.0
    if top_percent <= 0 or top_percent > 100:
        raise ValueError("--case_uncertainty_top_percent must be in the interval (0, 100].")

    k = max(1, int(np.ceil(values.numel() * top_percent / 100.0)))
    top_values = torch.topk(values, k=k, largest=True).values
    return float(top_values.mean().item())


def binary_entropy(prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = clean_probability_map(prob)
    prob = torch.clamp(prob, eps, 1.0 - eps)
    return -(prob * torch.log(prob) + (1.0 - prob) * torch.log(1.0 - prob))


def random_uncertainty_score(case_name: str, seed: int) -> float:
    case_seed = (sum(ord(char) for char in case_name) + int(seed)) % (2**32)
    rng = np.random.default_rng(case_seed)
    return float(rng.random())


def predicted_roi_mask(prob: torch.Tensor, threshold: float) -> torch.Tensor:
    prob = clean_probability_map(prob)
    return prob.squeeze() >= threshold


def compute_single_pass_uncertainties(
    prob: torch.Tensor,
    top_percent: float,
    roi_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    return {
        "entropy_uncertainty": top_percent_mean(binary_entropy(prob), top_percent, mask=roi_mask),
    }


def compute_tta_uncertainties(
    mean_pred: torch.Tensor,
    variance_unc: torch.Tensor,
    predictions_tensor: torch.Tensor,
    top_percent: float,
    roi_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    predictions_tensor = clean_probability_map(predictions_tensor)
    mean_pred = clean_probability_map(mean_pred)
    tta_mi = binary_entropy(mean_pred) - binary_entropy(predictions_tensor).mean(dim=0)
    tta_mi = torch.clamp(tta_mi, min=0.0)
    return {
        "tta_entropy_uncertainty": top_percent_mean(binary_entropy(mean_pred), top_percent, mask=roi_mask),
        "tta_variance_uncertainty": top_percent_mean(variance_unc, top_percent, mask=roi_mask),
        "tta_mi_uncertainty": top_percent_mean(tta_mi, top_percent, mask=roi_mask),
    }


def compute_pairwise_dice(predictions_tensor: torch.Tensor, threshold: float = 0.5) -> float:
    predictions_tensor = clean_probability_map(predictions_tensor)
    n_tta = int(predictions_tensor.shape[0])
    if n_tta < 2:
        return 1.0

    binary_preds = predictions_tensor >= threshold
    dice_scores = []
    for i in range(n_tta):
        for j in range(i + 1, n_tta):
            pred_i = binary_preds[i]
            pred_j = binary_preds[j]
            intersection = torch.logical_and(pred_i, pred_j).sum().float()
            total = pred_i.sum().float() + pred_j.sum().float()
            if total > 0:
                dice = (2.0 * intersection) / total
            else:
                dice = torch.tensor(1.0)
            dice_scores.append(float(dice.item()))
    return float(np.mean(dice_scores)) if dice_scores else 1.0


def compute_tta_pdd_uncertainty(predictions_tensor: torch.Tensor, threshold: float) -> Dict[str, float]:
    mpd = compute_pairwise_dice(predictions_tensor, threshold=threshold)
    return {"tta_pdd_uncertainty": float(1.0 - mpd)}


def valid_spearman_input(x: np.ndarray, y: np.ndarray) -> bool:
    return len(x) >= 3 and np.unique(x).size > 1 and np.unique(y).size > 1


def bootstrap_spearman_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 5000,
    ci: float = 95.0,
    seed: int = 42,
) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if not valid_spearman_input(x, y):
        return np.nan, np.nan, 0

    rng = np.random.default_rng(seed)
    boot_rhos = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        xb = x[indices]
        yb = y[indices]
        if not valid_spearman_input(xb, yb):
            continue
        rho, _ = spearmanr(xb, yb)
        if np.isfinite(rho):
            boot_rhos.append(float(rho))

    if not boot_rhos:
        return np.nan, np.nan, 0

    alpha = (100.0 - ci) / 2.0
    ci_low, ci_high = np.percentile(boot_rhos, [alpha, 100.0 - alpha])
    return float(ci_low), float(ci_high), len(boot_rhos)


def finite_record_values(records: List[dict], field: str) -> Tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for record in records:
        if field not in record:
            continue
        x = float(record[field])
        y = float(record["dice"])
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def export_spearman_summary(records: List[dict], args):
    rows = []
    for field, method_name in UNCERTAINTY_METHODS.items():
        uncertainty_values, dice_values = finite_record_values(records, field)
        if valid_spearman_input(uncertainty_values, dice_values):
            rho, p_value = spearmanr(uncertainty_values, dice_values)
        else:
            rho, p_value = np.nan, np.nan

        ci_low, ci_high, n_valid_bootstrap = bootstrap_spearman_ci(
            uncertainty_values,
            dice_values,
            n_boot=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        rows.append(
            {
                "Method": method_name,
                "Field": field,
                "N": int(len(uncertainty_values)),
                "Spearman_with_Dice": float(rho) if np.isfinite(rho) else None,
                "CI_95_low": ci_low if np.isfinite(ci_low) else None,
                "CI_95_high": ci_high if np.isfinite(ci_high) else None,
                "p_value": float(p_value) if np.isfinite(p_value) else None,
                "n_valid_bootstrap": int(n_valid_bootstrap),
            }
        )

    csv_path = os.path.join(args.out_dir, "spearman_uncertainty_vs_dice_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Method",
                "Field",
                "N",
                "Spearman_with_Dice",
                "CI_95_low",
                "CI_95_high",
                "p_value",
                "n_valid_bootstrap",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(args.out_dir, "spearman_uncertainty_vs_dice_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Saved Spearman summary:\n  {csv_path}\n  {json_path}")


def export_case_records(records: List[dict], out_dir: str):
    fieldnames = ["case", "dice", *UNCERTAINTY_METHODS.keys()]

    csv_path = os.path.join(out_dir, "case_uncertainty_metrics_vs_dice.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in fieldnames})

    json_path = os.path.join(out_dir, "case_uncertainty_metrics_vs_dice.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Saved case-level records:\n  {csv_path}\n  {json_path}")


def export_sorted_cases(records: List[dict], out_dir: str):
    for field in UNCERTAINTY_METHODS:
        cases = [
            {
                "case": record["case"],
                "dice": record["dice"],
                "uncertainty": record[field],
            }
            for record in records
            if field in record and np.isfinite(float(record[field]))
        ]
        cases.sort(key=lambda item: item["uncertainty"], reverse=True)
        result = {"metric": field, "total_cases": len(cases), "cases": cases}
        output_path = os.path.join(out_dir, f"all_cases_sorted_by_{field}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved sorted case JSON files to: {out_dir}")


def unpack_tta_results(tta_results) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if tta_results is None or len(tta_results) < 5:
        return None
    mean_pred, variance_unc, _, _, predictions_tensor = tta_results
    if mean_pred is None or variance_unc is None or predictions_tensor is None:
        return None
    return mean_pred, variance_unc, predictions_tensor


def set_inference_defaults(args):
    args.use_text_prompt = True
    args.use_box_prompt = True
    args.use_point_prompt = False
    args.use_zoom_in = bool(args.use_zoom_in)
    args.test_mode = True


def process_case(
    analyzer: UncertaintyAnalyzer,
    args,
    ct_path: str,
    gt_path: str,
    ct_name: str,
    categories: List[str],
    fixed_strategies,
) -> Optional[dict]:
    data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size)
    image = data_item["image"].float()
    image_zoom = data_item["zoom_out_image"].float()
    gt3D = data_item["label"]
    gt3D_zoom = data_item["zoom_out_label"]

    baseline_prob, baseline_dice = analyzer.baseline_prediction(
        image.unsqueeze(0),
        image_zoom.unsqueeze(0),
        gt3D.unsqueeze(0),
        gt3D_zoom.unsqueeze(0),
        categories,
    )
    if baseline_prob is None:
        print(f"[SKIP] {ct_name}: baseline prediction failed.")
        return None

    tta_results = analyzer.predict_with_tta(
        image.unsqueeze(0),
        image_zoom.unsqueeze(0),
        gt3D.unsqueeze(0),
        gt3D_zoom.unsqueeze(0),
        categories,
        n_tta=args.n_tta,
        strategies=fixed_strategies,
        seed=123,
    )
    unpacked = unpack_tta_results(tta_results)
    if unpacked is None:
        print(f"[SKIP] {ct_name}: TTA prediction failed.")
        return None

    mean_pred, variance_unc, predictions_tensor = unpacked
    predictions_tensor = clean_probability_map(predictions_tensor)
    mean_pred = clean_probability_map(mean_pred)
    variance_unc = clean_uncertainty_map(variance_unc)

    record = {
        "case": case_name_from_file(ct_name),
        "dice": float(baseline_dice),
    }
    record["random_uncertainty"] = random_uncertainty_score(record["case"], seed=args.bootstrap_seed)
    roi_mask = predicted_roi_mask(baseline_prob, threshold=args.threshold)
    record.update(
        compute_single_pass_uncertainties(
            baseline_prob,
            top_percent=args.case_uncertainty_top_percent,
            roi_mask=roi_mask,
        )
    )
    record.update(
        compute_tta_uncertainties(
            mean_pred,
            variance_unc,
            predictions_tensor,
            top_percent=args.case_uncertainty_top_percent,
            roi_mask=roi_mask,
        )
    )
    record.update(compute_tta_pdd_uncertainty(predictions_tensor, threshold=args.threshold))

    return record


def main():
    args = parse_args()
    ensure_dir(args.out_dir)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    set_inference_defaults(args)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print(f"Category: {args.category}")
    print(f"Case-level aggregation: top {args.case_uncertainty_top_percent}% mean")

    model = build_model(args)
    analyzer = UncertaintyAnalyzer(model, args, device=f"cuda:{args.gpu}")
    fixed_strategies = analyzer.tta_transforms.generate_combination_strategies(args.n_tta)
    categories = [args.category]

    ct_files = list_cases(args.ct_dir)
    print(f"Found {len(ct_files)} cases.")

    records = []
    for index, ct_name in enumerate(ct_files, start=1):
        ct_path = os.path.join(args.ct_dir, ct_name)
        gt_path = os.path.join(args.label_dir, ct_name)
        if not os.path.exists(gt_path):
            print(f"[Warn] Missing GT for {ct_name}; skipped.")
            continue

        print(f"\n[{index}/{len(ct_files)}] Processing {ct_name}")
        try:
            record = process_case(
                analyzer,
                args,
                ct_path,
                gt_path,
                ct_name,
                categories,
                fixed_strategies,
            )
        except Exception as exc:
            print(f"[SKIP] {ct_name}: {exc}")
            record = None

        if record is None:
            continue

        records.append(record)
        print(
            f"{record['case']} | Dice={record['dice']:.4f} | "
            f"Random={record['random_uncertainty']:.6f} | "
            f"Entropy={record['entropy_uncertainty']:.6f} | "
            f"TTA entropy={record['tta_entropy_uncertainty']:.6f} | "
            f"TTA var={record['tta_variance_uncertainty']:.6f} | "
            f"TTA MI={record['tta_mi_uncertainty']:.6f} | "
            f"TTA-PDD={record['tta_pdd_uncertainty']:.6f}"
        )

        del record
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not records:
        print("No valid records; no outputs were written.")
        return

    export_case_records(records, args.out_dir)
    export_spearman_summary(records, args)
    export_sorted_cases(records, args.out_dir)
    print(f"Done. Valid cases: {len(records)}")


if __name__ == "__main__":
    main()
