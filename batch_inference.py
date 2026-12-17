import argparse
import os

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from surface_distance import (
    compute_average_surface_distance,
    compute_robust_hausdorff,
    compute_surface_distances,
)
from tqdm import tqdm

from data_process.demo_data_process import process_ct_gt
from network.lora_layers import apply_lora_from_checkpoint
from network.model import SegVol
from segment_anything_volumetric import sam_model_registry
from utils.monai_inferers_utils import (
    build_binary_cube,
    build_binary_points,
    generate_box,
    logits2roi_coor,
    select_points,
    sliding_window_inference,
)
from utils.visualize import draw_result


def set_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_mode", default=True, type=bool)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("-infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
    parser.add_argument("-work_dir", type=str, default="./work_dir")
    parser.add_argument("--clip_ckpt", type=str, default="./config/clip")
    parser.add_argument("--lora_adapter", type=str, default="", help="Path to LoRA adapter checkpoint")
    return parser.parse_args()


def dice_score(preds, labels):
    assert preds.shape[0] == labels.shape[0], (
        "predict & target batch size don't match\n" + str(preds.shape) + str(labels.shape)
    )
    predict = preds.view(1, -1)
    target = labels.view(1, -1)
    if target.shape[1] < 1e8:
        predict = predict.cuda()
        target = target.cuda()

    predict = torch.sigmoid(predict)
    predict = torch.where(predict > 0.5, 1.0, 0.0)

    tp = torch.sum(torch.mul(predict, target))
    den = torch.sum(predict) + torch.sum(target) + 1
    dice = 2 * tp / den

    if target.shape[1] < 1e8:
        predict = predict.cpu()
        target = target.cpu()
    return dice


def jaccard_score_from_masks(pred_mask, gt_mask):
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return float("nan")
    return float(intersection / union)


def compute_surface_metrics(pred_mask, gt_mask, spacing):
    """Compute symmetric ASD and HD95 in physical spacing units."""
    try:
        pred_mask = pred_mask.astype(bool)
        gt_mask = gt_mask.astype(bool)

        if not pred_mask.any() or not gt_mask.any():
            print("Warning: Empty mask detected, returning NaN for surface metrics")
            return float("nan"), float("nan")

        surface_distances = compute_surface_distances(gt_mask, pred_mask, spacing)
        avg_surf_dist = compute_average_surface_distance(surface_distances)
        asd = (avg_surf_dist[0] + avg_surf_dist[1]) / 2.0
        hd95 = compute_robust_hausdorff(surface_distances, 95)
        return float(asd), float(hd95)
    except Exception as exc:
        print(f"Error computing surface metrics: {exc}")
        return float("nan"), float("nan")


def summarize_scores(scores):
    if not scores:
        return None

    scores = np.asarray(scores, dtype=np.float64)
    return float(np.mean(scores)), float(np.std(scores))


def zoom_in_zoom_out(args, segvol_model, image, image_resize, gt3d, gt3d_resize, categories=None, spacing=None):
    logits_labels_record = {}
    dice_record = {}
    metrics_record = {}
    image_single_resize = image_resize
    image_single = image[0, 0]
    ori_shape = image_single.shape

    for item_idx in range(len(categories)):
        label_single = gt3d[0][item_idx]
        label_single_resize = gt3d_resize[0][item_idx]
        if torch.sum(label_single) == 0:
            print("No object, skip")
            continue

        text_single = categories[item_idx] if args.use_text_prompt else None
        if categories is not None:
            print(f"inference |{categories[item_idx]}| target...")

        points_single = None
        box_single = None
        if args.use_point_prompt:
            point, point_label = select_points(label_single_resize, num_positive_extra=3, num_negative_extra=3)
            points_single = (point.unsqueeze(0).float().cuda(), point_label.unsqueeze(0).float().cuda())
            binary_points_resize = build_binary_points(point, point_label, label_single_resize.shape)
        if args.use_box_prompt:
            box_single = generate_box(label_single_resize).unsqueeze(0).float().cuda()
            binary_cube_resize = build_binary_cube(box_single, binary_cube_shape=label_single_resize.shape)

        print("--- zoom out inference ---")
        print(
            f"use text-prompt [{text_single is not None}], "
            f"use box-prompt [{box_single is not None}], "
            f"use point-prompt [{points_single is not None}]"
        )
        with torch.no_grad():
            logits_global_single = segvol_model(
                image_single_resize.cuda(),
                text=text_single,
                boxes=box_single,
                points=points_single,
            )

        logits_global_single = F.interpolate(logits_global_single.cpu(), size=ori_shape, mode="nearest")[0][0]

        if args.use_point_prompt:
            binary_points = F.interpolate(
                binary_points_resize.unsqueeze(0).unsqueeze(0).float(),
                size=ori_shape,
                mode="nearest",
            )[0][0]
        if args.use_box_prompt:
            binary_cube = F.interpolate(
                binary_cube_resize.unsqueeze(0).unsqueeze(0).float(),
                size=ori_shape,
                mode="nearest",
            )[0][0]

        zoom_out_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze())
        pred_mask_zo = (torch.sigmoid(logits_global_single) > 0.5).cpu().numpy().astype(bool)
        gt_mask = label_single.cpu().numpy().astype(bool)
        zoom_out_jaccard = jaccard_score_from_masks(pred_mask_zo, gt_mask)
        if spacing is not None:
            asd_zo, hd95_zo = compute_surface_metrics(pred_mask_zo, gt_mask, spacing)
        else:
            asd_zo, hd95_zo = float("nan"), float("nan")

        logits_labels_record[categories[item_idx]] = (
            zoom_out_dice,
            image_single,
            points_single,
            box_single,
            logits_global_single,
            label_single,
        )
        print(
            f"zoom out inference done with zoom_out_dice: {zoom_out_dice:.4f}, "
            f"Jaccard: {zoom_out_jaccard:.4f}, ASD: {asd_zo:.4f}, HD95: {hd95_zo:.4f}"
        )

        if not args.use_zoom_in:
            dice_record[categories[item_idx]] = (float(zoom_out_dice), None)
            metrics_record[categories[item_idx]] = {
                "zoom_out": {
                    "dice": float(zoom_out_dice),
                    "jaccard": zoom_out_jaccard,
                    "asd": asd_zo,
                    "hd95": hd95_zo,
                },
                "zoom_in": None,
            }
            continue

        min_d, min_h, min_w, max_d, max_h, max_w = logits2roi_coor(args.spatial_size, logits_global_single)
        if min_d is None:
            print("Fail to detect foreground!")
            continue

        image_single_cropped = image_single[min_d : max_d + 1, min_h : max_h + 1, min_w : max_w + 1].unsqueeze(0).unsqueeze(0)
        global_preds = (
            torch.sigmoid(logits_global_single[min_d : max_d + 1, min_h : max_h + 1, min_w : max_w + 1]) > 0.5
        ).long()

        assert not (args.use_box_prompt and args.use_point_prompt)
        prompt_reflection = None
        if args.use_box_prompt:
            binary_cube_cropped = binary_cube[min_d : max_d + 1, min_h : max_h + 1, min_w : max_w + 1]
            prompt_reflection = (
                binary_cube_cropped.unsqueeze(0).unsqueeze(0),
                global_preds.unsqueeze(0).unsqueeze(0),
            )
        if args.use_point_prompt:
            binary_points_cropped = binary_points[min_d : max_d + 1, min_h : max_h + 1, min_w : max_w + 1]
            prompt_reflection = (
                binary_points_cropped.unsqueeze(0).unsqueeze(0),
                global_preds.unsqueeze(0).unsqueeze(0),
            )

        with torch.no_grad():
            logits_single_cropped = sliding_window_inference(
                image_single_cropped.cuda(),
                prompt_reflection,
                args.spatial_size,
                1,
                segvol_model,
                args.infer_overlap,
                text=text_single,
                use_box=args.use_box_prompt,
                use_point=args.use_point_prompt,
            )
            logits_single_cropped = logits_single_cropped.cpu().squeeze()

        logits_global_single[min_d : max_d + 1, min_h : max_h + 1, min_w : max_w + 1] = logits_single_cropped
        zoom_in_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze())
        pred_mask_zi = (torch.sigmoid(logits_global_single) > 0.5).cpu().numpy().astype(bool)
        zoom_in_jaccard = jaccard_score_from_masks(pred_mask_zi, gt_mask)
        if spacing is not None:
            asd_zi, hd95_zi = compute_surface_metrics(pred_mask_zi, gt_mask, spacing)
        else:
            asd_zi, hd95_zi = float("nan"), float("nan")

        logits_labels_record[categories[item_idx]] = (
            zoom_in_dice,
            image_single,
            points_single,
            box_single,
            logits_global_single,
            label_single,
        )
        print(f"===> zoom out dice {zoom_out_dice:.4f} -> zoom-out-zoom-in dice {zoom_in_dice:.4f} <===")
        print(
            f"===> Jaccard: {zoom_out_jaccard:.4f} -> {zoom_in_jaccard:.4f}, "
            f"ASD: {asd_zo:.4f} -> {asd_zi:.4f}, HD95: {hd95_zo:.4f} -> {hd95_zi:.4f} <==="
        )
        dice_record[categories[item_idx]] = (float(zoom_out_dice), float(zoom_in_dice))
        metrics_record[categories[item_idx]] = {
            "zoom_out": {
                "dice": float(zoom_out_dice),
                "jaccard": zoom_out_jaccard,
                "asd": asd_zo,
                "hd95": hd95_zo,
            },
            "zoom_in": {
                "dice": float(zoom_in_dice),
                "jaccard": zoom_in_jaccard,
                "asd": asd_zi,
                "hd95": hd95_zi,
            },
        }

    return logits_labels_record, dice_record, metrics_record


def inference_single_ct(args, segvol_model, data_item, categories, ct_path):
    segvol_model.eval()
    image, gt3d = data_item["image"].float(), data_item["label"]
    image_zoom_out, gt3d_zoom_out = data_item["zoom_out_image"].float(), data_item["zoom_out_label"]

    sitk_img = sitk.ReadImage(ct_path)
    spacing = sitk_img.GetSpacing()

    logits_labels_record, dice_record, metrics_record = zoom_in_zoom_out(
        args,
        segvol_model,
        image.unsqueeze(0),
        image_zoom_out.unsqueeze(0),
        gt3d.unsqueeze(0),
        gt3d_zoom_out.unsqueeze(0),
        categories=categories,
        spacing=spacing,
    )

    ct_base = os.path.basename(ct_path)
    ct_base_noext = os.path.splitext(os.path.splitext(ct_base)[0])[0]
    if args.visualize:
        for target, values in logits_labels_record.items():
            score, image_item, point_prompt, box_prompt, logits, labels = values
            print(f"{target} result with Dice score {score:.4f} visualizing")
            draw_result(
                ct_base_noext + f"-Dice {score:.4f}",
                image_item,
                box_prompt,
                point_prompt,
                logits,
                labels,
                args.spatial_size,
                args.work_dir,
            )

    origin = sitk_img.GetOrigin()
    direction = sitk_img.GetDirection()

    pred_dir = os.path.join(args.work_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    dice_dict = {}
    for target, values in logits_labels_record.items():
        score, _image_item, _point_prompt, _box_prompt, logits, _labels = values
        dice_dict[target] = float(score)
        pred_mask = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(np.uint8)
        out_img = sitk.GetImageFromArray(pred_mask)
        out_img.SetOrigin(origin)
        out_img.SetSpacing(spacing)
        out_img.SetDirection(direction)
        out_path = os.path.join(pred_dir, f"{ct_base_noext}.nii.gz")
        sitk.WriteImage(out_img, out_path)
        print(f"Saved prediction mask for {target} to {out_path}")

    return dice_dict, dice_record, metrics_record


def strip_module_prefix(state_dict):
    return {key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}


def load_base_checkpoint(model, checkpoint_path, map_location):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Base checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = strip_module_prefix(state_dict)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded base checkpoint: {checkpoint_path}")
    print(f"Base missing keys: {len(missing_keys)}, unexpected keys: {len(unexpected_keys)}")


def main(args):
    gpu = 0
    torch.cuda.set_device(gpu)

    sam_model = sam_model_registry["vit"](args=args)
    segvol_model = SegVol(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
        clip_ckpt=args.clip_ckpt,
        roi_size=args.spatial_size,
        patch_size=args.patch_size,
        test_mode=args.test_mode,
    ).cuda()

    loc = f"cuda:{gpu}"
    load_base_checkpoint(segvol_model, args.resume, map_location=loc)

    if args.lora_adapter:
        if not os.path.isfile(args.lora_adapter):
            raise FileNotFoundError(f"LoRA adapter not found: {args.lora_adapter}")
        lora_info = apply_lora_from_checkpoint(segvol_model, args.lora_adapter, map_location=loc, strict=False)
        print(f"Loaded LoRA adapter: {args.lora_adapter}")
        print(f"LoRA config: {lora_info['lora_config']}")
        print(
            f"LoRA missing keys: {len(lora_info['missing_keys'])}, "
            f"unexpected keys: {len(lora_info['unexpected_keys'])}"
        )

    segvol_model = torch.nn.DataParallel(segvol_model, device_ids=[gpu])

    # categories = ["Cervical cancer"]
    # ct_dir = "/data/szy/Datasets/CervicalCancer/ImagesTs"
    # label_dir = "/data/szy/Datasets/CervicalCancer/LabelsTs"
    # categories = ["Kidney tumor"]
    # ct_dir = "/data/szy/Datasets/kits19/ImagesTs"
    # label_dir = "/data/szy/Datasets/kits19/LabelsTs"
    categories = ["Pancreas"]
    ct_dir = "/data/szy/Datasets/Pancreas/ImagesTr"
    label_dir = "/data/szy/Datasets/Pancreas/LabelsTr"

    ct_files = sorted([f for f in os.listdir(ct_dir) if f.endswith(".nii") or f.endswith(".nii.gz")])

    metrics_txt_path = os.path.join(args.work_dir, "metrics_record.txt")
    processed_files = set()
    if os.path.exists(metrics_txt_path):
        with open(metrics_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("File: "):
                    filename = line.replace("File: ", "").strip()
                    if filename:
                        processed_files.add(filename)
        if processed_files:
            print(f"Detected {len(processed_files)} processed files, resuming...")

    remaining_files = [f for f in ct_files if f not in processed_files]
    print(f"Total files: {len(ct_files)}, finished: {len(processed_files)}, remaining: {len(remaining_files)}")

    all_dice_scores = []
    all_jaccard_scores = []
    all_asd_scores = []
    all_hd95_scores = []

    file_mode = "a" if os.path.exists(metrics_txt_path) else "w"
    with open(metrics_txt_path, file_mode, encoding="utf-8") as metrics_txt:
        if file_mode == "w":
            metrics_txt.write("=" * 80 + "\n")
            metrics_txt.write("Segmentation metrics record (Dice, Jaccard, ASD, HD95)\n")
            metrics_txt.write("=" * 80 + "\n\n")

        for ct_file in tqdm(remaining_files, desc="Batch Inference", initial=len(processed_files), total=len(ct_files)):
            ct_path = os.path.join(ct_dir, ct_file)
            gt_path = os.path.join(label_dir, ct_file)
            if not os.path.exists(gt_path):
                print(f"Label not found for {ct_file}, skip.")
                continue

            data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size)

            args.use_zoom_in = True
            args.use_text_prompt = True
            args.use_box_prompt = True
            args.use_point_prompt = False
            args.visualize = True

            _dice_dict, _dice_record, metrics_record = inference_single_ct(
                args,
                segvol_model,
                data_item,
                categories,
                ct_path,
            )

            metrics_txt.write(f"File: {ct_file}\n")
            metrics_txt.write("-" * 80 + "\n")

            for cat, metrics in metrics_record.items():
                metrics_txt.write(f"  Category: {cat}\n")
                selected = None

                if metrics["zoom_out"] is not None:
                    zo = metrics["zoom_out"]
                    metrics_txt.write("    Zoom Out:\n")
                    metrics_txt.write(f"      Dice    = {zo['dice']:.4f}\n")
                    metrics_txt.write(f"      Jaccard = {zo['jaccard']:.4f}\n")
                    metrics_txt.write(f"      ASD     = {zo['asd']:.4f} mm\n")
                    metrics_txt.write(f"      HD95    = {zo['hd95']:.4f} mm\n")
                    selected = zo

                if metrics["zoom_in"] is not None:
                    zi = metrics["zoom_in"]
                    metrics_txt.write("    Zoom In:\n")
                    metrics_txt.write(f"      Dice    = {zi['dice']:.4f}\n")
                    metrics_txt.write(f"      Jaccard = {zi['jaccard']:.4f}\n")
                    metrics_txt.write(f"      ASD     = {zi['asd']:.4f} mm\n")
                    metrics_txt.write(f"      HD95    = {zi['hd95']:.4f} mm\n")
                    selected = zi

                if selected is not None:
                    if not np.isnan(selected["dice"]):
                        all_dice_scores.append(selected["dice"])
                    if not np.isnan(selected["jaccard"]):
                        all_jaccard_scores.append(selected["jaccard"])
                    if not np.isnan(selected["asd"]):
                        all_asd_scores.append(selected["asd"])
                    if not np.isnan(selected["hd95"]):
                        all_hd95_scores.append(selected["hd95"])

                metrics_txt.write("\n")

            metrics_txt.write("\n")
            metrics_txt.flush()

    print("\n" + "=" * 80)
    print("Batch inference completed - summary")
    print("=" * 80)

    dice_summary = summarize_scores(all_dice_scores)
    jaccard_summary = summarize_scores(all_jaccard_scores)
    asd_summary = summarize_scores(all_asd_scores)
    hd95_summary = summarize_scores(all_hd95_scores)

    if dice_summary is not None:
        mean_dice, std_dice = dice_summary
        print(f"Total segmentations: {len(all_dice_scores)}")
        print(f"Dice:    {mean_dice:.4f} +- {std_dice:.4f}")
    else:
        print("No valid Dice scores were collected.")

    if jaccard_summary is not None:
        mean_jaccard, std_jaccard = jaccard_summary
        print(f"Jaccard: {mean_jaccard:.4f} +- {std_jaccard:.4f}")
    else:
        print("No valid Jaccard scores were collected.")

    if asd_summary is not None:
        mean_asd, std_asd = asd_summary
        print(f"ASD:     {mean_asd:.4f} +- {std_asd:.4f} mm")
    else:
        print("No valid ASD scores were collected.")

    if hd95_summary is not None:
        mean_hd95, std_hd95 = hd95_summary
        print(f"HD95:    {mean_hd95:.4f} +- {std_hd95:.4f} mm")
    else:
        print("No valid HD95 scores were collected.")

    print("=" * 80)

    with open(metrics_txt_path, "a", encoding="utf-8") as metrics_txt:
        metrics_txt.write("\n" + "=" * 80 + "\n")
        metrics_txt.write("Summary\n")
        metrics_txt.write("=" * 80 + "\n")
        if dice_summary is not None:
            mean_dice, std_dice = dice_summary
            metrics_txt.write(f"Total segmentations: {len(all_dice_scores)}\n")
            metrics_txt.write(f"Dice:    {mean_dice:.4f} +- {std_dice:.4f}\n")
        if jaccard_summary is not None:
            mean_jaccard, std_jaccard = jaccard_summary
            metrics_txt.write(f"Jaccard: {mean_jaccard:.4f} +- {std_jaccard:.4f}\n")
        if asd_summary is not None:
            mean_asd, std_asd = asd_summary
            metrics_txt.write(f"ASD:     {mean_asd:.4f} +- {std_asd:.4f} mm\n")
        if hd95_summary is not None:
            mean_hd95, std_hd95 = hd95_summary
            metrics_txt.write(f"HD95:    {mean_hd95:.4f} +- {std_hd95:.4f} mm\n")

    print(f"\nDetailed metrics saved to: {metrics_txt_path}")


if __name__ == "__main__":
    args = set_parse()
    main(args)

