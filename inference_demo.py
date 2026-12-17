import argparse
import os
import torch
import torch.nn.functional as F
import json
from segment_anything_volumetric import sam_model_registry
from network.model import SegVol
from data_process.demo_data_process import process_ct_gt
import monai.transforms as transforms
from utils.monai_inferers_utils import sliding_window_inference, generate_box, select_points, build_binary_cube, build_binary_points, logits2roi_coor
from utils.visualize import draw_result
import numpy as np
import SimpleITK as sitk


def get_adaptive_roi_scales(roi_shape):
    """
    根据ROI的D维度选择填充尺寸组合和权重
    返回: (scales, weights) 元组
    """
    d, _, _ = roi_shape

    if d < 32:
        # D维小于32: 使用32深度的三种尺寸
        selected_scales = [
            (32, 256, 256),  # 最大权重
            (32, 64, 64),    # 中等权重
            (32, 128, 128)   # 中等权重
        ]
        # 权重分配: 256尺寸占最大权重
        weights = [0.5, 0.2, 0.3]  # 总和为1.0
    else:
        # D维大于等于32: 使用64深度的三种尺寸
        selected_scales = [
            (64, 256, 256),  # 最大权重
            (64, 64, 64),    # 中等权重
            (64, 128, 128)   # 中等权重
        ]
        # 权重分配: 256尺寸占最大权重
        weights = [0.5, 0.2, 0.3]  # 总和为1.0

    return selected_scales, weights


@torch.no_grad()
def multi_scale_roi_fusion(
    args, segvol_model, image_single, logits_global_single,
    text_single, binary_cube=None, binary_points=None
):
    """
    多尺度ROI融合：对同一ROI使用不同填充尺寸进行推理并融合结果
    """
    # 获取ROI包围框
    pred_bin = (torch.sigmoid(logits_global_single) > 0.5)
    nz = torch.nonzero(pred_bin)
    if nz.numel() == 0:
        return torch.sigmoid(logits_global_single)

    min_d, min_h, min_w = nz[:,0].min().item(), nz[:,1].min().item(), nz[:,2].min().item()
    max_d, max_h, max_w = nz[:,0].max().item(), nz[:,1].max().item(), nz[:,2].max().item()
    roi_shape = (max_d - min_d + 1, max_h - min_h + 1, max_w - min_w + 1)

    print(f'ROI shape: {roi_shape}')

    # 获取自适应的填充尺寸和权重
    roi_scales, scale_weights = get_adaptive_roi_scales(roi_shape)
    print(f'Selected scales: {roi_scales}')
    print(f'Scale weights: {scale_weights}')

    D, H, W = image_single.shape
    prob_accum = torch.zeros((D, H, W), dtype=torch.float32)
    weight_accum = torch.zeros((D, H, W), dtype=torch.float32)

    for scale_idx, roi_size in enumerate(roi_scales):
        print(f'Processing scale {scale_idx+1}/{len(roi_scales)}: {roi_size}')

        # 使用logits2roi_coor获取扩充后的坐标
        min_d_exp, min_h_exp, min_w_exp, max_d_exp, max_h_exp, max_w_exp = logits2roi_coor(roi_size, logits_global_single)
        if min_d_exp is None:
            print(f'  Scale {roi_size}: No foreground detected, skip')
            continue

        # 转为int避免类型问题
        min_d_exp, min_h_exp, min_w_exp = int(min_d_exp), int(min_h_exp), int(min_w_exp)
        max_d_exp, max_h_exp, max_w_exp = int(max_d_exp), int(max_h_exp), int(max_w_exp)

        # 裁剪ROI
        crop = image_single[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1].unsqueeze(0).unsqueeze(0)

        # resize到模型输入尺寸
        target_size = args.spatial_size
        need_resize = (crop.shape[2:] != target_size)
        crop_resized = F.interpolate(crop, size=target_size, mode='trilinear', align_corners=False) if need_resize else crop

        # 准备提示
        boxes = None
        points = None
        if args.use_box_prompt and binary_cube is not None:
            window_binary = binary_cube[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1]
            if need_resize:
                window_binary = F.interpolate(window_binary.unsqueeze(0).unsqueeze(0).float(), size=target_size, mode='nearest')[0][0]
            boxes = generate_box(window_binary.squeeze()).unsqueeze(0).float().cuda()
        if args.use_point_prompt and binary_points is not None:
            window_points = binary_points[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1]
            if need_resize:
                window_points = F.interpolate(window_points.unsqueeze(0).unsqueeze(0).float(), size=target_size, mode='nearest')[0][0]
            point, point_label = select_points(window_points.squeeze())
            points = (point.unsqueeze(0).float().cuda(), point_label.unsqueeze(0).float().cuda())

        # 推理
        logits_resized = segvol_model(crop_resized.cuda(), text=text_single, boxes=boxes, points=points)
        logits_resized = logits_resized.cpu()[0,0]

        # 映射回裁剪尺寸
        if need_resize:
            logits_crop = F.interpolate(logits_resized.unsqueeze(0).unsqueeze(0),
                                      size=(max_d_exp-min_d_exp+1, max_h_exp-min_h_exp+1, max_w_exp-min_w_exp+1),
                                      mode='trilinear', align_corners=False)[0,0]
        else:
            logits_crop = logits_resized

        # 累积概率和权重（使用预定义的权重）
        prob_crop = torch.sigmoid(logits_crop)
        current_weight = scale_weights[scale_idx]
        prob_accum[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1] += prob_crop * current_weight
        weight_accum[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1] += current_weight

        # 计算当前尺度的dice用于调试
        logits_temp = logits_global_single.clone()
        logits_temp[min_d_exp:max_d_exp+1, min_h_exp:max_h_exp+1, min_w_exp:max_w_exp+1] = logits_crop
        # 这里无法计算dice因为没有label，仅打印尺寸信息
        print(f'  Scale {roi_size} (weight={current_weight:.2f}): ROI expanded to [{min_d_exp}:{max_d_exp+1}, {min_h_exp}:{max_h_exp+1}, {min_w_exp}:{max_w_exp+1}]')

    # 加权平均
    prob_final = prob_accum / torch.clamp(weight_accum, min=1e-6)

    # 只在有权重的区域更新，其他区域保持原始结果
    mask = weight_accum > 0
    result_prob = torch.sigmoid(logits_global_single)
    result_prob[mask] = prob_final[mask]

    return result_prob


def set_parse():
    # %% set up parser
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_mode", default=True, type=bool)
    parser.add_argument("--resume", type = str, default = '')
    parser.add_argument("-infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
    parser.add_argument('-work_dir', type=str, default='./work_dir')
    ### demo
    parser.add_argument('--demo_config', type=str, required=True)
    parser.add_argument("--clip_ckpt", type = str, default = './config/clip')
    args = parser.parse_args()
    return args

def dice_score(preds, labels):  # on GPU
    assert preds.shape[0] == labels.shape[0], "predict & target batch size don't match\n" + str(preds.shape) + str(labels.shape)
    predict = preds.view(1, -1) # 形状从(D,H,W)变为(1, D*H*W)
    target = labels.view(1, -1)
    if target.shape[1] < 1e8:
        predict = predict.cuda()
        target = target.cuda()
    predict = torch.sigmoid(predict) # 将logits值转换为概率值
    predict = torch.where(predict > 0.5, 1., 0.) #概率值二值化

    tp = torch.sum(torch.mul(predict, target))
    den = torch.sum(predict) + torch.sum(target) + 1
    dice = 2 * tp / den

    if target.shape[1] < 1e8:
        predict = predict.cpu()
        target = target.cpu()
    return dice

def zoom_in_zoom_out(args, segvol_model, image, image_resize, gt3D, gt3D_resize, categories=None):
    #image: shape=(1,1,D,H,W)
    #gt3D: shape=(1,num_categories,D,H,W)
    #gt3D_resize: shape=(1,num_categories,32,256,256) 根据默认的 spatial_size 参数
    #categories: list of str
    #image_single、label_single: shape=(D,H,W)
    logits_labels_record = {} # 记录每个类别的dice得分、图像、点提示、框提示、预测掩模（logits值）、真实掩模
    image_single_resize = image_resize
    image_single = image[0,0]
    ori_shape = image_single.shape
    for item_idx in range(len(categories)): #item_idx = 0
        # get label to generate prompts
        label_single = gt3D[0][item_idx]
        label_single_resize = gt3D_resize[0][item_idx]
        # skip meaningless categories
        if torch.sum(label_single) == 0:
            print('No object, skip')
            continue
        # generate prompts
        text_single = categories[item_idx] if args.use_text_prompt else None
        if categories is not None: print(f'inference |{categories[item_idx]}| target...')
        points_single = None
        box_single = None
        if args.use_point_prompt:
            point, point_label = select_points(label_single_resize, num_positive_extra=3, num_negative_extra=3)
            points_single = (point.unsqueeze(0).float().cuda(), point_label.unsqueeze(0).float().cuda())
            binary_points_resize = build_binary_points(point, point_label, label_single_resize.shape)
        if args.use_box_prompt:
            box_single = generate_box(label_single_resize).unsqueeze(0).float().cuda()
            binary_cube_resize = build_binary_cube(box_single, binary_cube_shape=label_single_resize.shape)

        ####################
        # zoom-out inference:
        print('--- zoom out inference ---')
        print(f'use text-prompt [{text_single!=None}], use box-prompt [{box_single!=None}], use point-prompt [{points_single!=None}]')
        with torch.no_grad():
            # 1. 对缩放后的图像进行推理，得到模型预测的分割结果（logits值）
            logits_global_single = segvol_model(image_single_resize.cuda(),
                                                text=text_single,
                                                boxes=box_single,
                                                points=points_single) #logits_global_single: 模型预测的分割结果（logits值）

        # 2. 将预测结果从缩放尺寸恢复到原始尺寸
        logits_global_single = F.interpolate(
                logits_global_single.cpu(),
                size=ori_shape, mode='nearest')[0][0]

        # build prompt reflection for zoom-in
        if args.use_point_prompt:
            binary_points = F.interpolate(
                binary_points_resize.unsqueeze(0).unsqueeze(0).float(),
                size=ori_shape, mode='nearest')[0][0]
        if args.use_box_prompt:
            binary_cube = F.interpolate(
                binary_cube_resize.unsqueeze(0).unsqueeze(0).float(),
                size=ori_shape, mode='nearest')[0][0]
        zoom_out_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze()) #(pred, label)

        # 打印第一次zoom-out得到的ROI包围框shape
        pred_bin = (torch.sigmoid(logits_global_single) > 0.5)
        nz = torch.nonzero(pred_bin)
        if nz.numel() > 0:
            min_d_roi = nz[:,0].min().item()
            max_d_roi = nz[:,0].max().item()
            min_h_roi = nz[:,1].min().item()
            max_h_roi = nz[:,1].max().item()
            min_w_roi = nz[:,2].min().item()
            max_w_roi = nz[:,2].max().item()
            roi_shape = (max_d_roi - min_d_roi + 1, max_h_roi - min_h_roi + 1, max_w_roi - min_w_roi + 1)
            print(f'First zoom-out ROI bounding box: [{min_d_roi}:{max_d_roi+1}, {min_h_roi}:{max_h_roi+1}, {min_w_roi}:{max_w_roi+1}]')
            print(f'First zoom-out ROI shape: {roi_shape}')
        else:
            print('First zoom-out: No foreground detected!')

        logits_labels_record[categories[item_idx]] = (
            zoom_out_dice,
            image_single,
            points_single,
            box_single,
            logits_global_single,
            label_single)
        print(f'zoom out inference done with zoom_out_dice: {zoom_out_dice:.4f}')
        if not args.use_zoom_in:
            continue

        ####################
        # zoom-in inference:
        min_d, min_h, min_w, max_d, max_h, max_w = logits2roi_coor(args.spatial_size, logits_global_single)
        if min_d is None:
            print('Fail to detect foreground!')
            continue

        # ===== 多尺度ROI融合：使用多个填充尺寸进行推理并融合 =====
        if getattr(args, 'use_multi_scale_fusion', False):
            print('>>> Using multi-scale ROI fusion')
            prob_final = multi_scale_roi_fusion(
                args, segvol_model, image_single, logits_global_single, text_single,
                binary_cube if args.use_box_prompt else None,
                binary_points if args.use_point_prompt else None
            )
            logits_global_single = torch.logit(torch.clamp(prob_final, 1e-6, 1-1e-6))

            # 记录融合结果
            fusion_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze())
            logits_labels_record[categories[item_idx]] = (
                fusion_dice,
                image_single,
                points_single,
                box_single,
                logits_global_single,
                label_single)
            print(f'===> multi-scale fusion dice {fusion_dice:.4f} <===')
            continue

        # ===== 单次zoom-out：将ROI扩充/对齐到roi_expand_size后直接再做一次zoom-out =====
        if getattr(args, 'use_single_zoom_out', False):
            # 使用与 logits2roi_coor 一致的取整与补足逻辑来确定ROI裁剪坐标
            roi_size = getattr(args, 'roi_expand_size', args.spatial_size)
            min_d, min_h, min_w, max_d, max_h, max_w = logits2roi_coor(roi_size, logits_global_single)
            if min_d is None:
                print('No foreground detected for ROI expansion!')
                continue
            # 转为Python int，避免后续切片的类型不一致
            min_d, min_h, min_w = int(min_d), int(min_h), int(min_w)
            max_d, max_h, max_w = int(max_d), int(max_h), int(max_w)

            # 按坐标裁剪ROI
            crop = image_single[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1].unsqueeze(0).unsqueeze(0)

            # 但最终输入模型时，还是resize到spatial_size确保兼容性
            target_size = args.spatial_size
            need_resize = (crop.shape[2:] != target_size)
            crop_resized = F.interpolate(crop, size=target_size, mode='trilinear', align_corners=False) if need_resize else crop

            boxes = None
            points = None
            if args.use_box_prompt:
                # 使用裁剪到ROI的框二值图，resize到模型输入尺度后生成box
                window_binary = binary_cube[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1]
                if need_resize:
                    window_binary = F.interpolate(window_binary.unsqueeze(0).unsqueeze(0).float(), size=target_size, mode='nearest')[0][0]
                boxes = generate_box(window_binary.squeeze()).unsqueeze(0).float().cuda()
            if args.use_point_prompt:
                window_points = binary_points[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1]
                if need_resize:
                    window_points = F.interpolate(window_points.unsqueeze(0).unsqueeze(0).float(), size=target_size, mode='nearest')[0][0]
                point, point_label = select_points(window_points.squeeze())
                points = (point.unsqueeze(0).float().cuda(), point_label.unsqueeze(0).float().cuda())

            with torch.no_grad():
                logits_resized = segvol_model(crop_resized.cuda(), text=text_single, boxes=boxes, points=points)
                logits_resized = logits_resized.cpu()[0,0]
            # 映射回裁剪尺寸并回填
            if need_resize:
                logits_crop = F.interpolate(logits_resized.unsqueeze(0).unsqueeze(0), size=(max_d-min_d+1, max_h-min_h+1, max_w-min_w+1), mode='trilinear', align_corners=False)[0,0]
            else:
                logits_crop = logits_resized
            logits_global_single[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1] = logits_crop

            zoom2_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze())
            logits_labels_record[categories[item_idx]] = (
                zoom2_dice,
                image_single,
                points_single,
                box_single,
                logits_global_single,
                label_single)
            print(f'===> second zoom-out dice {zoom2_dice:.4f} (ROI expanded to {roi_size}, model input: {target_size}) <===')
            continue

        # Crop roi
        image_single_cropped = image_single[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1].unsqueeze(0).unsqueeze(0)
        global_preds = (torch.sigmoid(logits_global_single[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1])>0.5).long()

        assert not (args.use_box_prompt and args.use_point_prompt) # 不能同时使用框提示和点提示
        prompt_reflection = None
        if args.use_box_prompt:
            # 裁剪ROI区域的二值框图
            binary_cube_cropped = binary_cube[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1]
            prompt_reflection = (
                binary_cube_cropped.unsqueeze(0).unsqueeze(0),
                global_preds.unsqueeze(0).unsqueeze(0)
            )
        if args.use_point_prompt:
            # 裁剪ROI区域的二值点图
            binary_points_cropped = binary_points[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1]
            # 构造提示反馈，包含两部分信息
            prompt_reflection = (
                binary_points_cropped.unsqueeze(0).unsqueeze(0), # 第一部分：裁剪后的二值化点图
                global_preds.unsqueeze(0).unsqueeze(0) # 第二部分：zoom-out阶段的预测结果
            )

        ## inference
        with torch.no_grad():
            logits_single_cropped = sliding_window_inference(
                    image_single_cropped.cuda(), prompt_reflection,
                    args.spatial_size, 1, segvol_model, args.infer_overlap,
                    text=text_single,
                    use_box=args.use_box_prompt,
                    use_point=args.use_point_prompt,
                )
            logits_single_cropped = logits_single_cropped.cpu().squeeze()
        logits_global_single[min_d:max_d+1, min_h:max_h+1, min_w:max_w+1] = logits_single_cropped
        zoom_in_dice = dice_score(logits_global_single.squeeze(), label_single.squeeze())
        logits_labels_record[categories[item_idx]] = (
            zoom_in_dice,
            image_single,
            points_single,
            box_single,
            logits_global_single,
            label_single)
        print(f'===> zoom out dice {zoom_out_dice:.4f} -> zoom-out-zoom-in dice {zoom_in_dice:.4f} <===')
    return logits_labels_record

def inference_single_ct(args, segvol_model, data_item, categories):
    segvol_model.eval()
    image, gt3D = data_item["image"].float(), data_item["label"]
    image_zoom_out, gt3D__zoom_out = data_item["zoom_out_image"].float(), data_item['zoom_out_label']

    logits_labels_record = zoom_in_zoom_out(
        args, segvol_model,
        image.unsqueeze(0), image_zoom_out.unsqueeze(0),
        gt3D.unsqueeze(0), gt3D__zoom_out.unsqueeze(0),
        categories=categories)

    # visualize
    if args.visualize:
        for target, values in logits_labels_record.items():
            dice_score, image, point_prompt, box_prompt, logits, labels = values
            print(f'{target} result with Dice score {dice_score:.4f} visualizing')
            draw_result(target + f"-Dice {dice_score:.4f}", image, box_prompt, point_prompt, logits, labels, args.spatial_size, args.work_dir)

    # === 保存预测掩模为nii.gz ===
    # 获取原始CT的SimpleITK对象
    # 这里直接用data_item['image']的空间信息，实际应从原始nii读取
    # 更通用做法：在process_ct_gt返回meta信息，或在此处重新读取原始nii
    # 这里假设demo_config为config文件路径，需从config中获取ct文件路径
    with open(args.demo_config, 'r') as file:
        config_dict = json.load(file)
    ct_nii_path = config_dict['demo_case']['ct_path']
    sitk_img = sitk.ReadImage(ct_nii_path)
    origin = sitk_img.GetOrigin()
    spacing = sitk_img.GetSpacing()
    direction = sitk_img.GetDirection()

    # 创建predictions文件夹
    pred_dir = os.path.join(args.work_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)

    for target, values in logits_labels_record.items():
        dice_score, image, point_prompt, box_prompt, logits, labels = values
        # logits: torch.Tensor, shape=(D,H,W)
        pred_mask = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(np.uint8)
        # 保存为nii.gz
        out_img = sitk.GetImageFromArray(pred_mask)
        out_img.SetOrigin(origin)
        out_img.SetSpacing(spacing)
        out_img.SetDirection(direction)
        out_path = os.path.join(pred_dir, f"{target}_pred.nii.gz")
        sitk.WriteImage(out_img, out_path)
        print(f"Saved prediction mask for {target} to {out_path}")

def main(args):
    gpu = 0
    torch.cuda.set_device(gpu)
    # build model
    sam_model = sam_model_registry['vit'](args=args)
    segvol_model = SegVol(
                        image_encoder=sam_model.image_encoder,
                        mask_decoder=sam_model.mask_decoder,
                        prompt_encoder=sam_model.prompt_encoder,
                        clip_ckpt=args.clip_ckpt,
                        roi_size=args.spatial_size,
                        patch_size=args.patch_size,
                        test_mode=args.test_mode,
                        ).cuda()
    segvol_model = torch.nn.DataParallel(segvol_model, device_ids=[gpu])

    # load param
    if os.path.isfile(args.resume):
        ## Map model to be loaded to specified single GPU
        loc = 'cuda:{}'.format(gpu)
        checkpoint = torch.load(args.resume, map_location=loc)
        segvol_model.load_state_dict(checkpoint['model'], strict=True)
        print("loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))

    # load demo config
    with open(args.demo_config, 'r') as file:
        config_dict = json.load(file)
    ct_path, gt_path, categories = config_dict['demo_case']['ct_path'], config_dict['demo_case']['gt_path'], config_dict['categories']

    # preprocess for data
    data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size) #data_item 是字典类型，包含image、label、zoom_out_image、zoom_out_label

    # seg config for prompt & zoom-in-zoom-out
    args.use_zoom_in = True
    args.use_text_prompt = True
    args.use_box_prompt = True
    args.use_point_prompt = False
    args.visualize = True

    inference_single_ct(args, segvol_model, data_item, categories)

if __name__ == "__main__":
    args = set_parse()

    # 多尺度融合选项（优先级最高）
    if not hasattr(args, 'use_multi_scale_fusion'):
        args.use_multi_scale_fusion = False  # 默认启用多尺度融合
    # 新增：启用“单次zoom-out替代滑窗”
    if not hasattr(args, 'use_single_zoom_out'):
        args.use_single_zoom_out = True
    # 新增：ROI扩充尺寸超参数，用于单次zoom-out
    if not hasattr(args, 'roi_expand_size'):
        args.roi_expand_size = (32, 256, 256)  # 默认扩充到 [48, 256, 256]
    main(args)
