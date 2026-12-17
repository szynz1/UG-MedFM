# import argparse
# import os
# import torch
# import torch.nn.functional as F
# import json
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.ticker import NullLocator
# from segment_anything_volumetric import sam_model_registry
# from network.model import SegVol
# from data_process.demo_data_process import process_ct_gt
# import monai.transforms as transforms
# from utils.monai_inferers_utils import sliding_window_inference, generate_box, select_points, build_binary_cube, \
#     build_binary_points, logits2roi_coor
# from utils.visualize import draw_result
# from tqdm import tqdm
# import warnings
# import math
# import random

# # 使用 MONAI 作为TTA增强后端
# from monai.transforms import (
#     RandFlip, RandScaleIntensity, RandShiftIntensity,
#     RandGaussianNoise, RandGaussianSmooth,
# )
# from monai.utils import set_determinism

# warnings.filterwarnings('ignore')


# class SimpleCompose:
#     """轻量Compose：仅顺序执行transforms，不在__init__中设置随机种子。
#     提供set_random_state以手动设置每个子变换的种子，避免MONAI Compose的溢出问题。
#     """
#     def __init__(self, transforms_list):
#         self.transforms = list(transforms_list)

#     def __call__(self, data):
#         out = data
#         for t in self.transforms:
#             out = t(out)
#         return out

#     def set_random_state(self, seed=None):
#         safe_seed = None if seed is None else int(seed) % 2147483647
#         for t in self.transforms:
#             if hasattr(t, 'set_random_state'):
#                 try:
#                     t.set_random_state(seed=safe_seed)
#                 except Exception:
#                     pass


# class TTATransforms:
#     """基于MONAI的测试时间增强变换类"""

#     def __init__(self):
#         """初始化MONAI变换策略"""
#         # 保守的参数设置（与训练数据一致）
#         self.scale_factors = 0.05      # RandScaleIntensity factors范围
#         self.shift_offsets = 0.02      # RandShiftIntensity offsets范围  
#         self.noise_std = (0.003, 0.008)     # RandGaussianNoise std范围
#         self.smooth_sigma = (0.15, 0.30)    # RandGaussianSmooth sigma范围

#     def generate_combination_strategies(self, n_versions=10, seed=42):
#         """生成10个固定的MONAI TTA组合策略"""
#         # 设置随机种子确保策略生成的可复现性
#         np.random.seed(seed)
        
#         # 确保seed在安全范围内，避免MONAI的整数溢出问题
#         safe_seed = seed % 2147483647  # 限制在int32最大值以内
#         set_determinism(seed=safe_seed)
        
#         # 预定义的10个策略组合，包含训练时使用的RandFlip、RandScaleIntensity、RandShiftIntensity
#         strategies = []
        
#         # 策略1: Flip(D轴) + RandScaleIntensity
#         flip1 = RandFlip(spatial_axis=0, prob=1.0)
#         flip1._flip_axis = 0  # 手动保存轴信息
#         strategy1 = SimpleCompose([
#             flip1,
#             RandScaleIntensity(factors=self.scale_factors, prob=1.0)
#         ])
        
#         # 策略2: Flip(H轴) + RandShiftIntensity  
#         flip2 = RandFlip(spatial_axis=1, prob=1.0)
#         flip2._flip_axis = 1  # 手动保存轴信息
#         strategy2 = SimpleCompose([
#             flip2,
#             RandShiftIntensity(offsets=self.shift_offsets, prob=1.0)
#         ])
        
#         # 策略3: Flip(W轴) + RandGaussianNoise
#         flip3 = RandFlip(spatial_axis=2, prob=1.0)
#         flip3._flip_axis = 2  # 手动保存轴信息
#         strategy3 = SimpleCompose([
#             flip3,
#             RandGaussianNoise(mean=0.0, std=max(self.noise_std), prob=1.0)
#         ])
        
#         # 策略4: RandScaleIntensity + RandShiftIntensity (训练时的核心组合)
#         strategy4 = SimpleCompose([
#             RandScaleIntensity(factors=0.04, prob=1.0),
#             RandShiftIntensity(offsets=self.shift_offsets, prob=1.0)
#         ])
        
#         # 策略5: RandScaleIntensity + RandGaussianNoise
#         strategy5 = SimpleCompose([
#             RandScaleIntensity(factors=0.03, prob=1.0),
#             RandGaussianNoise(mean=0.0, std=max(self.noise_std), prob=1.0)
#         ])
        
#         # 策略6: RandShiftIntensity + RandGaussianSmooth
#         strategy6 = SimpleCompose([
#             RandShiftIntensity(offsets=0.03, prob=1.0),
#             RandGaussianSmooth(sigma_x=self.smooth_sigma, sigma_y=self.smooth_sigma, 
#                              sigma_z=self.smooth_sigma, prob=1.0)
#         ])
        
#         # 策略7: 随机轴翻转 + RandShiftIntensity + RandGaussianNoise
#         random_axis = np.random.choice([0, 1, 2])  # 基于seed的可复现随机轴
#         flip7 = RandFlip(spatial_axis=random_axis, prob=1.0)
#         flip7._flip_axis = random_axis  # 手动保存轴信息
#         strategy7 = SimpleCompose([
#             flip7,
#             RandShiftIntensity(offsets=0.015, prob=1.0),
#             RandGaussianNoise(mean=0.0, std=0.003, prob=1.0)
#         ])
        
#         # 策略8: RandScaleIntensity + RandGaussianSmooth (强度变换组合)
#         strategy8 = SimpleCompose([
#             RandScaleIntensity(factors=0.07, prob=1.0),
#             RandGaussianSmooth(sigma_x=(0.05, 0.15), sigma_y=(0.05, 0.15), 
#                              sigma_z=(0.05, 0.15), prob=1.0)
#         ])
        
#         # 策略9: Flip(D轴) + RandScaleIntensity + RandShiftIntensity (三重组合)
#         flip9 = RandFlip(spatial_axis=0, prob=1.0)
#         flip9._flip_axis = 0  # 手动保存轴信息
#         strategy9 = SimpleCompose([
#             flip9,
#             RandScaleIntensity(factors=0.03, prob=1.0),
#             RandShiftIntensity(offsets=0.02, prob=1.0)
#         ])
        
#         # 策略10: Flip(H轴) + RandScaleIntensity + RandShiftIntensity (最保守组合)
#         flip10 = RandFlip(spatial_axis=1, prob=1.0)
#         flip10._flip_axis = 1  # 手动保存轴信息
#         strategy10 = SimpleCompose([
#             flip10,
#             RandScaleIntensity(factors=0.02, prob=1.0),
#             RandShiftIntensity(offsets=0.01, prob=1.0)
#         ])
        
#         strategies = [strategy1, strategy2, strategy3, strategy4, strategy5, 
#                      strategy6, strategy7, strategy8, strategy9, strategy10]
        
#         # 为每个策略设置确定性的随机状态（使用安全的种子值）
#         for i, strategy in enumerate(strategies):
#             strategy_seed = (safe_seed + i) % 2147483647
#             try:
#                 strategy.set_random_state(seed=strategy_seed)
#             except (OverflowError, TypeError):
#                 # 如果Compose的set_random_state失败，手动设置每个变换
#                 for transform in strategy.transforms:
#                     if hasattr(transform, 'set_random_state'):
#                         try:
#                             transform.set_random_state(seed=strategy_seed)
#                         except (OverflowError, TypeError):
#                             pass  # 跳过有问题的变换
        
#         return strategies[:n_versions]

#     def apply_transform_with_inverse(self, transform_compose, image, image_resize, gt3D, gt3D_resize, seed_offset=0):
#         """应用MONAI变换并返回逆变换函数
        
#         Args:
#             transform_compose: MONAI Compose变换
#             image: [D,H,W] 原始图像
#             image_resize: [C,D,H,W] 缩放图像  
#             gt3D: [D,H,W] GT标签
#             gt3D_resize: [C,D,H,W] 缩放GT标签
#             seed_offset: 随机种子偏移
            
#         Returns:
#             tuple: (transformed_image, transformed_image_resize, transformed_gt3D, transformed_gt3D_resize, inverse_func)
#         """
#         # 设置随机种子确保可复现性（避免整数溢出）
#         safe_seed = (42 + seed_offset) % 2147483647
#         set_determinism(seed=safe_seed)
#         for transform in transform_compose.transforms:
#             if hasattr(transform, 'set_random_state'):
#                 try:
#                     transform.set_random_state(seed=safe_seed)
#                 except (OverflowError, TypeError):
#                     pass  # 跳过有问题的变换
        
#         # 记录需要几何逆变换的操作
#         flip_axes = []
        
#         # 解析变换类型
#         for transform in transform_compose.transforms:
#             if isinstance(transform, RandFlip):
#                 # 优先使用我们手动保存的轴信息
#                 if hasattr(transform, '_flip_axis'):
#                     flip_axes.append(transform._flip_axis)
#                 elif hasattr(transform, 'spatial_axis'):
#                     flip_axes.append(transform.spatial_axis)
#                 else:
#                     print(f"警告：无法获取RandFlip的spatial_axis，跳过该变换的逆操作")
#                     continue
        
#         # 确保输入是浮点类型
#         if not image.is_floating_point():
#             image = image.float()
#         if not image_resize.is_floating_point():
#             image_resize = image_resize.float()
        
#         # MONAI变换期望channel-first格式，确保所有输入都是4D [C, D, H, W]
#         # 如果是3D张量，添加channel维度
#         image_needs_squeeze = False
#         if len(image.shape) == 3:
#             image = image.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
#             image_needs_squeeze = True
        
#         image_resize_needs_squeeze = False
#         if len(image_resize.shape) == 3:
#             image_resize = image_resize.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
#             image_resize_needs_squeeze = True
        
#         gt3D_needs_squeeze = False
#         if len(gt3D.shape) == 3:
#             gt3D = gt3D.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
#             gt3D_needs_squeeze = True
        
#         gt3D_resize_needs_squeeze = False
#         if len(gt3D_resize.shape) == 3:
#             gt3D_resize = gt3D_resize.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
#             gt3D_resize_needs_squeeze = True
        
#         # 记录原始数据范围用于clamp
#         img_min, img_max = torch.min(image), torch.max(image)
#         img_resize_min, img_resize_max = torch.min(image_resize), torch.max(image_resize)
        
#         # 应用变换到图像
#         try:
#             # 对原始图像应用变换
#             transformed_image = transform_compose(image)
#             transformed_image = torch.clamp(transformed_image, img_min, img_max)
            
#             # 对缩放图像应用变换
#             transformed_image_resize = transform_compose(image_resize)  
#             transformed_image_resize = torch.clamp(transformed_image_resize, img_resize_min, img_resize_max)
            
#             # 对几何变换（翻转），同步应用到GT标签
#             transformed_gt3D = gt3D
#             transformed_gt3D_resize = gt3D_resize
            
#             if flip_axes:
#                 for axis in flip_axes:
#                     # 为GT标签创建相同的翻转变换
#                     flip_transform = RandFlip(spatial_axis=axis, prob=1.0)
#                     flip_transform._flip_axis = axis  # 保存轴信息
#                     try:
#                         flip_transform.set_random_state(seed=safe_seed)
#                     except (OverflowError, TypeError):
#                         pass  # 跳过种子设置，使用默认行为
                    
#                     transformed_gt3D = flip_transform(transformed_gt3D)
#                     transformed_gt3D_resize = flip_transform(transformed_gt3D_resize)
            
#             # 如果原始输入是3D，移除channel维度
#             if image_needs_squeeze:
#                 transformed_image = transformed_image.squeeze(0)
#             if image_resize_needs_squeeze:
#                 transformed_image_resize = transformed_image_resize.squeeze(0)
#             if gt3D_needs_squeeze:
#                 transformed_gt3D = transformed_gt3D.squeeze(0)
#             if gt3D_resize_needs_squeeze:
#                 transformed_gt3D_resize = transformed_gt3D_resize.squeeze(0)
            
#         except Exception as e:
#             print(f"变换应用失败: {e}")
#             # 出错时返回原始数据
#             return image, image_resize, gt3D, gt3D_resize, lambda x: x
        
#         # 定义逆变换函数（主要是翻转的逆操作）
#         def inverse_transform(logits):
#             """对logits应用逆变换"""
#             if flip_axes:
#                 result = logits
#                 # 翻转的逆操作就是再翻转一次
#                 # 确保axis在有效范围内
#                 num_dims = len(result.shape)
#                 for axis in reversed(flip_axes):
#                     if axis < num_dims:
#                         result = torch.flip(result, dims=[axis])
#                     else:
#                         print(f"警告：翻转轴 {axis} 超出张量维度 {num_dims}，跳过")
#                 return result
#             return logits
        
#         return transformed_image, transformed_image_resize, transformed_gt3D, transformed_gt3D_resize, inverse_transform






# class UncertaintyAnalyzer:
#     """不确定度分析器 - 使用方差作为体素不确定度指标"""

#     def __init__(self, model, args, device='cuda'):
#         self.model = model
#         self.args = args
#         self.device = device
#         self.tta_transforms = TTATransforms()

#     def dice_score(self, preds, labels):
#         """计算Dice分数"""
#         if preds.device != labels.device:
#             labels = labels.to(preds.device)

#         predict = torch.sigmoid(preds).flatten()
#         target = labels.flatten().float()

#         predict = (predict > 0.5).float()

#         intersection = torch.sum(predict * target)
#         total = torch.sum(predict) + torch.sum(target)

#         if total == 0:
#             return 1.0

#         dice = (2.0 * intersection) / (total + 1e-8)
#         return dice.cpu().item()

#     def predict_with_tta(self, image, image_resize, gt3D, gt3D_resize, categories, n_tta=10, strategies=None, seed=None):
#         """使用TTA进行预测，计算方差不确定度
#         - strategies: 可选，传入一个长度为 n_tta 的列表，每个元素是一个由若干变换函数组成的列表
#         - seed: 可选，若提供，则在每次 TTA 循环开始时以 (seed + i) 复位 random/np/torch 的随机种子，确保不同CT复用相同的随机参数序列
#         """
#         print(f"开始TTA预测，生成{n_tta}个组合增强策略...")

#         predictions = []
#         dice_scores = []
#         strategy_descriptions = []

#         # 生成或使用外部给定的组合变换策略（MONAI Compose对象）
#         if strategies is None:
#             strategies = self.tta_transforms.generate_combination_strategies(n_tta, seed=seed or 42)

#         for i, transform_compose in enumerate(tqdm(strategies, desc="TTA预测")):
#             try:
#                 # 若指定了随机种子，确保不同CT使用完全相同的随机参数序列
#                 if seed is not None:
#                     import random
#                     random.seed(seed + i)
#                     np.random.seed(seed + i)
#                     torch.manual_seed(seed + i)

#                 # 创建策略描述（MONAI变换）
#                 transform_names = [type(t).__name__ for t in transform_compose.transforms]
#                 strategy_desc = f"策略{i + 1}: {' + '.join(transform_names)}"
#                 strategy_descriptions.append(strategy_desc)

#                 # 使用新的MONAI变换接口
#                 current_image, current_image_resize, current_gt3D, current_gt3D_resize, inverse_func = \
#                     self.tta_transforms.apply_transform_with_inverse(
#                         transform_compose, image[0], image_resize[0], 
#                         gt3D[0], gt3D_resize[0], seed_offset=i
#                     )

#                 # 预测
#                 with torch.no_grad():
#                     logits = self.zoom_in_zoom_out_single(
#                         current_image.unsqueeze(0), current_image_resize.unsqueeze(0),
#                         current_gt3D.unsqueeze(0), current_gt3D_resize.unsqueeze(0), categories[0]
#                     )

#                     if logits is not None:
#                         # 应用逆变换
#                         logits_original = inverse_func(logits)

#                         prob_map = torch.sigmoid(logits_original)
#                         predictions.append(prob_map.cpu().half())  # 立即移到CPU并转为半精度float16以节省内存

#                         dice = self.dice_score(logits_original, gt3D[0])
#                         dice_scores.append(dice)

#                         print(f"{strategy_desc}: Dice = {dice:.4f}")

#                         # 清理GPU上的中间变量
#                         del logits, logits_original, prob_map
#                     else:
#                         print(f"{strategy_desc}: 预测失败，跳过")

#                 # 清理当前循环的变量并回收显存
#                 del current_image, current_image_resize, current_gt3D, current_gt3D_resize

#                 if torch.cuda.is_available():
#                     torch.cuda.empty_cache()

#             except Exception as e:
#                 print(f"策略{i + 1}执行失败: {str(e)}")
#                 if torch.cuda.is_available():
#                     torch.cuda.empty_cache()
#                 continue

#         if len(predictions) == 0:
#             print("❌ 警告：没有成功的TTA预测")
#             return None, None, [], []

#         print(f"\n🎯 TTA预测完成！成功预测次数: {len(predictions)}/{n_tta}")
#         # print(f"🔧 使用的组合策略:")
#         # for i, desc in enumerate(strategy_descriptions[:len(predictions)]):
#         #     print(f"  {desc}")

#         # 计算方差不确定度
#         predictions_tensor = torch.stack(predictions).cpu()  # (n_tta, D, H, W)

#         # 计算均值预测
#         # 注意：计算统计量时转回float32以保证精度
#         mean_pred = torch.mean(predictions_tensor.float(), dim=0)

#         # 计算逐体素方差作为不确定度指标 (使用有偏方差 unbiased=False，确保最大值为0.25)
#         variance_uncertainty = torch.var(predictions_tensor.float(), dim=0, unbiased=False)

#         dice_stats = {
#             'mean': float(np.mean(dice_scores)),
#             'std': float(np.std(dice_scores)),
#             'min': float(np.min(dice_scores)),
#             'max': float(np.max(dice_scores))
#         }

#         print(f"📊 TTA统计结果:")
#         print(f"  Dice分数: {dice_stats['mean']:.4f} ± {dice_stats['std']:.4f}")
#         print(f"  方差不确定度均值: {float(torch.mean(variance_uncertainty).item()):.6f}")
#         print(f"  方差不确定度最大值: {float(torch.max(variance_uncertainty).item()):.6f}")

#         return mean_pred, variance_uncertainty, dice_scores, strategy_descriptions, predictions_tensor

#     def zoom_in_zoom_out_single(self, image, image_resize, gt3D, gt3D_resize, category):
#         """单个类别推理"""
#         image_single_resize = image_resize
#         image_single = image[0, 0]
#         ori_shape = image_single.shape

#         label_single = gt3D[0][0]
#         label_single_resize = gt3D_resize[0][0]

#         if torch.sum(label_single) == 0:
#             return None

#         text_single = category if self.args.use_text_prompt else None
#         points_single = None
#         box_single = None

#         if self.args.use_box_prompt:
#             box_single = generate_box(label_single_resize).unsqueeze(0).float().cuda()
#             binary_cube_resize = build_binary_cube(box_single, binary_cube_shape=label_single_resize.shape)

#         # zoom-out推理
#         with torch.no_grad():
#             logits_global_single = self.model(image_single_resize.cuda(),
#                                               text=text_single,
#                                               boxes=box_single,
#                                               points=points_single)

#         logits_global_single = F.interpolate(
#             logits_global_single.cpu(),
#             size=ori_shape, mode='nearest')[0][0]

#         if not self.args.use_zoom_in:
#             return logits_global_single

#         # zoom-in推理
#         min_d, min_h, min_w, max_d, max_h, max_w = logits2roi_coor(self.args.spatial_size, logits_global_single)
#         if min_d is None:
#             return logits_global_single

#         # 打印三维包围盒尺寸与坐标
#         bbox_d = max_d - min_d + 1
#         bbox_h = max_h - min_h + 1
#         bbox_w = max_w - min_w + 1
#         #print(f"ROI bbox size (D,H,W): ({bbox_d}, {bbox_h}, {bbox_w}); coords: D[{min_d},{max_d}], H[{min_h},{max_h}], W[{min_w},{max_w}]")

#         image_single_cropped = image_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1].unsqueeze(0).unsqueeze(0)
#         global_preds = (
#                     torch.sigmoid(logits_global_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1]) > 0.5).long()

#         if self.args.use_box_prompt:
#             binary_cube = F.interpolate(
#                 binary_cube_resize.unsqueeze(0).unsqueeze(0).float(),
#                 size=ori_shape, mode='nearest')[0][0]
#             binary_cube_cropped = binary_cube[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1]
#             prompt_reflection = (
#                 binary_cube_cropped.unsqueeze(0).unsqueeze(0),
#                 global_preds.unsqueeze(0).unsqueeze(0)
#             )

#             with torch.no_grad():
#                 logits_single_cropped = sliding_window_inference(
#                     image_single_cropped.cuda(), prompt_reflection,
#                     self.args.spatial_size, 1, self.model, self.args.infer_overlap,
#                     text=text_single,
#                     use_box=self.args.use_box_prompt,
#                     use_point=self.args.use_point_prompt,
#                 )
#                 logits_single_cropped = logits_single_cropped.cpu().squeeze()

#             logits_global_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1] = logits_single_cropped

#         return logits_global_single

#     def baseline_prediction(self, image, image_resize, gt3D, gt3D_resize, categories):
#         """单次基线预测（不使用TTA）"""
#         print("🔍 执行基线预测（无TTA）...")

#         with torch.no_grad():
#             logits = self.zoom_in_zoom_out_single(
#                 image, image_resize, gt3D, gt3D_resize, categories[0]
#             )

#             if logits is not None:
#                 prob_map = torch.sigmoid(logits)
#                 dice = self.dice_score(logits, gt3D[0])
#                 print(f"基线预测 Dice = {dice:.4f}")
#                 return prob_map, dice
#             else:
#                 print("基线预测失败")
#                 return None, 0.0

#     def compute_dice_reject_curve(self, prob_map: torch.Tensor, gt_label: torch.Tensor,
#                                   uncertainty: torch.Tensor, num_points: int = 21,
#                                   max_reject: float = 0.95):
#         """计算体素级 Dice-Reject 曲线数据（在 预测前景 与 GT 前景 的并集上进行）。
#         - prob_map: [D,H,W] 概率图（0-1）
#         - gt_label: [D,H,W] 二值GT（0/1）
#         - uncertainty: [D,H,W] 体素级不确定度（方差或其他）
#         - num_points: 采样点数
#         - max_reject: 最大拒绝比例（例如0.95表示最多拒绝95%体素）
#         返回: rejection_rates(list), dice_scores(list), best_reject_rate(float), best_dice(float), accepted_gt_voxels_at_best(int)
#         """
#         # 转换为numpy数组进行计算
#         prob = prob_map.detach().cpu().numpy()
#         gt = gt_label.detach().cpu().numpy()
#         gt = (gt > 0.5).astype(np.uint8)
#         unc = uncertainty.detach().cpu().numpy()

#         # 用 variance 作为不确定度分数（展平为一维，后续根据并集mask索引）
#         uncert_flat = unc.flatten()
#         pred_bin_flat = (prob >= 0.5).astype(np.uint8).flatten()
#         gt_bin_flat = gt.flatten()

#         # 仅在“预测前景 与 GT前景 的并集”上做拒绝分析
#         union_mask_flat = ((pred_bin_flat == 1) | (gt_bin_flat == 1))
#         union_idx = np.where(union_mask_flat)[0]
#         if union_idx.size == 0:
#             # 并集为空，回退为全体素
#             union_idx = np.arange(len(pred_bin_flat))
#             print("警告：前景并集为空，退回到全体素范围进行分析。")

#         uncert_u = uncert_flat[union_idx]
#         pred_u = pred_bin_flat[union_idx]
#         gt_u = gt_bin_flat[union_idx]

#         # 排序（从最不确定到最确定）
#         order = np.argsort(-uncert_u)
#         total_voxels = len(order)
#         print(f"并集体素数: {total_voxels} / 全体素数: {len(uncert_flat)}")

#         # 打印不确定度最高的前20个体素信息（以全局坐标打印）
#         top_k = min(20, total_voxels)
#         if top_k > 0:
#             top_idx_in_union = order[:top_k]
#             top_idx_global = union_idx[top_idx_in_union]
#             top_coords = np.stack(np.unravel_index(top_idx_global, unc.shape), axis=1)  # [K, 3] -> (D,H,W)
#             print("\n不确定度最高的前{}个体素 (按方差降序, 并集范围内):".format(top_k))
#             for rank, (d, h, w) in enumerate(top_coords, start=1):
#                 print(f"#{rank:02d}  coord=(d={d}, h={h}, w={w})  var={unc[d, h, w]:.6f}  prob={prob[d, h, w]:.4f}  pred={int(prob[d, h, w] >= 0.5)}  gt={int(gt[d, h, w])}")
#             print("")

#         dice_scores = []
#         reject_fracs = np.linspace(0, max_reject, num_points)

#         for r in reject_fracs:
#             k = int(r * total_voxels)
#             keep_idx = order[k:]  # 并集内保留的相对索引

#             pred_keep = np.zeros_like(pred_u)
#             pred_keep[keep_idx] = pred_u[keep_idx]

#             gt_keep = np.zeros_like(gt_u)
#             gt_keep[keep_idx] = gt_u[keep_idx]

#             dice_scores.append(self.dice_coefficient_numpy(pred_keep, gt_keep))
#             print(f"拒绝比例(并集内): {r:.2f}, Dice: {dice_scores[-1]:.4f}")

#         # 统计“最佳Dice”时接受区域内GT肿瘤体素个数
#         idx_max = int(np.argmax(dice_scores)) if len(dice_scores) > 0 else 0
#         r_best = float(reject_fracs[idx_max]) if len(dice_scores) > 0 else 0.0
#         d_best = float(dice_scores[idx_max]) if len(dice_scores) > 0 else 0.0
#         k_best = int(r_best * total_voxels)
#         keep_idx_best = order[k_best:]
#         accepted_gt_voxels_at_best = int(gt_u[keep_idx_best].sum())
#         print(f"最佳Dice={d_best:.4f} 出现在拒绝率 r={r_best:.2f}，接受区域GT肿瘤体素数={accepted_gt_voxels_at_best}")

#         return reject_fracs.tolist(), dice_scores, r_best, d_best, accepted_gt_voxels_at_best

#     def dice_coefficient_numpy(self, pred_mask, gt_mask):
#         """使用numpy计算Dice系数"""
#         inter = np.logical_and(pred_mask, gt_mask).sum()
#         return (2.0 * inter) / (pred_mask.sum() + gt_mask.sum() + 1e-8)

#     def compute_uncertainty_error_profile(self, prob_map: torch.Tensor, gt_label: torch.Tensor,
#                                           uncertainty: torch.Tensor, n_bins: int = 10, 
#                                           global_norm_max: float = 0.25):
#         """
#         计算“不确定性-错误分布曲线”数据。
        
#         Args:
#             prob_map: [D,H,W] 预测概率图
#             gt_label: [D,H,W] GT标签 (0/1)
#             uncertainty: [D,H,W] 不确定性图 (方差)
#             n_bins: 分桶数量
#             global_norm_max: 全局归一化最大值。
#                              如果提供(如0.25)，则使用 uncertainty / global_norm_max 进行归一化；
#                              如果不提供，则使用样本内 (val - min) / (max - min) 进行归一化。
#                              对于解决"全局曲线效果差"的问题，建议传入 0.25。

#         Returns:
#             bin_centers (list): 每个Bin的中心值
#             error_rates (list): 每个Bin的误分类率
#             bin_counts (list): 每个Bin内的体素数量
#         """
#         # 转为 numpy
#         prob = prob_map.detach().cpu().numpy()
#         gt = gt_label.detach().cpu().numpy()
#         gt = (gt > 0.5).astype(np.uint8)
#         unc = uncertainty.detach().cpu().numpy()

#         # 展平
#         prob_flat = prob.flatten()
#         gt_flat = gt.flatten()
#         unc_flat = unc.flatten()

#         # 计算预测标签和错误掩码
#         pred_flat = (prob_flat >= 0.5).astype(np.uint8)
#         error_mask = (pred_flat != gt_flat).astype(np.float32)

#         # 1. 不确定性归一化
#         # 直接除以理论最大值，保持绝对物理意义
#         unc_norm = unc_flat / global_norm_max
#         # 截断到 [0, 1] 防止溢出 (虽然普通方差理论上不会溢出0.25)
#         unc_norm = np.clip(unc_norm, 0, 1)
            
#         # 2. & 3. 分桶并计算误分类率
#         bin_edges = np.linspace(0, 1, n_bins + 1)
#         bin_centers = []
#         error_rates = []
#         bin_counts = []

#         print(f"计算不确定性-错误分布 (Bins={n_bins})...")
#         for i in range(n_bins):
#             lower = bin_edges[i]
#             upper = bin_edges[i+1]
            
#             # 最后一个bin包含上界
#             if i == n_bins - 1:
#                 mask = (unc_norm >= lower) & (unc_norm <= upper)
#             else:
#                 mask = (unc_norm >= lower) & (unc_norm < upper)
            
#             count = mask.sum()
#             bin_centers.append((lower + upper) / 2.0)
#             bin_counts.append(int(count))

#             if count > 0:
#                 error_rate = error_mask[mask].mean()
#                 error_rates.append(float(error_rate))
#             else:
#                 error_rates.append(0.0) # 或者 np.nan，视绘图需求

#             # print(f"  Bin {i}: [{lower:.2f}, {upper:.2f}), Count={count}, ErrorRate={error_rates[-1]:.4f}")

#         return bin_centers, error_rates, bin_counts

#     def plot_uncertainty_error_profile(self, bin_centers, error_rates, bin_counts, save_dir: str, case_name: str) -> str:
#         """绘制并保存不确定性-错误分布曲线（高分期刊风格 - 无衬线字体）"""
#         os.makedirs(save_dir, exist_ok=True)
        
#         # 临时调整字体配置为无衬线字体 (Arial/Helvetica/DejaVu Sans)
#         plt.rcParams['font.family'] = 'sans-serif'
#         plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
#         plt.rcParams['font.size'] = 14
#         plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
        
#         fig, ax1 = plt.subplots(figsize=(10, 8))

#         # 颜色定义 (高对比度、低饱和度、稳重感)
#         color_error = "#a92c2d"  
#         color_count = "#005e9b"  
        
#         # --- 绘制错误率曲线 (左轴) ---
#         ax1.set_xlabel('Voxel-wise Uncertainty', fontsize=16, fontweight='bold', color='black')
#         ax1.set_ylabel('Misclassification Rate', color=color_error, fontsize=16, fontweight='bold')
        
#         # 优化折线样式：加粗线条，清晰的标记点，无白边
#         line1 = ax1.plot(bin_centers, error_rates, marker='o', color=color_error, 
#                          linewidth=3, markersize=9,
#                          label='Misclassification Rate', zorder=10)
        
#         ax1.tick_params(axis='y', labelcolor=color_error, labelsize=14, width=2, color='black')
#         ax1.tick_params(axis='x', labelsize=14, width=2, color='black')
        
#         # 设置Y轴范围，稍微留出上方空间
#         max_error = max(error_rates) if error_rates else 0.1
#         ax1.set_ylim(0, max(max_error * 1.2, 0.1))

#         # --- 绘制体素数量分布 (右轴，柱状图) ---
#         ax2 = ax1.twinx()  
#         ax2.set_ylabel('Voxel Count (log scale)', color=color_count, fontsize=16, fontweight='bold')  
        
#         # 优化柱状图样式：增加边框，调整透明度，颜色低饱和度
#         width = (bin_centers[1] - bin_centers[0]) * 0.85
#         bar1 = ax2.bar(bin_centers, bin_counts, width=width, color=color_count, 
#                        alpha=0.6, edgecolor='black', linewidth=1.0, 
#                        label='Voxel Count', zorder=1)
        
#         ax2.tick_params(axis='y', labelcolor=color_count, labelsize=14, width=2, color='black')
#         ax2.set_yscale('log') # 保持对数坐标
#         # 隐藏右侧y轴的小刻度，只保留大刻度
#         ax2.yaxis.set_minor_locator(NullLocator())

#         # --- 美化布局 ---
#         # 确保 ax1 在 ax2 上层，解决折线被柱状图遮挡及颜色混合问题
#         ax1.set_zorder(ax2.get_zorder() + 1)
#         ax1.patch.set_visible(False)

#         # 开启上边框
#         ax1.spines['top'].set_visible(True)
#         ax1.spines['top'].set_linewidth(2)
#         ax1.spines['top'].set_color('black')
        
#         # 隐藏 ax2 的左脊柱（避免覆盖 ax1 的红色脊柱）和上脊柱（避免重叠）
#         ax2.spines['left'].set_visible(False)
#         ax2.spines['top'].set_visible(False)
        
#         # 加粗剩余边框，所有轴都使用黑色
#         ax1.spines['left'].set_linewidth(2)
#         ax1.spines['left'].set_color('black')
#         ax1.spines['bottom'].set_linewidth(2)
#         ax1.spines['bottom'].set_color('black')
#         ax2.spines['right'].set_linewidth(2)
#         ax2.spines['right'].set_color('black')
        
#         # --- 图例优化 ---
#         # 合并双轴图例，添加黑色矩形边框，移到右侧
#         lines = line1 + [bar1]
#         labels = [l.get_label() for l in lines]
#         legend = ax1.legend(lines, labels, loc='upper right', frameon=True, fontsize=14, 
#                            edgecolor='black', facecolor='white', framealpha=1.0)
#         legend.get_frame().set_linewidth(1.5)

#         out_path = os.path.join(save_dir, f'{case_name}_uncertainty_error_profile.png')
#         # 提高DPI至600，满足期刊印刷要求
#         plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
#         plt.close()
#         print(f"✅ 已保存不确定性-错误分布曲线 (期刊风格): {out_path}")
#         return out_path

#     def plot_dice_reject_curve(self, rejection_rates, dice_scores, save_dir: str, case_name: str, auarc: float = None) -> str:
#         """绘制体素级 Dice-Reject 曲线并保存。"""
#         os.makedirs(save_dir, exist_ok=True)
#         plt.figure(figsize=(6, 4))
#         x_pct = [x * 100 for x in rejection_rates]
#         plt.plot(x_pct, dice_scores, marker='o')
#         plt.xlabel('Rejected voxels (%)')
#         plt.ylabel('Dice on accepted voxels')
#         plt.title(f'Dice-Reject Curve (voxel-level) - {case_name}')
#         plt.grid(True, alpha=0.3)

#         # 标注 r=0 时的 Dice
#         r0 = 0.0
#         d0 = dice_scores[0] if len(dice_scores) > 0 else None
#         if d0 is not None:
#             plt.scatter([r0 * 100], [d0], color='red', zorder=5)
#             plt.annotate(f"[0.00, {d0:.4f}]", (r0 * 100, d0), textcoords="offset points", xytext=(8, 8), ha='left', color='red')

#         # 标注最大 Dice 的拒绝率
#         if len(dice_scores) > 0:
#             idx_max = int(np.argmax(dice_scores))
#             r_best = rejection_rates[idx_max]
#             d_best = dice_scores[idx_max]
#             plt.scatter([r_best * 100], [d_best], color='green', zorder=5)
#             plt.annotate(f"[{r_best:.2f}, {d_best:.4f}]", (r_best * 100, d_best), textcoords="offset points", xytext=(8, -12), ha='left', color='green')

#         out_path = os.path.join(save_dir, f'{case_name}_dice_reject_curve.png')
#         plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
#         plt.close()
#         print(f"✅ 已保存 Dice-Reject 曲线: {out_path}")
#         return out_path


# def set_parse():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--test_mode", default=True, type=bool)
#     parser.add_argument("--resume", type=str, required=True, help="模型权重路径")
#     parser.add_argument("-infer_overlap", default=0.5, type=float)
#     parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
#     parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
#     parser.add_argument('-work_dir', type=str, default='/data/szy/SegVol')
#     parser.add_argument('--demo_config', type=str, required=True, help="配置文件路径")
#     parser.add_argument("--clip_ckpt", type=str, default='./config/clip')
#     parser.add_argument("--n_tta", type=int, default=10, help="TTA增强次数")
#     parser.add_argument("--save_dir", type=str, default="./uncertainty_analysis", help="结果保存目录")
#     return parser.parse_args()


# def main():
#     args = set_parse()

#     # 设置设备
#     gpu = 0
#     torch.cuda.set_device(gpu)
#     device = torch.device(f'cuda:{gpu}')

#     print("构建模型...")
#     # 构建SAM基础模型
#     sam_model = sam_model_registry['vit'](args=args)

#     # 构建SegVol模型
#     segvol_model = SegVol(
#         image_encoder=sam_model.image_encoder,
#         mask_decoder=sam_model.mask_decoder,
#         prompt_encoder=sam_model.prompt_encoder,
#         clip_ckpt=args.clip_ckpt,
#         roi_size=args.spatial_size,
#         patch_size=args.patch_size,
#         test_mode=args.test_mode,
#     ).cuda()
#     segvol_model = torch.nn.DataParallel(segvol_model, device_ids=[gpu])

#     # 加载权重
#     if os.path.isfile(args.resume):
#         loc = f'cuda:{gpu}'
#         checkpoint = torch.load(args.resume, map_location=loc)
#         segvol_model.load_state_dict(checkpoint['model'], strict=True)
#         print(f"已加载权重: {args.resume}")
#     else:
#         raise FileNotFoundError(f"权重文件不存在: {args.resume}")
    
#     # 设置为评估模式，禁用Dropout和使用BN的运行统计
#     segvol_model.eval()
#     print("Model set to evaluation mode")

#     # 加载配置
#     with open(args.demo_config, 'r') as file:
#         config_dict = json.load(file)
#     ct_path = config_dict['demo_case']['ct_path']
#     gt_path = config_dict['demo_case']['gt_path']
#     categories = config_dict['categories']

#     # 数据预处理
#     data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size)

#     # 设置推理参数
#     args.use_zoom_in = True
#     args.use_text_prompt = True
#     args.use_box_prompt = True
#     args.use_point_prompt = False

#     # 创建不确定度分析器
#     analyzer = UncertaintyAnalyzer(segvol_model, args, device)

#     # 进行TTA不确定度分析
#     image = data_item["image"].float()
#     image_zoom_out = data_item["zoom_out_image"].float()
#     gt3D = data_item["label"]
#     gt3D_zoom_out = data_item['zoom_out_label']

#     print(f"\n🚀 开始TTA方差不确定度分析...")
#     print(f"数据形状: CT图像 {image.shape}, 标签 {gt3D.shape}")

#     # 执行TTA预测
#     tta_results = analyzer.predict_with_tta(
#         image.unsqueeze(0), image_zoom_out.unsqueeze(0),
#         gt3D.unsqueeze(0), gt3D_zoom_out.unsqueeze(0),
#         categories, args.n_tta
#     )

#     if tta_results[0] is None:
#         print("❌ TTA预测失败，退出程序")
#         return

#     # 解包结果
#     mean_pred, variance_uncertainty, dice_scores, strategy_descriptions, predictions_tensor = tta_results

#     # 生成案例名
#     case_name = os.path.basename(ct_path).split('.')[0]

#     # 创建保存目录
#     os.makedirs(args.save_dir, exist_ok=True)

#     # 准备标签数据
#     gt_label_viz = (gt3D[0] > 0.5).float()

#     # 执行基线预测
#     print(f"\n🔍 执行基线预测...")
#     baseline_pred, baseline_dice = analyzer.baseline_prediction(
#         image.unsqueeze(0), image_zoom_out.unsqueeze(0),
#         gt3D.unsqueeze(0), gt3D_zoom_out.unsqueeze(0),
#         categories
#     )

#     # 生成 Dice-Reject 曲线
#     print(f"\n🎨 生成 Dice-Reject 曲线...")
#     rejection_rates, dice_scores_on_accepted, best_reject_rate, best_dice, accepted_gt_voxels_at_best = analyzer.compute_dice_reject_curve(
#         mean_pred, gt_label_viz, variance_uncertainty
#     )
#     dice_reject_curve_path = analyzer.plot_dice_reject_curve(
#         rejection_rates, dice_scores_on_accepted, args.save_dir, case_name
#     )

#     # 生成 不确定性-错误分布曲线
#     print(f"\n🎨 生成不确定性-错误分布曲线...")
#     ue_bin_centers, ue_error_rates, ue_bin_counts = analyzer.compute_uncertainty_error_profile(
#         mean_pred, gt_label_viz, variance_uncertainty, n_bins=10
#     )
#     ue_profile_path = analyzer.plot_uncertainty_error_profile(
#         ue_bin_centers, ue_error_rates, ue_bin_counts, args.save_dir, case_name
#     )

#     # 保存结果
#     results = {
#         'case_name': case_name,
#         'baseline_dice': float(baseline_dice),
#         'dice_scores': [float(score) for score in dice_scores],
#         'dice_mean': float(np.mean(dice_scores)),
#         'dice_std': float(np.std(dice_scores)),
#         'variance_mean': float(torch.mean(variance_uncertainty).item()),
#         'variance_max': float(torch.max(variance_uncertainty).item()),
#         'strategy_descriptions': strategy_descriptions,
#         'dice_reject_curve_path': dice_reject_curve_path,
#         'uncertainty_error_profile_path': ue_profile_path,
#         'ue_error_rates': ue_error_rates,
#         'best_reject_rate': best_reject_rate,
#         'best_dice': best_dice,
#         'accepted_gt_voxels_at_best': accepted_gt_voxels_at_best,
#     }

#     results_path = os.path.join(args.save_dir, f'{case_name}_variance_results.json')
#     with open(results_path, 'w', encoding='utf-8') as f:
#         json.dump(results, f, indent=2, ensure_ascii=False)

#     # 输出简要报告
#     print(f"\n{'=' * 50}")
#     print(f"🎯 方差不确定度分析报告")
#     print(f"{'=' * 50}")
#     print(f"案例: {case_name}")
#     print(f"基线Dice分数: {results['baseline_dice']:.4f}")
#     print(f"TTA Dice分数: {results['dice_mean']:.4f} ± {results['dice_std']:.4f}")
#     print(f"方差不确定度: 均值={results['variance_mean']:.6f}, 最大={results['variance_max']:.6f}")
#     print(f"Dice-Reject曲线: {dice_reject_curve_path}")
#     print(f"不确定性-错误分布曲线: {ue_profile_path}")
#     print(f"最佳拒绝率: {results['best_reject_rate']:.2f}")
#     print(f"最佳Dice分数: {results['best_dice']:.4f}")
#     print(f"接受区域GT肿瘤体素数: {results['accepted_gt_voxels_at_best']}")
#     print(f"结果文件: {results_path}")
#     print(f"✅ 分析完成!")


# if __name__ == "__main__":
#     main()

import argparse
import os
import torch
import torch.nn.functional as F
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from segment_anything_volumetric import sam_model_registry
from network.model import SegVol
from data_process.demo_data_process import process_ct_gt
import monai.transforms as transforms
from utils.monai_inferers_utils import sliding_window_inference, generate_box, select_points, build_binary_cube, \
    build_binary_points, logits2roi_coor
from utils.visualize import draw_result
from tqdm import tqdm
from utils.noisy_box_eval import flip_box
import warnings
import math
import random

# 使用 MONAI 作为TTA增强后端
from monai.transforms import (
    RandFlip, RandScaleIntensity, RandShiftIntensity,
    RandGaussianNoise, RandGaussianSmooth,
)
from monai.utils import set_determinism

warnings.filterwarnings('ignore')


class SimpleCompose:
    """轻量Compose：仅顺序执行transforms，不在__init__中设置随机种子。
    提供set_random_state以手动设置每个子变换的种子，避免MONAI Compose的溢出问题。
    """
    def __init__(self, transforms_list):
        self.transforms = list(transforms_list)

    def __call__(self, data):
        out = data
        for t in self.transforms:
            out = t(out)
        return out

    def set_random_state(self, seed=None):
        safe_seed = None if seed is None else int(seed) % 2147483647
        for t in self.transforms:
            if hasattr(t, 'set_random_state'):
                try:
                    t.set_random_state(seed=safe_seed)
                except Exception:
                    pass


class TTATransforms:
    """基于MONAI的测试时间增强变换类"""

    def __init__(self):
        """初始化MONAI变换策略"""
        # 保守的参数设置（与训练数据一致）
        self.scale_factors = 0.05      # RandScaleIntensity factors范围
        self.shift_offsets = 0.02      # RandShiftIntensity offsets范围  
        self.noise_std = (0.003, 0.008)     # RandGaussianNoise std范围
        self.smooth_sigma = (0.15, 0.30)    # RandGaussianSmooth sigma范围

    def generate_combination_strategies(self, n_versions=10, seed=42):
        """生成10个固定的MONAI TTA组合策略"""
        # 设置随机种子确保策略生成的可复现性
        np.random.seed(seed)
        
        # 确保seed在安全范围内，避免MONAI的整数溢出问题
        safe_seed = seed % 2147483647  # 限制在int32最大值以内
        set_determinism(seed=safe_seed)
        
        # 预定义的10个策略组合，包含训练时使用的RandFlip、RandScaleIntensity、RandShiftIntensity
        strategies = []
        
        # 策略1: Flip(D轴) + RandScaleIntensity
        flip1 = RandFlip(spatial_axis=0, prob=1.0)
        flip1._flip_axis = 0  # 手动保存轴信息
        strategy1 = SimpleCompose([
            flip1,
            RandScaleIntensity(factors=self.scale_factors, prob=1.0)
        ])
        
        # 策略2: Flip(H轴) + RandShiftIntensity  
        flip2 = RandFlip(spatial_axis=1, prob=1.0)
        flip2._flip_axis = 1  # 手动保存轴信息
        strategy2 = SimpleCompose([
            flip2,
            RandShiftIntensity(offsets=self.shift_offsets, prob=1.0)
        ])
        
        # 策略3: Flip(W轴) + RandGaussianNoise
        flip3 = RandFlip(spatial_axis=2, prob=1.0)
        flip3._flip_axis = 2  # 手动保存轴信息
        strategy3 = SimpleCompose([
            flip3,
            RandGaussianNoise(mean=0.0, std=max(self.noise_std), prob=1.0)
        ])
        
        # 策略4: RandScaleIntensity + RandShiftIntensity (训练时的核心组合)
        strategy4 = SimpleCompose([
            RandScaleIntensity(factors=0.04, prob=1.0),
            RandShiftIntensity(offsets=self.shift_offsets, prob=1.0)
        ])
        
        # 策略5: RandScaleIntensity + RandGaussianNoise
        strategy5 = SimpleCompose([
            RandScaleIntensity(factors=0.03, prob=1.0),
            RandGaussianNoise(mean=0.0, std=max(self.noise_std), prob=1.0)
        ])
        
        # 策略6: RandShiftIntensity + RandGaussianSmooth
        strategy6 = SimpleCompose([
            RandShiftIntensity(offsets=0.03, prob=1.0),
            RandGaussianSmooth(sigma_x=self.smooth_sigma, sigma_y=self.smooth_sigma, 
                             sigma_z=self.smooth_sigma, prob=1.0)
        ])
        
        # 策略7: 随机轴翻转 + RandShiftIntensity + RandGaussianNoise
        random_axis = np.random.choice([0, 1, 2])  # 基于seed的可复现随机轴
        flip7 = RandFlip(spatial_axis=random_axis, prob=1.0)
        flip7._flip_axis = random_axis  # 手动保存轴信息
        strategy7 = SimpleCompose([
            flip7,
            RandShiftIntensity(offsets=0.015, prob=1.0),
            RandGaussianNoise(mean=0.0, std=0.003, prob=1.0)
        ])
        
        # 策略8: RandScaleIntensity + RandGaussianSmooth (强度变换组合)
        strategy8 = SimpleCompose([
            RandScaleIntensity(factors=0.07, prob=1.0),
            RandGaussianSmooth(sigma_x=(0.05, 0.15), sigma_y=(0.05, 0.15), 
                             sigma_z=(0.05, 0.15), prob=1.0)
        ])
        
        # 策略9: Flip(D轴) + RandScaleIntensity + RandShiftIntensity (三重组合)
        flip9 = RandFlip(spatial_axis=0, prob=1.0)
        flip9._flip_axis = 0  # 手动保存轴信息
        strategy9 = SimpleCompose([
            flip9,
            RandScaleIntensity(factors=0.03, prob=1.0),
            RandShiftIntensity(offsets=0.02, prob=1.0)
        ])
        
        # 策略10: Flip(H轴) + RandScaleIntensity + RandShiftIntensity (最保守组合)
        flip10 = RandFlip(spatial_axis=1, prob=1.0)
        flip10._flip_axis = 1  # 手动保存轴信息
        strategy10 = SimpleCompose([
            flip10,
            RandScaleIntensity(factors=0.02, prob=1.0),
            RandShiftIntensity(offsets=0.01, prob=1.0)
        ])
        
        strategies = [strategy1, strategy2, strategy3, strategy4, strategy5, 
                     strategy6, strategy7, strategy8, strategy9, strategy10]
        
        # 为每个策略设置确定性的随机状态（使用安全的种子值）
        for i, strategy in enumerate(strategies):
            strategy_seed = (safe_seed + i) % 2147483647
            try:
                strategy.set_random_state(seed=strategy_seed)
            except (OverflowError, TypeError):
                # 如果Compose的set_random_state失败，手动设置每个变换
                for transform in strategy.transforms:
                    if hasattr(transform, 'set_random_state'):
                        try:
                            transform.set_random_state(seed=strategy_seed)
                        except (OverflowError, TypeError):
                            pass  # 跳过有问题的变换
        
        return strategies[:n_versions]

    def apply_transform_with_inverse(self, transform_compose, image, image_resize, gt3D, gt3D_resize, seed_offset=0, strict=False):
        """应用MONAI变换并返回逆变换函数
        
        Args:
            transform_compose: MONAI Compose变换
            image: [D,H,W] 原始图像
            image_resize: [C,D,H,W] 缩放图像  
            gt3D: [D,H,W] GT标签
            gt3D_resize: [C,D,H,W] 缩放GT标签
            seed_offset: 随机种子偏移
            
        Returns:
            tuple: (transformed_image, transformed_image_resize, transformed_gt3D, transformed_gt3D_resize, inverse_func)
        """
        # 设置随机种子确保可复现性（避免整数溢出）
        safe_seed = (42 + seed_offset) % 2147483647
        set_determinism(seed=safe_seed)
        for transform in transform_compose.transforms:
            if hasattr(transform, 'set_random_state'):
                try:
                    transform.set_random_state(seed=safe_seed)
                except (OverflowError, TypeError):
                    pass  # 跳过有问题的变换
        
        # 记录需要几何逆变换的操作
        flip_axes = []
        
        # 解析变换类型
        for transform in transform_compose.transforms:
            if isinstance(transform, RandFlip):
                # 优先使用我们手动保存的轴信息
                if hasattr(transform, '_flip_axis'):
                    flip_axes.append(transform._flip_axis)
                elif hasattr(transform, 'spatial_axis'):
                    flip_axes.append(transform.spatial_axis)
                else:
                    print(f"警告：无法获取RandFlip的spatial_axis，跳过该变换的逆操作")
                    continue
        
        # 确保输入是浮点类型
        if not image.is_floating_point():
            image = image.float()
        if not image_resize.is_floating_point():
            image_resize = image_resize.float()
        
        # MONAI变换期望channel-first格式，确保所有输入都是4D [C, D, H, W]
        # 如果是3D张量，添加channel维度
        image_needs_squeeze = False
        if len(image.shape) == 3:
            image = image.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
            image_needs_squeeze = True
        
        image_resize_needs_squeeze = False
        if len(image_resize.shape) == 3:
            image_resize = image_resize.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
            image_resize_needs_squeeze = True
        
        gt3D_needs_squeeze = False
        if len(gt3D.shape) == 3:
            gt3D = gt3D.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
            gt3D_needs_squeeze = True
        
        gt3D_resize_needs_squeeze = False
        if len(gt3D_resize.shape) == 3:
            gt3D_resize = gt3D_resize.unsqueeze(0)  # [D,H,W] -> [1,D,H,W]
            gt3D_resize_needs_squeeze = True
        
        # 记录原始数据范围用于clamp
        img_min, img_max = torch.min(image), torch.max(image)
        img_resize_min, img_resize_max = torch.min(image_resize), torch.max(image_resize)
        
        # 应用变换到图像
        try:
            # 对原始图像应用变换
            transformed_image = transform_compose(image)
            transformed_image = torch.clamp(transformed_image, img_min, img_max)
            
            # 对缩放图像应用变换
            transformed_image_resize = transform_compose(image_resize)  
            transformed_image_resize = torch.clamp(transformed_image_resize, img_resize_min, img_resize_max)
            
            # 对几何变换（翻转），同步应用到GT标签
            transformed_gt3D = gt3D
            transformed_gt3D_resize = gt3D_resize
            
            if flip_axes:
                for axis in flip_axes:
                    # 为GT标签创建相同的翻转变换
                    flip_transform = RandFlip(spatial_axis=axis, prob=1.0)
                    flip_transform._flip_axis = axis  # 保存轴信息
                    try:
                        flip_transform.set_random_state(seed=safe_seed)
                    except (OverflowError, TypeError):
                        pass  # 跳过种子设置，使用默认行为
                    
                    transformed_gt3D = flip_transform(transformed_gt3D)
                    transformed_gt3D_resize = flip_transform(transformed_gt3D_resize)
            
            # 如果原始输入是3D，移除channel维度
            if image_needs_squeeze:
                transformed_image = transformed_image.squeeze(0)
            if image_resize_needs_squeeze:
                transformed_image_resize = transformed_image_resize.squeeze(0)
            if gt3D_needs_squeeze:
                transformed_gt3D = transformed_gt3D.squeeze(0)
            if gt3D_resize_needs_squeeze:
                transformed_gt3D_resize = transformed_gt3D_resize.squeeze(0)
            
        except Exception as e:
            if strict:
                raise RuntimeError("TTA transform failed") from e
            print(f"变换应用失败: {e}")
            # 出错时返回原始数据
            return image, image_resize, gt3D, gt3D_resize, lambda x: x
        
        # 定义逆变换函数（主要是翻转的逆操作）
        def inverse_transform(logits):
            """对logits应用逆变换"""
            if flip_axes:
                result = logits
                # 翻转的逆操作就是再翻转一次
                # 确保axis在有效范围内
                num_dims = len(result.shape)
                for axis in reversed(flip_axes):
                    if axis < num_dims:
                        result = torch.flip(result, dims=[axis])
                    else:
                        print(f"警告：翻转轴 {axis} 超出张量维度 {num_dims}，跳过")
                return result
            return logits
        
        inverse_transform.flip_axes = tuple(flip_axes)
        return transformed_image, transformed_image_resize, transformed_gt3D, transformed_gt3D_resize, inverse_transform






class UncertaintyAnalyzer:
    """不确定度分析器 - 使用方差作为体素不确定度指标"""

    def __init__(self, model, args, device='cuda'):
        self.model = model
        self.args = args
        self.device = device
        self.tta_transforms = TTATransforms()

    def dice_score(self, preds, labels):
        """计算Dice分数"""
        if preds.device != labels.device:
            labels = labels.to(preds.device)

        predict = torch.sigmoid(preds).flatten()
        target = labels.flatten().float()

        predict = (predict > 0.5).float()

        intersection = torch.sum(predict * target)
        total = torch.sum(predict) + torch.sum(target)

        if total == 0:
            return 1.0

        dice = (2.0 * intersection) / (total + 1e-8)
        return dice.cpu().item()

    def predict_with_tta(self, image, image_resize, gt3D, gt3D_resize, categories, n_tta=10, strategies=None, seed=None, box_prompt=None, strict=False):
        """使用TTA进行预测，计算方差不确定度
        - strategies: 可选，传入一个长度为 n_tta 的列表，每个元素是一个由若干变换函数组成的列表
        - seed: 可选，若提供，则在每次 TTA 循环开始时以 (seed + i) 复位 random/np/torch 的随机种子，确保不同CT复用相同的随机参数序列
        - box_prompt: 可选，原 zoom-out 网格的固定浮点框；随空间翻转同步变换。
        - strict: 为 True 时拒绝变换/推理失败与不完整的 TTA 策略集。
        """
        print(f"开始TTA预测，生成{n_tta}个组合增强策略...")

        predictions = []
        self.last_tta_status = {"completed": 0, "empty_predictions": 0}
        dice_scores = []
        strategy_descriptions = []

        # 生成或使用外部给定的组合变换策略（MONAI Compose对象）
        if strategies is None:
            strategies = self.tta_transforms.generate_combination_strategies(n_tta, seed=seed or 42)
        if strict and len(strategies) != n_tta:
            raise ValueError(f"Expected {n_tta} TTA strategies, got {len(strategies)}")

        for i, transform_compose in enumerate(tqdm(strategies, desc="TTA预测")):
            try:
                # 若指定了随机种子，确保不同CT使用完全相同的随机参数序列
                if seed is not None:
                    import random
                    random.seed(seed + i)
                    np.random.seed(seed + i)
                    torch.manual_seed(seed + i)

                # 创建策略描述（MONAI变换）
                transform_names = [type(t).__name__ for t in transform_compose.transforms]
                strategy_desc = f"策略{i + 1}: {' + '.join(transform_names)}"
                strategy_descriptions.append(strategy_desc)

                # 使用新的MONAI变换接口
                current_image, current_image_resize, current_gt3D, current_gt3D_resize, inverse_func = \
                    self.tta_transforms.apply_transform_with_inverse(
                        transform_compose, image[0], image_resize[0],
                        gt3D[0], gt3D_resize[0], seed_offset=i, strict=strict
                    )

                current_box = None
                if box_prompt is not None:
                    current_box = flip_box(
                        box_prompt, image_resize.shape[-3:], inverse_func.flip_axes
                    )

                # 预测
                with torch.no_grad():
                    logits = self.zoom_in_zoom_out_single(
                        current_image.unsqueeze(0), current_image_resize.unsqueeze(0),
                        current_gt3D.unsqueeze(0), current_gt3D_resize.unsqueeze(0), categories[0],
                        **({"box_prompt": current_box} if current_box is not None else {})
                    )

                    if logits is not None:
                        # 应用逆变换
                        logits_original = inverse_func(logits)

                        prob_map = torch.sigmoid(logits_original)
                        predictions.append(prob_map.cpu().half())  # 立即移到CPU并转为半精度float16以节省内存
                        self.last_tta_status["completed"] = len(predictions)
                        if not torch.any(prob_map > 0.5):
                            self.last_tta_status["empty_predictions"] += 1

                        dice = self.dice_score(logits_original, gt3D[0])
                        dice_scores.append(dice)

                        print(f"{strategy_desc}: Dice = {dice:.4f}")

                        # 清理GPU上的中间变量
                        del logits, logits_original, prob_map
                    else:
                        if strict:
                            raise RuntimeError("TTA inference returned no prediction")
                        print(f"{strategy_desc}: 预测失败，跳过")

                # 清理当前循环的变量并回收显存
                del current_image, current_image_resize, current_gt3D, current_gt3D_resize

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                if strict:
                    raise RuntimeError(f"TTA strategy {i + 1} failed") from e
                print(f"策略{i + 1}执行失败: {str(e)}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

        if len(predictions) == 0:
            print("❌ 警告：没有成功的TTA预测")
            return None, None, [], []

        print(f"\n🎯 TTA预测完成！成功预测次数: {len(predictions)}/{n_tta}")
        # print(f"🔧 使用的组合策略:")
        # for i, desc in enumerate(strategy_descriptions[:len(predictions)]):
        #     print(f"  {desc}")

        # 计算方差不确定度
        predictions_tensor = torch.stack(predictions).cpu()  # (n_tta, D, H, W)

        # 计算均值预测
        # 注意：计算统计量时转回float32以保证精度
        mean_pred = torch.mean(predictions_tensor.float(), dim=0)

        # 计算逐体素方差作为不确定度指标 (使用有偏方差 unbiased=False，确保最大值为0.25)
        variance_uncertainty = torch.var(predictions_tensor.float(), dim=0, unbiased=False)

        dice_stats = {
            'mean': float(np.mean(dice_scores)),
            'std': float(np.std(dice_scores)),
            'min': float(np.min(dice_scores)),
            'max': float(np.max(dice_scores))
        }

        print(f"📊 TTA统计结果:")
        print(f"  Dice分数: {dice_stats['mean']:.4f} ± {dice_stats['std']:.4f}")
        print(f"  方差不确定度均值: {float(torch.mean(variance_uncertainty).item()):.6f}")
        print(f"  方差不确定度最大值: {float(torch.max(variance_uncertainty).item()):.6f}")

        return mean_pred, variance_uncertainty, dice_scores, strategy_descriptions, predictions_tensor

    def zoom_in_zoom_out_single(self, image, image_resize, gt3D, gt3D_resize, category, box_prompt=None):
        """单个类别推理"""
        image_single_resize = image_resize
        image_single = image[0, 0]
        ori_shape = image_single.shape

        label_single = gt3D[0][0]
        label_single_resize = gt3D_resize[0][0]

        if torch.sum(label_single) == 0:
            return None

        text_single = category if self.args.use_text_prompt else None
        points_single = None
        box_single = None

        if self.args.use_box_prompt:
            if box_prompt is None:
                box_single = generate_box(label_single_resize).unsqueeze(0).float().cuda()
            else:
                box_single = torch.as_tensor(box_prompt, dtype=torch.float32).reshape(1, 6).cuda()
            binary_cube_resize = build_binary_cube(box_single, binary_cube_shape=label_single_resize.shape)

        # zoom-out推理
        with torch.no_grad():
            logits_global_single = self.model(image_single_resize.cuda(),
                                              text=text_single,
                                              boxes=box_single,
                                              points=points_single)

        logits_global_single = F.interpolate(
            logits_global_single.cpu(),
            size=ori_shape, mode='nearest')[0][0]

        if not self.args.use_zoom_in:
            return logits_global_single

        # zoom-in推理
        min_d, min_h, min_w, max_d, max_h, max_w = logits2roi_coor(self.args.spatial_size, logits_global_single)
        if min_d is None:
            return logits_global_single

        # 打印三维包围盒尺寸与坐标
        bbox_d = max_d - min_d + 1
        bbox_h = max_h - min_h + 1
        bbox_w = max_w - min_w + 1
        #print(f"ROI bbox size (D,H,W): ({bbox_d}, {bbox_h}, {bbox_w}); coords: D[{min_d},{max_d}], H[{min_h},{max_h}], W[{min_w},{max_w}]")

        image_single_cropped = image_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1].unsqueeze(0).unsqueeze(0)
        global_preds = (
                    torch.sigmoid(logits_global_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1]) > 0.5).long()

        if self.args.use_box_prompt:
            binary_cube = F.interpolate(
                binary_cube_resize.unsqueeze(0).unsqueeze(0).float(),
                size=ori_shape, mode='nearest')[0][0]
            binary_cube_cropped = binary_cube[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1]
            prompt_reflection = (
                binary_cube_cropped.unsqueeze(0).unsqueeze(0),
                global_preds.unsqueeze(0).unsqueeze(0)
            )

            with torch.no_grad():
                logits_single_cropped = sliding_window_inference(
                    image_single_cropped.cuda(), prompt_reflection,
                    self.args.spatial_size, 1, self.model, self.args.infer_overlap,
                    text=text_single,
                    use_box=self.args.use_box_prompt,
                    use_point=self.args.use_point_prompt,
                )
                logits_single_cropped = logits_single_cropped.cpu().squeeze()

            logits_global_single[min_d:max_d + 1, min_h:max_h + 1, min_w:max_w + 1] = logits_single_cropped

        return logits_global_single

    def baseline_prediction(self, image, image_resize, gt3D, gt3D_resize, categories, box_prompt=None):
        """单次基线预测（不使用TTA）"""
        print("🔍 执行基线预测（无TTA）...")

        with torch.no_grad():
            logits = self.zoom_in_zoom_out_single(
                image, image_resize, gt3D, gt3D_resize, categories[0],
                **({"box_prompt": box_prompt} if box_prompt is not None else {})
            )

            if logits is not None:
                prob_map = torch.sigmoid(logits)
                dice = self.dice_score(logits, gt3D[0])
                print(f"基线预测 Dice = {dice:.4f}")
                return prob_map, dice
            else:
                print("基线预测失败")
                return None, 0.0

    def compute_dice_reject_curve(self, prob_map: torch.Tensor, gt_label: torch.Tensor,
                                  uncertainty: torch.Tensor, num_points: int = 21,
                                  max_reject: float = 0.95):
        """计算体素级 Dice-Reject 曲线数据（在 预测前景 与 GT 前景 的并集上进行）。
        - prob_map: [D,H,W] 概率图（0-1）
        - gt_label: [D,H,W] 二值GT（0/1）
        - uncertainty: [D,H,W] 体素级不确定度（方差或其他）
        - num_points: 采样点数
        - max_reject: 最大拒绝比例（例如0.95表示最多拒绝95%体素）
        返回: rejection_rates(list), dice_scores(list), best_reject_rate(float), best_dice(float), accepted_gt_voxels_at_best(int)
        """
        # 转换为numpy数组进行计算
        prob = prob_map.detach().cpu().numpy()
        gt = gt_label.detach().cpu().numpy()
        gt = (gt > 0.5).astype(np.uint8)
        unc = uncertainty.detach().cpu().numpy()

        # 用 variance 作为不确定度分数（展平为一维，后续根据并集mask索引）
        uncert_flat = unc.flatten()
        pred_bin_flat = (prob >= 0.5).astype(np.uint8).flatten()
        gt_bin_flat = gt.flatten()

        # 仅在“预测前景 与 GT前景 的并集”上做拒绝分析
        union_mask_flat = ((pred_bin_flat == 1) | (gt_bin_flat == 1))
        union_idx = np.where(union_mask_flat)[0]
        if union_idx.size == 0:
            # 并集为空，回退为全体素
            union_idx = np.arange(len(pred_bin_flat))
            print("警告：前景并集为空，退回到全体素范围进行分析。")

        uncert_u = uncert_flat[union_idx]
        pred_u = pred_bin_flat[union_idx]
        gt_u = gt_bin_flat[union_idx]

        # 排序（从最不确定到最确定）
        order = np.argsort(-uncert_u)
        total_voxels = len(order)
        print(f"并集体素数: {total_voxels} / 全体素数: {len(uncert_flat)}")

        # 打印不确定度最高的前20个体素信息（以全局坐标打印）
        top_k = min(20, total_voxels)
        if top_k > 0:
            top_idx_in_union = order[:top_k]
            top_idx_global = union_idx[top_idx_in_union]
            top_coords = np.stack(np.unravel_index(top_idx_global, unc.shape), axis=1)  # [K, 3] -> (D,H,W)
            print("\n不确定度最高的前{}个体素 (按方差降序, 并集范围内):".format(top_k))
            for rank, (d, h, w) in enumerate(top_coords, start=1):
                print(f"#{rank:02d}  coord=(d={d}, h={h}, w={w})  var={unc[d, h, w]:.6f}  prob={prob[d, h, w]:.4f}  pred={int(prob[d, h, w] >= 0.5)}  gt={int(gt[d, h, w])}")
            print("")

        dice_scores = []
        reject_fracs = np.linspace(0, max_reject, num_points)

        for r in reject_fracs:
            k = int(r * total_voxels)
            keep_idx = order[k:]  # 并集内保留的相对索引

            pred_keep = np.zeros_like(pred_u)
            pred_keep[keep_idx] = pred_u[keep_idx]

            gt_keep = np.zeros_like(gt_u)
            gt_keep[keep_idx] = gt_u[keep_idx]

            dice_scores.append(self.dice_coefficient_numpy(pred_keep, gt_keep))
            print(f"拒绝比例(并集内): {r:.2f}, Dice: {dice_scores[-1]:.4f}")

        # 统计“最佳Dice”时接受区域内GT肿瘤体素个数
        idx_max = int(np.argmax(dice_scores)) if len(dice_scores) > 0 else 0
        r_best = float(reject_fracs[idx_max]) if len(dice_scores) > 0 else 0.0
        d_best = float(dice_scores[idx_max]) if len(dice_scores) > 0 else 0.0
        k_best = int(r_best * total_voxels)
        keep_idx_best = order[k_best:]
        accepted_gt_voxels_at_best = int(gt_u[keep_idx_best].sum())
        print(f"最佳Dice={d_best:.4f} 出现在拒绝率 r={r_best:.2f}，接受区域GT肿瘤体素数={accepted_gt_voxels_at_best}")

        return reject_fracs.tolist(), dice_scores, r_best, d_best, accepted_gt_voxels_at_best

    def dice_coefficient_numpy(self, pred_mask, gt_mask):
        """使用numpy计算Dice系数"""
        inter = np.logical_and(pred_mask, gt_mask).sum()
        return (2.0 * inter) / (pred_mask.sum() + gt_mask.sum() + 1e-8)

    def compute_uncertainty_error_profile(self, prob_map: torch.Tensor, gt_label: torch.Tensor,
                                          uncertainty: torch.Tensor, n_bins: int = 10, 
                                          global_norm_max: float = 0.25):
        """
        计算“不确定性-错误分布曲线”数据。
        
        Args:
            prob_map: [D,H,W] 预测概率图
            gt_label: [D,H,W] GT标签 (0/1)
            uncertainty: [D,H,W] 不确定性图 (方差)
            n_bins: 分桶数量
            global_norm_max: 全局归一化最大值。
                             如果提供(如0.25)，则使用 uncertainty / global_norm_max 进行归一化；
                             如果不提供，则使用样本内 (val - min) / (max - min) 进行归一化。
                             对于解决"全局曲线效果差"的问题，建议传入 0.25。

        Returns:
            bin_centers (list): 每个Bin的中心值
            error_rates (list): 每个Bin的误分类率
            bin_counts (list): 每个Bin内的体素数量
        """
        # 转为 numpy
        prob = prob_map.detach().cpu().numpy()
        gt = gt_label.detach().cpu().numpy()
        gt = (gt > 0.5).astype(np.uint8)
        unc = uncertainty.detach().cpu().numpy()

        # 展平
        prob_flat = prob.flatten()
        gt_flat = gt.flatten()
        unc_flat = unc.flatten()

        # 计算预测标签和错误掩码
        pred_flat = (prob_flat >= 0.5).astype(np.uint8)
        error_mask = (pred_flat != gt_flat).astype(np.float32)

        # 1. 不确定性归一化
        # 直接除以理论最大值，保持绝对物理意义
        unc_norm = unc_flat / global_norm_max
        # 截断到 [0, 1] 防止溢出 (虽然普通方差理论上不会溢出0.25)
        unc_norm = np.clip(unc_norm, 0, 1)
            
        # 2. & 3. 分桶并计算误分类率
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = []
        error_rates = []
        bin_counts = []

        print(f"计算不确定性-错误分布 (Bins={n_bins})...")
        for i in range(n_bins):
            lower = bin_edges[i]
            upper = bin_edges[i+1]
            
            # 最后一个bin包含上界
            if i == n_bins - 1:
                mask = (unc_norm >= lower) & (unc_norm <= upper)
            else:
                mask = (unc_norm >= lower) & (unc_norm < upper)
            
            count = mask.sum()
            bin_centers.append((lower + upper) / 2.0)
            bin_counts.append(int(count))

            if count > 0:
                error_rate = error_mask[mask].mean()
                error_rates.append(float(error_rate))
            else:
                error_rates.append(0.0) # 或者 np.nan，视绘图需求

            # print(f"  Bin {i}: [{lower:.2f}, {upper:.2f}), Count={count}, ErrorRate={error_rates[-1]:.4f}")

        return bin_centers, error_rates, bin_counts

    def plot_uncertainty_error_profile(self, bin_centers, error_rates, bin_counts, save_dir: str, case_name: str) -> str:
        """绘制并保存不确定性-错误分布曲线（高分期刊风格 - 无衬线字体）"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 临时调整字体配置为无衬线字体 (Arial/Helvetica/DejaVu Sans)
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
        plt.rcParams['font.size'] = 14
        plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
        
        fig, ax1 = plt.subplots(figsize=(10, 8))

        # 颜色定义 (高对比度、低饱和度、稳重感)
        color_error = "#a92c2d"  
        color_count = "#005e9b"  
        
        # --- 绘制错误率曲线 (左轴) ---
        ax1.set_xlabel('Voxel-wise Uncertainty', fontsize=16, fontweight='bold', color='black')
        ax1.set_ylabel('Misclassification Rate', color=color_error, fontsize=16, fontweight='bold')
        
        # 优化折线样式：加粗线条，清晰的标记点，无白边
        line1 = ax1.plot(bin_centers, error_rates, marker='o', color=color_error, 
                         linewidth=3, markersize=9,
                         label='Misclassification Rate', zorder=10)
        
        ax1.tick_params(axis='y', labelcolor=color_error, labelsize=14, width=2, color='black')
        ax1.tick_params(axis='x', labelsize=14, width=2, color='black')
        
        # 设置Y轴范围，稍微留出上方空间
        max_error = max(error_rates) if error_rates else 0.1
        ax1.set_ylim(0, max(max_error * 1.2, 0.1))

        # --- 绘制体素数量分布 (右轴，柱状图) ---
        ax2 = ax1.twinx()  
        ax2.set_ylabel('Voxel Count (log scale)', color=color_count, fontsize=16, fontweight='bold')  
        
        # 优化柱状图样式：增加边框，调整透明度，颜色低饱和度
        width = (bin_centers[1] - bin_centers[0]) * 0.85
        bar1 = ax2.bar(bin_centers, bin_counts, width=width, color=color_count, 
                       alpha=0.6, edgecolor='black', linewidth=1.0, 
                       label='Voxel Count', zorder=1)
        
        ax2.tick_params(axis='y', labelcolor=color_count, labelsize=14, width=2, color='black')
        ax2.set_yscale('log') # 保持对数坐标
        # 隐藏右侧y轴的小刻度，只保留大刻度
        ax2.yaxis.set_minor_locator(NullLocator())

        # --- 美化布局 ---
        # 确保 ax1 在 ax2 上层，解决折线被柱状图遮挡及颜色混合问题
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)

        # 开启上边框
        ax1.spines['top'].set_visible(True)
        ax1.spines['top'].set_linewidth(2)
        ax1.spines['top'].set_color('black')
        
        # 隐藏 ax2 的左脊柱（避免覆盖 ax1 的红色脊柱）和上脊柱（避免重叠）
        ax2.spines['left'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        
        # 加粗剩余边框，所有轴都使用黑色
        ax1.spines['left'].set_linewidth(2)
        ax1.spines['left'].set_color('black')
        ax1.spines['bottom'].set_linewidth(2)
        ax1.spines['bottom'].set_color('black')
        ax2.spines['right'].set_linewidth(2)
        ax2.spines['right'].set_color('black')
        
        # --- 图例优化 ---
        # 合并双轴图例，添加黑色矩形边框，移到右侧
        lines = line1 + [bar1]
        labels = [l.get_label() for l in lines]
        legend = ax1.legend(lines, labels, loc='upper right', frameon=True, fontsize=14, 
                           edgecolor='black', facecolor='white', framealpha=1.0)
        legend.get_frame().set_linewidth(1.5)

        out_path = os.path.join(save_dir, f'{case_name}_uncertainty_error_profile.png')
        # 提高DPI至600，满足期刊印刷要求
        plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✅ 已保存不确定性-错误分布曲线 (期刊风格): {out_path}")
        return out_path

    def plot_dice_reject_curve(self, rejection_rates, dice_scores, save_dir: str, case_name: str, auarc: float = None) -> str:
        """绘制体素级 Dice-Reject 曲线并保存。"""
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(6, 4))
        x_pct = [x * 100 for x in rejection_rates]
        plt.plot(x_pct, dice_scores, marker='o')
        plt.xlabel('Rejected voxels (%)')
        plt.ylabel('Dice on accepted voxels')
        plt.title(f'Dice-Reject Curve (voxel-level) - {case_name}')
        plt.grid(True, alpha=0.3)

        # 标注 r=0 时的 Dice
        r0 = 0.0
        d0 = dice_scores[0] if len(dice_scores) > 0 else None
        if d0 is not None:
            plt.scatter([r0 * 100], [d0], color='red', zorder=5)
            plt.annotate(f"[0.00, {d0:.4f}]", (r0 * 100, d0), textcoords="offset points", xytext=(8, 8), ha='left', color='red')

        # 标注最大 Dice 的拒绝率
        if len(dice_scores) > 0:
            idx_max = int(np.argmax(dice_scores))
            r_best = rejection_rates[idx_max]
            d_best = dice_scores[idx_max]
            plt.scatter([r_best * 100], [d_best], color='green', zorder=5)
            plt.annotate(f"[{r_best:.2f}, {d_best:.4f}]", (r_best * 100, d_best), textcoords="offset points", xytext=(8, -12), ha='left', color='green')

        out_path = os.path.join(save_dir, f'{case_name}_dice_reject_curve.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✅ 已保存 Dice-Reject 曲线: {out_path}")
        return out_path


def set_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_mode", default=True, type=bool)
    parser.add_argument("--resume", type=str, required=True, help="模型权重路径")
    parser.add_argument("-infer_overlap", default=0.5, type=float)
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
    parser.add_argument('-work_dir', type=str, default='D:/Szy_projects/SegVol-main')
    parser.add_argument('--demo_config', type=str, required=True, help="配置文件路径")
    parser.add_argument("--clip_ckpt", type=str, default='./config/clip')
    parser.add_argument("--n_tta", type=int, default=10, help="TTA增强次数")
    parser.add_argument("--save_dir", type=str, default="./uncertainty_analysis", help="结果保存目录")
    return parser.parse_args()


def main():
    args = set_parse()

    # 设置设备
    gpu = 0
    torch.cuda.set_device(gpu)
    device = torch.device(f'cuda:{gpu}')

    print("构建模型...")
    # 构建SAM基础模型
    sam_model = sam_model_registry['vit'](args=args)

    # 构建SegVol模型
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

    # 加载权重
    if os.path.isfile(args.resume):
        loc = f'cuda:{gpu}'
        checkpoint = torch.load(args.resume, map_location=loc)
        segvol_model.load_state_dict(checkpoint['model'], strict=True)
        print(f"已加载权重: {args.resume}")
    else:
        raise FileNotFoundError(f"权重文件不存在: {args.resume}")
    
    # 设置为评估模式，禁用Dropout和使用BN的运行统计
    segvol_model.eval()
    print("Model set to evaluation mode")

    # 加载配置
    with open(args.demo_config, 'r') as file:
        config_dict = json.load(file)
    ct_path = config_dict['demo_case']['ct_path']
    gt_path = config_dict['demo_case']['gt_path']
    categories = config_dict['categories']

    # 数据预处理
    data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size)

    # 设置推理参数
    args.use_zoom_in = True
    args.use_text_prompt = True
    args.use_box_prompt = True
    args.use_point_prompt = False

    # 创建不确定度分析器
    analyzer = UncertaintyAnalyzer(segvol_model, args, device)

    # 进行TTA不确定度分析
    image = data_item["image"].float()
    image_zoom_out = data_item["zoom_out_image"].float()
    gt3D = data_item["label"]
    gt3D_zoom_out = data_item['zoom_out_label']

    print(f"\n🚀 开始TTA方差不确定度分析...")
    print(f"数据形状: CT图像 {image.shape}, 标签 {gt3D.shape}")

    # 执行TTA预测
    tta_results = analyzer.predict_with_tta(
        image.unsqueeze(0), image_zoom_out.unsqueeze(0),
        gt3D.unsqueeze(0), gt3D_zoom_out.unsqueeze(0),
        categories, args.n_tta
    )

    if tta_results[0] is None:
        print("❌ TTA预测失败，退出程序")
        return

    # 解包结果
    mean_pred, variance_uncertainty, dice_scores, strategy_descriptions, predictions_tensor = tta_results

    # 生成案例名
    case_name = os.path.basename(ct_path).split('.')[0]

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 准备标签数据
    gt_label_viz = (gt3D[0] > 0.5).float()

    # 执行基线预测
    print(f"\n🔍 执行基线预测...")
    baseline_pred, baseline_dice = analyzer.baseline_prediction(
        image.unsqueeze(0), image_zoom_out.unsqueeze(0),
        gt3D.unsqueeze(0), gt3D_zoom_out.unsqueeze(0),
        categories
    )

    # 生成 Dice-Reject 曲线
    print(f"\n🎨 生成 Dice-Reject 曲线...")
    rejection_rates, dice_scores_on_accepted, best_reject_rate, best_dice, accepted_gt_voxels_at_best = analyzer.compute_dice_reject_curve(
        mean_pred, gt_label_viz, variance_uncertainty
    )
    dice_reject_curve_path = analyzer.plot_dice_reject_curve(
        rejection_rates, dice_scores_on_accepted, args.save_dir, case_name
    )

    # 生成 不确定性-错误分布曲线
    print(f"\n🎨 生成不确定性-错误分布曲线...")
    ue_bin_centers, ue_error_rates, ue_bin_counts = analyzer.compute_uncertainty_error_profile(
        mean_pred, gt_label_viz, variance_uncertainty, n_bins=10
    )
    ue_profile_path = analyzer.plot_uncertainty_error_profile(
        ue_bin_centers, ue_error_rates, ue_bin_counts, args.save_dir, case_name
    )

    # 保存结果
    results = {
        'case_name': case_name,
        'baseline_dice': float(baseline_dice),
        'dice_scores': [float(score) for score in dice_scores],
        'dice_mean': float(np.mean(dice_scores)),
        'dice_std': float(np.std(dice_scores)),
        'variance_mean': float(torch.mean(variance_uncertainty).item()),
        'variance_max': float(torch.max(variance_uncertainty).item()),
        'strategy_descriptions': strategy_descriptions,
        'dice_reject_curve_path': dice_reject_curve_path,
        'uncertainty_error_profile_path': ue_profile_path,
        'ue_error_rates': ue_error_rates,
        'best_reject_rate': best_reject_rate,
        'best_dice': best_dice,
        'accepted_gt_voxels_at_best': accepted_gt_voxels_at_best,
    }

    results_path = os.path.join(args.save_dir, f'{case_name}_variance_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 输出简要报告
    print(f"\n{'=' * 50}")
    print(f"🎯 方差不确定度分析报告")
    print(f"{'=' * 50}")
    print(f"案例: {case_name}")
    print(f"基线Dice分数: {results['baseline_dice']:.4f}")
    print(f"TTA Dice分数: {results['dice_mean']:.4f} ± {results['dice_std']:.4f}")
    print(f"方差不确定度: 均值={results['variance_mean']:.6f}, 最大={results['variance_max']:.6f}")
    print(f"Dice-Reject曲线: {dice_reject_curve_path}")
    print(f"不确定性-错误分布曲线: {ue_profile_path}")
    print(f"最佳拒绝率: {results['best_reject_rate']:.2f}")
    print(f"最佳Dice分数: {results['best_dice']:.4f}")
    print(f"接受区域GT肿瘤体素数: {results['accepted_gt_voxels_at_best']}")
    print(f"结果文件: {results_path}")
    print(f"✅ 分析完成!")


if __name__ == "__main__":
    main()
