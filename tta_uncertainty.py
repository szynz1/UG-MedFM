import random
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from monai.transforms import (
    RandFlip, RandScaleIntensity, RandShiftIntensity,
    RandGaussianNoise, RandGaussianSmooth,
)
from monai.utils import set_determinism
from tqdm import tqdm

from utils.monai_inferers_utils import (
    build_binary_cube, generate_box, logits2roi_coor, sliding_window_inference,
)
from utils.noisy_box_eval import flip_box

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
        """返回对齐到原始空间的 TTA 概率图，形状为 (N, D, H, W)。
        所有策略均失败时返回 None。
        - strategies: 可选，传入一个长度为 n_tta 的列表，每个元素是一个由若干变换函数组成的列表
        - seed: 可选，若提供，则在每次 TTA 循环开始时以 (seed + i) 复位 random/np/torch 的随机种子，确保不同CT复用相同的随机参数序列
        - box_prompt: 可选，原 zoom-out 网格的固定浮点框；随空间翻转同步变换。
        - strict: 为 True 时拒绝变换/推理失败与不完整的 TTA 策略集。
        """
        print(f"开始TTA预测，生成{n_tta}个组合增强策略...")

        predictions = []
        self.last_tta_status = {"completed": 0, "empty_predictions": 0}
        dice_scores = []

        # 生成或使用外部给定的组合变换策略（MONAI Compose对象）
        if strategies is None:
            strategies = self.tta_transforms.generate_combination_strategies(n_tta, seed=seed or 42)
        if strict and len(strategies) != n_tta:
            raise ValueError(f"Expected {n_tta} TTA strategies, got {len(strategies)}")

        for i, transform_compose in enumerate(tqdm(strategies, desc="TTA预测")):
            try:
                # 若指定了随机种子，确保不同CT使用完全相同的随机参数序列
                if seed is not None:
                    random.seed(seed + i)
                    np.random.seed(seed + i)
                    torch.manual_seed(seed + i)

                # 创建策略描述（MONAI变换）
                transform_names = [type(t).__name__ for t in transform_compose.transforms]
                strategy_desc = f"策略{i + 1}: {' + '.join(transform_names)}"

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

        if not predictions:
            print("❌ 警告：没有成功的TTA预测")
            return None

        print(f"\n🎯 TTA预测完成！成功预测次数: {len(predictions)}/{n_tta}")
        if dice_scores:
            print(f"  Dice分数: {np.mean(dice_scores):.4f} ± {np.std(dice_scores):.4f}")
        return torch.stack(predictions)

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
