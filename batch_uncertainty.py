import argparse
import os
import json
from typing import List

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

# 设置字体为Arial
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

from segment_anything_volumetric import sam_model_registry
from network.model import SegVol
from data_process.demo_data_process import process_ct_gt

# 复用 tta_uncertainty 中的不确定度计算与基线预测逻辑
# 为避免循环依赖或主流程运行，这里仅导入类，不调用主函数
from tta_uncertainty import UncertaintyAnalyzer
from uncertainty_eval_utils import evaluate_uncertainty


def parse_args():
    parser = argparse.ArgumentParser("Batch uncertainty-vs-Dice analysis (3D, case-level)")
    parser.add_argument("--resume", type=str, required=True, help="模型权重路径")
    parser.add_argument("--clip_ckpt", type=str, default="./config/clip")
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
    parser.add_argument("-infer_overlap", default=0.5, type=float)

    # 数据目录
    parser.add_argument("--ct_dir", type=str, required=True, help="CT目录(nii/nii.gz)")
    parser.add_argument("--label_dir", type=str, required=True, help="GT目录(nii/nii.gz)")

    # 其他
    parser.add_argument("--out_dir", type=str, default="./uncertainty_analysis", help="结果输出目录")
    parser.add_argument("--category", type=str, default="Cervical cancer", help="二分类前景类别名，用于提示")
    parser.add_argument("--n_tta", type=int, default=10, help="TTA增强次数")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_zoom_in", default=True, help="基线预测是否使用zoom-in")
    parser.add_argument("--plot_global_ue",type=bool, default=True, help="是否绘制全局不确定性-错误分布曲线")

    return parser.parse_args()


def build_model(args) -> torch.nn.Module:
    sam = sam_model_registry['vit'](args=args)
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

    if os.path.isfile(args.resume):
        loc = f'cuda:{args.gpu}'
        ckpt = torch.load(args.resume, map_location=loc)
        model.load_state_dict(ckpt['model'], strict=True)
        print(f"Loaded checkpoint: {args.resume}")
    else:
        raise FileNotFoundError(f"权重文件不存在: {args.resume}")
    
    # 设置为评估模式，禁用Dropout和使用BN的运行统计
    model.eval()
    print("Model set to evaluation mode")
    return model


def list_cases(ct_dir: str) -> List[str]:
    files = [f for f in os.listdir(ct_dir) if f.endswith('.nii') or f.endswith('.nii.gz')]
    files.sort()
    return files

def compute_pairwise_dice(predictions_tensor: torch.Tensor, threshold: float = 0.5) -> float:
    """
    计算多次TTA预测结果之间的平均两两Dice系数

    Args:
        predictions_tensor: TTA预测结果 [n_tta, D, H, W]
        threshold: 二值化阈值

    Returns:
        float: 平均两两Dice系数
    """
    n_tta = predictions_tensor.shape[0]
    
    # 二值化预测结果 - 保持为bool类型以节省内存 (占用空间仅为float32的1/4)
    # predictions_tensor 可能是 float16，比较运算后变为 bool
    binary_preds = (predictions_tensor >= threshold)  # [n_tta, D, H, W] (bool)
    
    print(f"Computing MPD for {n_tta} TTA predictions...")
    
    # 计算预测之间的两两Dice
    if n_tta < 2:
        return 1.0
    
    dice_scores = []
    
    # 计算所有两两组合的Dice系数
    for i in range(n_tta):
        for j in range(i + 1, n_tta):
            pred_i = binary_preds[i]  # [D, H, W] bool
            pred_j = binary_preds[j]  # [D, H, W] bool
            
            # 计算Dice系数 - 在求和时转为float以避免溢出，但中间结果用位运算
            # (pred_i & pred_j) 是位运算 AND，比乘法快且省内存
            intersection = (pred_i & pred_j).sum().float()
            sum_preds = pred_i.sum().float() + pred_j.sum().float()
            
            if sum_preds > 0:
                dice = (2.0 * intersection) / sum_preds
            else:
                dice = torch.tensor(1.0, device=intersection.device)
            
            dice_scores.append(dice.item())
    
    # 返回结果
    mpd = float(np.mean(dice_scores)) if dice_scores else 1.0
    
    return mpd


def compute_case_entropy_uncertainty_metrics(
    entropy_uncertainty: torch.Tensor,
    predictions_tensor: torch.Tensor,
    mean_pred: torch.Tensor,
    threshold: float = 0.5
) -> dict:
    """
    计算基于熵的病例级不确定度指标：MPD

    Args:
        entropy_uncertainty: 体素级平均熵不确定度 [D, H, W] (不再使用，保留兼容性)
        predictions_tensor: TTA预测结果 [n_tta, D, H, W]
        mean_pred: 平均预测概率图 [D, H, W]
        threshold: 前景阈值

    Returns:
        dict: 包含MPD指标的字典
    """
    results = {}

    # 1. 计算MPD (Mean Pairwise Dice) - 使用1-MPD作为不确定度
    mpd = compute_pairwise_dice(predictions_tensor, threshold)
    results['mpd'] = float(mpd)
    results['mpd_uncertainty'] = float(1.0 - mpd)

    # 2. 计算前景体素数量（用于统计）
    pred_mask = (mean_pred >= threshold)  # [D, H, W] 布尔掩模
    foreground_voxel_count = int(pred_mask.sum().item())
    results['foreground_voxel_count'] = foreground_voxel_count

    return results


def ensure_dir(path: str):
    """确保目录存在，如果不存在则创建"""
    # 规范化路径，避免混合斜杠问题
    normalized_path = os.path.normpath(path)
    os.makedirs(normalized_path, exist_ok=True)
    print(f"确保目录存在: {normalized_path}")


def partial_spearman_correlation(x, y, z):
    """
    计算偏Spearman秩相关系数

    Args:
        x: 变量X (uncertainty)
        y: 变量Y (dice)
        z: 控制变量Z (gt_voxel_count 或 lesion_volume_ratio)

    Returns:
        tuple: (偏相关系数, p值)

    公式: ρ_XY|Z = (ρ_XY - ρ_XZ * ρ_YZ) / sqrt((1 - ρ_XZ²)(1 - ρ_YZ²))
    """
    # 计算各对变量的Spearman相关系数
    rho_xy, _ = spearmanr(x, y)
    rho_xz, _ = spearmanr(x, z)
    rho_yz, _ = spearmanr(y, z)

    # 计算偏相关系数
    numerator = rho_xy - rho_xz * rho_yz
    denominator = np.sqrt((1 - rho_xz**2) * (1 - rho_yz**2))

    if denominator == 0:
        return np.nan, np.nan

    partial_rho = numerator / denominator

    # 计算自由度和t统计量来估计p值
    n = len(x)
    df = n - 3  # 自由度 = 样本数 - 控制变量数 - 2

    if df <= 0 or abs(partial_rho) >= 1:
        p_value = np.nan
    else:
        # t统计量
        t_stat = partial_rho * np.sqrt(df / (1 - partial_rho**2))
        # 使用t分布计算双尾p值
        from scipy.stats import t
        p_value = 2 * (1 - t.cdf(abs(t_stat), df))

    return partial_rho, p_value


def try_import_pingouin():
    """尝试导入pingouin库，如果失败则返回None"""
    try:
        import pingouin as pg
        return pg
    except ImportError:
        print("Warning: pingouin库未安装，将使用自实现的偏相关计算")
        return None


def extract_all_cases_sorted_by_uncertainty(records: List[dict], uncertainty_metrics: List[str], out_dir: str):
    """
    提取所有病例按各种不确定度指标从高到低排序

    Args:
        records: 病例记录列表
        uncertainty_metrics: 不确定度指标列表
        out_dir: 输出目录
    """
    if not records:
        print("没有病例记录，跳过病例排序提取")
        return

    for metric in uncertainty_metrics:
        print(f"\n=== 提取所有病例按{metric}排序 ===")

        # 提取数据并计算病灶体积占比
        cases_data = []
        for record in records:
            if metric in record:
                case_data = {
                    'case': record['case'],
                    'dice': record['dice'],
                    'uncertainty': record[metric],
                    'gt_voxel_count': record['gt_voxel_count'],
                    'total_voxels': record['total_voxels'],
                    'lesion_volume_ratio': record['gt_voxel_count'] / record['total_voxels']
                }
                cases_data.append(case_data)

        if not cases_data:
            print(f"  {metric} 下没有有效数据")
            continue

        # 按不确定度从高到低排序
        cases_data.sort(key=lambda x: x['uncertainty'], reverse=True)

        # 保存所有病例
        result = {
            'metric': metric,
            'total_cases': len(cases_data),
            'cases': cases_data
        }

        output_file = os.path.join(out_dir, f'all_cases_sorted_by_{metric}.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"  已保存{len(cases_data)}个病例按{metric}排序到: {output_file}")

        # 打印统计信息
        if cases_data:
            uncertainties = [case['uncertainty'] for case in cases_data]
            dices = [case['dice'] for case in cases_data]
            print(f"  {metric}范围: {min(uncertainties):.6f} - {max(uncertainties):.6f}")
            print(f"  Dice范围: {min(dices):.4f} - {max(dices):.4f}")
            print(f"  前10个病例的{metric}: {[f'{u:.6f}' for u in uncertainties[:10]]}")


def uncertainty_correlation_analysis(records: List[dict], uncertainty_metrics: List[str], out_dir: str):
    """
    进行各种不确定度指标与Dice的相关性分析，包括原始相关性和偏相关性分析

    Args:
        records: 病例记录列表
        uncertainty_metrics: 不确定度指标列表
        out_dir: 输出目录
    """
    if not records:
        print("没有病例记录，跳过相关性分析")
        return

    # 尝试导入pingouin库
    pg = try_import_pingouin()

    for metric in uncertainty_metrics:
        print(f"\n=== {metric} 的相关性分析 ===")

        # 准备数据
        cases_data = []
        for record in records:
            if metric in record:
                case_data = {
                    'case': record['case'],
                    'dice': record['dice'],
                    'uncertainty': record[metric],
                    'gt_voxel_count': record['gt_voxel_count'],
                    'total_voxels': record['total_voxels'],
                    'lesion_volume_ratio': record['gt_voxel_count'] / record['total_voxels']
                }
                cases_data.append(case_data)

        if len(cases_data) < 3:
            print(f"  {metric} 下数据不足，跳过相关性分析")
            continue

        # 提取变量
        uncertainties = np.array([case['uncertainty'] for case in cases_data])
        dices = np.array([case['dice'] for case in cases_data])
        gt_voxel_counts = np.array([case['gt_voxel_count'] for case in cases_data])
        lesion_volume_ratios = np.array([case['lesion_volume_ratio'] for case in cases_data])

        # 计算原始Spearman相关性
        original_r, original_p = spearmanr(uncertainties, dices)
        p_str = f"{original_p:.2e}" if original_p < 0.001 else f"{original_p:.4f}"
        print(f"  原始Spearman相关系数: r = {original_r:.4f}, p = {p_str}")

        # 控制gt_voxel_count的偏相关分析
        if pg is not None:
            try:
                # 使用pingouin计算偏相关
                df_temp = pd.DataFrame({
                    'uncertainty': uncertainties,
                    'dice': dices,
                    'gt_voxel_count': gt_voxel_counts
                })
                partial_corr_gt = pg.partial_corr(data=df_temp, x='uncertainty', y='dice',
                                                covar='gt_voxel_count', method='spearman')
                partial_r_gt = partial_corr_gt['r'].iloc[0]
                partial_p_gt = partial_corr_gt['p-val'].iloc[0]
            except Exception as e:
                print(f"    pingouin计算失败，使用自实现方法: {e}")
                partial_r_gt, partial_p_gt = partial_spearman_correlation(uncertainties, dices, gt_voxel_counts)
        else:
            partial_r_gt, partial_p_gt = partial_spearman_correlation(uncertainties, dices, gt_voxel_counts)

        p_gt_str = f"{partial_p_gt:.2e}" if partial_p_gt < 0.001 else f"{partial_p_gt:.4f}"
        print(f"  控制gt_voxel_count的偏Spearman相关系数: r = {partial_r_gt:.4f}, p = {p_gt_str}")

        # 控制lesion_volume_ratio的偏相关分析
        if pg is not None:
            try:
                df_temp = pd.DataFrame({
                    'uncertainty': uncertainties,
                    'dice': dices,
                    'lesion_volume_ratio': lesion_volume_ratios
                })
                partial_corr_ratio = pg.partial_corr(data=df_temp, x='uncertainty', y='dice',
                                                   covar='lesion_volume_ratio', method='spearman')
                partial_r_ratio = partial_corr_ratio['r'].iloc[0]
                partial_p_ratio = partial_corr_ratio['p-val'].iloc[0]
            except Exception as e:
                print(f"    pingouin计算失败，使用自实现方法: {e}")
                partial_r_ratio, partial_p_ratio = partial_spearman_correlation(uncertainties, dices, lesion_volume_ratios)
        else:
            partial_r_ratio, partial_p_ratio = partial_spearman_correlation(uncertainties, dices, lesion_volume_ratios)

        p_ratio_str = f"{partial_p_ratio:.2e}" if partial_p_ratio < 0.001 else f"{partial_p_ratio:.4f}"
        print(f"  控制lesion_volume_ratio的偏Spearman相关系数: r = {partial_r_ratio:.4f}, p = {p_ratio_str}")

        # 保存控制gt_voxel_count后的结果
        save_partial_correlation_results(
            cases_data, metric, 'gt_voxel_count',
            original_r, original_p, partial_r_gt, partial_p_gt,
            out_dir
        )

        # 保存控制lesion_volume_ratio后的结果
        save_partial_correlation_results(
            cases_data, metric, 'lesion_volume_ratio',
            original_r, original_p, partial_r_ratio, partial_p_ratio,
            out_dir
        )


def save_partial_correlation_results(cases_data: List[dict], metric: str, control_variable: str,
                                   original_r: float, original_p: float,
                                   partial_r: float, partial_p: float,
                                   out_dir: str):
    """
    保存偏相关分析统计结果

    Args:
        cases_data: 病例数据列表
        metric: 不确定度指标名称
        control_variable: 控制变量名称
        original_r: 原始Spearman相关系数
        original_p: 原始Spearman相关系数p值
        partial_r: 偏Spearman相关系数
        partial_p: 偏Spearman相关系数p值
        out_dir: 输出目录
    """
    # 准备输出数据（仅保存统计结果，不保存病例详情）
    result = {
        'metric': metric,
        'control_variable': control_variable,
        'original_spearman_r': float(original_r),
        'original_spearman_p': float(original_p),
        'partial_spearman_r': float(partial_r),
        'partial_spearman_p': float(partial_p),
        'total_cases': len(cases_data)
    }

    # 保存结果
    output_file = os.path.join(out_dir, f'partial_corr_control_{control_variable}_{metric}.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"  已保存控制{control_variable}的偏相关结果到: {output_file}")


def rejection_analysis(records: List[dict], uncertainty_metrics: List[str], out_dir: str):
    """
    基于不确定度进行病例拒绝分析

    Args:
        records: 病例记录列表，每个记录包含dice和各种不确定度指标
        uncertainty_metrics: 不确定度指标名称列表，如['mpd_uncertainty']
        out_dir: 输出目录
    """
    if not records:
        print("没有病例记录，跳过拒绝分析")
        return

    # 拒绝比例：0%, 5%, 10%, ..., 95%
    rejection_rates = np.arange(0, 100, 5)  # [0, 5, 10, ..., 95]

    # 计算基准平均Dice（所有病例）
    baseline_dice = np.mean([r['dice'] for r in records])
    print(f"\n基准平均Dice（所有{len(records)}个病例）: {baseline_dice:.4f}")

    # 为每个不确定度指标进行拒绝分析
    rejection_results = {}

    for metric_name in uncertainty_metrics:
        print(f"\n=== {metric_name} 的拒绝分析 ===")

        # 提取该指标下的不确定度值和Dice
        uncertainty_values = [r[metric_name] for r in records]
        dice_scores = [r['dice'] for r in records]

        # 按不确定度从高到低排序
        sorted_indices = np.argsort(uncertainty_values)[::-1]  # 降序
        sorted_dice = np.array(dice_scores)[sorted_indices]

        # 对每个拒绝率计算剩余病例的平均Dice
        rejection_dice_means = []
        rejection_dice_stds = []
        rejection_n_remaining = []

        for reject_rate in rejection_rates:
            n_total = len(records)
            n_reject = int(np.round(n_total * reject_rate / 100.0))
            n_remaining = n_total - n_reject

            if n_remaining <= 0:
                # 如果拒绝了所有病例，设为NaN
                rejection_dice_means.append(np.nan)
                rejection_dice_stds.append(np.nan)
                rejection_n_remaining.append(0)
            else:
                # 保留后面的病例（低不确定度）
                remaining_dice = sorted_dice[n_reject:]
                mean_dice = np.mean(remaining_dice)
                std_dice = np.std(remaining_dice, ddof=1) if len(remaining_dice) > 1 else 0.0

                rejection_dice_means.append(mean_dice)
                rejection_dice_stds.append(std_dice)
                rejection_n_remaining.append(n_remaining)

                print(f"  拒绝率 {reject_rate:2.0f}%: 剩余 {n_remaining:3d} 例, 平均Dice = {mean_dice:.4f} ± {std_dice:.4f}")

        # 找到最高Dice及其对应的拒绝率
        valid_means = [x for x in rejection_dice_means if not np.isnan(x)]
        if valid_means:
            max_dice = np.nanmax(rejection_dice_means)
            max_idx = np.nanargmax(rejection_dice_means)
            max_reject_rate = rejection_rates[max_idx]
            max_n_remaining = rejection_n_remaining[max_idx]

            print(f"  最高平均Dice: {max_dice:.4f} (拒绝率 {max_reject_rate:.0f}%, 剩余 {max_n_remaining} 例)")
            print(f"  相比基准提升: {max_dice - baseline_dice:+.4f}")
        else:
            max_dice = np.nan
            max_reject_rate = np.nan
            max_n_remaining = 0

        # 保存结果
        rejection_results[metric_name] = {
            'rejection_rates': rejection_rates.tolist(),
            'dice_means': rejection_dice_means,
            'dice_stds': rejection_dice_stds,
            'n_remaining': rejection_n_remaining,
            'max_dice': float(max_dice) if not np.isnan(max_dice) else None,
            'max_reject_rate': float(max_reject_rate) if not np.isnan(max_reject_rate) else None,
            'max_n_remaining': int(max_n_remaining),
            'baseline_dice': float(baseline_dice)
        }

    # 绘制拒绝率-Dice关系图
    plot_rejection_curves(rejection_results, baseline_dice, out_dir)

    # 保存详细结果
    rejection_json = os.path.join(out_dir, 'rejection_analysis.json')
    with open(rejection_json, 'w', encoding='utf-8') as f:
        json.dump(rejection_results, f, indent=2, ensure_ascii=False)
    print(f"\n拒绝分析结果已保存到: {rejection_json}")

    return rejection_results


def plot_rejection_curves(rejection_results: dict, baseline_dice: float, out_dir: str):
    """为每个不确定度指标绘制单独的拒绝率与Dice关系曲线图"""

    # 使用新的指标
    uncertainty_metrics = list(rejection_results.keys())

    # 为每个指标生成单独的图
    for metric in uncertainty_metrics:
        if metric not in rejection_results:
            continue

        plt.figure(figsize=(5, 5))

        result = rejection_results[metric]
        rejection_rates = result['rejection_rates']
        dice_means = result['dice_means']
        max_dice = result['max_dice']
        max_reject_rate = result['max_reject_rate']

        # 设置颜色和样式
        if metric == 'mpd_uncertainty':
            color = '#1f77b4'  # 蓝色
            linestyle = '-'
            marker = 'o'
            label = 'MPD Uncertainty (1-MPD)'
        else:
            color = '#ff7f0e'  # 橙色
            linestyle = ':'
            marker = 'x'
            label = metric

        # 绘制曲线
        plt.plot(rejection_rates, dice_means, linestyle=linestyle, marker=marker,
                color=color, linewidth=2.5, markersize=4)

        plt.xlabel('Rejection Rate (%)', fontfamily='Arial', fontsize=13)
        plt.ylabel('Mean Dice Score', fontfamily='Arial', fontsize=13)

        # 设置标题
        if metric == 'mpd_uncertainty':
            title = 'Rejection Analysis: MPD Uncertainty (1-MPD)\nMean Dice vs Rejection Rate (Rejecting High-Uncertainty Cases)'
        else:
            title = f'Rejection Analysis: {metric}\nMean Dice vs Rejection Rate (Rejecting High-Uncertainty Cases)'
        
        plt.title(title, fontfamily='Arial', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xlim(-2, 97)
        
        # 设置刻度标签字体
        plt.tick_params(labelsize=11)
        for label in plt.gca().get_xticklabels():
            label.set_fontfamily('Arial')
        for label in plt.gca().get_yticklabels():
            label.set_fontfamily('Arial')

        # 设置y轴范围
        current_dice_values = [x for x in dice_means if not np.isnan(x)]
        if current_dice_values:
            y_min = min(min(current_dice_values), baseline_dice) - 0.01
            y_max = max(max(current_dice_values), baseline_dice) + 0.01
            plt.ylim(y_min, y_max)

        plt.tight_layout()

        # 保存图像
        fig_path = os.path.join(out_dir, f'rejection_analysis_{metric}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"拒绝分析曲线图已保存到: {fig_path}")

    # 生成总览图（所有指标在一张图上）
    plot_rejection_curves_overview(rejection_results, baseline_dice, out_dir)

    # 创建汇总表格
    create_rejection_summary_table(rejection_results, baseline_dice, out_dir)


def plot_rejection_curves_overview(rejection_results: dict, baseline_dice: float, out_dir: str):
    """绘制所有指标的总览图"""

    plt.figure(figsize=(12, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(rejection_results)))

    for i, (metric_name, result) in enumerate(rejection_results.items()):
        rejection_rates = result['rejection_rates']
        dice_means = result['dice_means']
        max_dice = result['max_dice']
        max_reject_rate = result['max_reject_rate']

        # 绘制曲线
        plt.plot(rejection_rates, dice_means, 'o-', color=colors[i],
                label=f'{metric_name}', linewidth=2, markersize=4)

        # 标记最高点
        if max_dice is not None and max_reject_rate is not None:
            plt.plot(max_reject_rate, max_dice, '*', color=colors[i],
                    markersize=12, markeredgecolor='black', markeredgewidth=1)
            # 添加文本标注
            plt.annotate(f'{max_dice:.3f}\n({max_reject_rate:.0f}%)',
                        xy=(max_reject_rate, max_dice),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, ha='left',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.3))

    # 绘制基准线
    plt.axhline(y=baseline_dice, color='red', linestyle='--', linewidth=2,
                label=f'Baseline (all cases): {baseline_dice:.3f}')

    plt.xlabel('Rejection Rate (%)')
    plt.ylabel('Mean Dice Score')
    plt.title('Rejection Analysis Overview: MPD-based Uncertainty Metrics\nMean Dice vs Rejection Rate (Rejecting High-Uncertainty Cases)')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xlim(-2, 97)

    # 设置y轴范围，确保能看到所有数据点
    all_dice_values = []
    for result in rejection_results.values():
        all_dice_values.extend([x for x in result['dice_means'] if not np.isnan(x)])
    if all_dice_values:
        y_min = min(min(all_dice_values), baseline_dice) - 0.01
        y_max = max(max(all_dice_values), baseline_dice) + 0.01
        plt.ylim(y_min, y_max)

    plt.tight_layout()

    # 保存图像
    fig_path = os.path.join(out_dir, 'rejection_analysis_overview.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"拒绝分析总览图已保存到: {fig_path}")


def create_rejection_summary_table(rejection_results: dict, baseline_dice: float, out_dir: str):
    """创建拒绝分析的汇总表格"""
    import csv

    # 创建汇总表格
    summary_csv = os.path.join(out_dir, 'rejection_analysis_summary.csv')
    with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Uncertainty_Metric', 'Baseline_Dice', 'Max_Dice', 'Max_Reject_Rate(%)',
                        'Remaining_Cases', 'Improvement', 'Relative_Improvement(%)'])

        for metric_name, result in rejection_results.items():
            max_dice = result['max_dice']
            max_reject_rate = result['max_reject_rate']
            max_n_remaining = result['max_n_remaining']

            if max_dice is not None:
                improvement = max_dice - baseline_dice
                relative_improvement = (improvement / baseline_dice) * 100
                writer.writerow([
                    metric_name, f"{baseline_dice:.4f}", f"{max_dice:.4f}",
                    f"{max_reject_rate:.0f}", max_n_remaining,
                    f"{improvement:+.4f}", f"{relative_improvement:+.2f}"
                ])
            else:
                writer.writerow([
                    metric_name, f"{baseline_dice:.4f}", "N/A", "N/A", 0, "N/A", "N/A"
                ])

    print(f"拒绝分析汇总表格已保存到: {summary_csv}")


def main():
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    print(f"二分类前景类别: {args.category}")
    ensure_dir(args.out_dir)

    # 构建模型与分析器
    model = build_model(args)

    # 为 UncertaintyAnalyzer 构造最小 args，覆盖所需字段
    args.use_text_prompt = True
    args.use_box_prompt = True
    args.use_point_prompt = False
    args.use_zoom_in = bool(args.use_zoom_in)

    analyzer = UncertaintyAnalyzer(model, args, device=f'cuda:{args.gpu}')

    # 预生成固定的TTA策略（所有CT复用相同策略）
    import random
    random.seed(42)  # 固定策略生成的随机种子
    np.random.seed(42)
    torch.manual_seed(42)

    # 使用新的TTA策略生成方法
    fixed_strategies = analyzer.tta_transforms.generate_combination_strategies(args.n_tta)

    print(f"预生成{len(fixed_strategies)}个固定TTA策略，包含MONAI变换")
    for i, strategy in enumerate(fixed_strategies):
        transform_names = [type(t).__name__ for t in strategy.transforms]
        print(f"  策略{i+1}: {', '.join(transform_names)}")

    categories = [args.category]

    ct_files = list_cases(args.ct_dir)
    print(f"发现 {len(ct_files)} 个病例")

    # 初始化全局数据收集列表（用于UCE和稀疏化曲线）
    global_uncertainties = []
    global_errors = []

    records = []  # 每例: {case, dice, frac_high, ...}

    for i, ct_name in enumerate(ct_files):
        ct_path = os.path.join(args.ct_dir, ct_name)
        gt_path = os.path.join(args.label_dir, ct_name)
        if not os.path.exists(gt_path):
            print(f"[Warn] 缺少GT: {ct_name}, 跳过")
            continue

        # 预处理
        data_item = process_ct_gt(ct_path, gt_path, categories, args.spatial_size)
        image = data_item["image"].float()           # [1,D,H,W]
        image_zoom = data_item["zoom_out_image"].float()
        gt3D = data_item["label"]                    # [1,D,H,W]
        gt3D_zoom = data_item["zoom_out_label"]

        print(f"\n[{i+1}/{len(ct_files)}] {ct_name} | shape: {tuple(image.shape)}")

        # 基线预测（无TTA）
        baseline_prob, baseline_dice = analyzer.baseline_prediction(
            image.unsqueeze(0), image_zoom.unsqueeze(0),
            gt3D.unsqueeze(0), gt3D_zoom.unsqueeze(0),
            categories
        )
        if baseline_prob is None:
            print("基线预测失败，跳过")
            continue

        # TTA 获取不确定度和平均预测：使用固定的强度变换策略与固定随机参数
        tta_results = analyzer.predict_with_tta(
            image.unsqueeze(0), image_zoom.unsqueeze(0),
            gt3D.unsqueeze(0), gt3D_zoom.unsqueeze(0),
            categories, n_tta=args.n_tta, strategies=fixed_strategies, seed=123
        )
        
        # 解包TTA结果
        mean_pred, variance_unc, _, _, predictions_tensor = tta_results
           
        if mean_pred is None:
            print("TTA失败，跳过")
            continue
        
        # 检测TTA预测中的NaN/Inf并报告
        nan_count = torch.isnan(predictions_tensor).sum().item()
        inf_count = torch.isinf(predictions_tensor).sum().item()
        if nan_count > 0 or inf_count > 0:
            print(f"  警告: TTA预测包含 {nan_count} 个NaN, {inf_count} 个Inf体素")
            # 清理异常值
            predictions_tensor = torch.nan_to_num(predictions_tensor, nan=0.5, posinf=1.0, neginf=0.0)

        # 统计
        gt_label_viz = (gt3D[0] > 0.5).float()    # [D,H,W]
        pred_bin = (baseline_prob >= 0.5)
        gt_bin = (gt_label_viz > 0.5)
        union_mask = torch.logical_or(pred_bin, gt_bin)
        # 体素计数
        pred_voxels = int(pred_bin.sum().item())
        gt_voxels = int(gt_bin.sum().item())
        inter_voxels = int(torch.logical_and(pred_bin, gt_bin).sum().item())
        union_voxels = int(union_mask.sum().item())

        # 计算基于MPD的不确定度指标
        if predictions_tensor is not None:
            # 计算病例级不确定度指标（MPD）
            entropy_metrics = compute_case_entropy_uncertainty_metrics(
                None, predictions_tensor, mean_pred  # entropy_uncertainty不再使用，传None
            )

            # --- 收集体素级数据用于全局评估 (UCE & Sparsification) ---
            # 策略：仅收集前景(ROI)区域的体素，避免背景主导
            # ROI定义：预测为前景 或 真实标签为前景 的区域 (Union)
            roi_mask = torch.logical_or(pred_bin, gt_bin)
            
            if roi_mask.sum() > 0:
                # 计算错误图 (0:正确, 1:错误)
                # pred_bin 和 gt_bin 已经是 bool/0-1
                voxel_error = (pred_bin != gt_bin).float()
                
                # 提取 ROI 区域的数值
                u_roi = variance_unc[roi_mask].detach().cpu().numpy()
                e_roi = voxel_error[roi_mask].detach().cpu().numpy()
                
                # 为了节省内存，如果单个病例ROI体素过多，可以进行随机采样 (例如上限 10w)
                max_voxels = 100000
                if len(u_roi) > max_voxels:
                    indices = np.random.choice(len(u_roi), max_voxels, replace=False)
                    u_roi = u_roi[indices]
                    e_roi = e_roi[indices]
                
                global_uncertainties.append(u_roi)
                global_errors.append(e_roi)
            # ----------------------------------------------------

        else:
            # 如果没有predictions_tensor，跳过该病例
            print("警告：predictions_tensor为空，跳过该病例")
            continue
        
        total_voxels = int(mean_pred.numel())

        case_base = os.path.splitext(os.path.splitext(ct_name)[0])[0]
        foreground_voxels = entropy_metrics['foreground_voxel_count']

        # 检查预测掩模是否为空
        # 排除TTA预测掩模为空的情况
        if foreground_voxels == 0:
            print(f"[SKIP] {case_base} | TTA预测掩模为空，跳过统计 | Dice={baseline_dice:.4f} | P={pred_voxels}, G={gt_voxels}")
            continue

        record = {
            'case': case_base,
            'dice': float(baseline_dice),
            'pred_voxel_count': pred_voxels,
            'gt_voxel_count': gt_voxels,
            'intersection_voxel_count': inter_voxels,
            'union_voxel_count': union_voxels,
            'total_voxels': total_voxels,
        }
        # 添加新的不确定度指标到记录中
        record.update(entropy_metrics)
        records.append(record)

        # 打印信息（显示不确定度指标）
        mpd = entropy_metrics['mpd']
        mpd_uncertainty = entropy_metrics['mpd_uncertainty']
        
        print(f"{case_base} | Dice={baseline_dice:.4f} | MPD={mpd:.6f} | MPD_Uncertainty={mpd_uncertainty:.6f}")
        print(f"  P={pred_voxels}, G={gt_voxels}, P∩G={inter_voxels}, U={union_voxels}, Foreground={foreground_voxels}")

        # 显式清理大内存对象，防止内存累积
        del image, image_zoom, gt3D, gt3D_zoom, tta_results, mean_pred, variance_unc, predictions_tensor, entropy_metrics
        import gc
        gc.collect()



    # 统计信息
    total_cases = len(ct_files)
    valid_cases = len(records)
    skipped_cases = total_cases - valid_cases

    print(f"\n{'='*60}")
    print(f"病例处理统计:")
    print(f"  总病例数: {total_cases}")
    print(f"  有效病例数: {valid_cases} (预测掩模非空)")
    print(f"  跳过病例数: {skipped_cases} (预测掩模为空)")
    print(f"  有效率: {valid_cases/total_cases*100:.1f}%")

    # --- 新增：绘制全局 UCE 和 稀疏化曲线 ---
    if args.plot_global_ue and global_uncertainties:
        print(f"\n{'='*60}")
        print("正在计算全局 UCE 和 稀疏化曲线 (基于 ROI 体素)...")
        
        try:
            # 合并所有病例的数据
            all_unc_flat = np.concatenate(global_uncertainties)
            all_err_flat = np.concatenate(global_errors)
            
            print(f"  总计分析体素数量: {len(all_unc_flat)}")
            
            # 调用工具函数绘图
            # 注意：evaluate_uncertainty 内部期望的是 prediction 和 ground_truth 来计算 error，
            # 但我们已经有了 error，所以这里我们需要稍微调整调用方式，
            # 或者直接调用 compute_bins 和 compute_sparsification_curve 并在这里画图。
            # 为了方便，我们直接修改 evaluate_uncertainty 的调用方式不太合适，因为它内部重新计算了 error。
            # 我们可以构造假的 pred/gt 传进去，或者更直接地：直接调用底层的绘图逻辑。
            # 鉴于 evaluate_uncertainty 接口设计是 (pred, gt, unc)，我们这里直接调用它内部的逻辑更灵活。
            
            # 使用 evaluate_uncertainty 的逻辑，但跳过内部的 error 计算
            # 我们直接修改 evaluate_uncertainty 接口可能影响其他代码，
            # 所以这里我们手动调用 compute_bins 和 compute_sparsification_curve
            from uncertainty_eval_utils import compute_bins, compute_sparsification_curve, auc
            
            # 1. UCE Data
            bin_unc, bin_err = compute_bins(all_unc_flat, all_err_flat, n_bins=15)
            
            # 2. Sparsification Data
            # 降采样用于绘图以加快速度 (例如最多用 100w 个点画曲线)
            plot_max_points = 1000000
            if len(all_unc_flat) > plot_max_points:
                idx = np.random.choice(len(all_unc_flat), plot_max_points, replace=False)
                u_plot = all_unc_flat[idx]
                e_plot = all_err_flat[idx]
            else:
                u_plot = all_unc_flat
                e_plot = all_err_flat
                
            fracs, model_acc, oracle_acc = compute_sparsification_curve(u_plot, e_plot)
            ause = auc(fracs, model_acc) - auc(fracs, oracle_acc)
            
            # 3. Plotting
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # Calibration Plot
            axes[0].plot(bin_unc, bin_err, 'o-', label='Model Calibration', color='blue')
            axes[0].set_xlabel('Predictive Variance (Uncertainty)')
            axes[0].set_ylabel('Empirical Error Rate')
            axes[0].set_title('Global Uncertainty Calibration (ROI Only)')
            axes[0].grid(True, linestyle='--', alpha=0.6)
            z = np.polyfit(bin_unc, bin_err, 1)
            p = np.poly1d(z)
            axes[0].plot(bin_unc, p(bin_unc), "r--", alpha=0.5, label=f'Trend (slope={z[0]:.2f})')
            axes[0].legend()
            
            # Sparsification Plot
            axes[1].plot(fracs, model_acc, label='Model Uncertainty', color='blue', linewidth=2)
            axes[1].plot(fracs, oracle_acc, label='Oracle (Optimal)', color='green', linestyle='--', linewidth=2)
            axes[1].axhline(y=model_acc[0], color='gray', linestyle=':', label='Random')
            axes[1].set_xlabel('Fraction of Voxels Removed')
            axes[1].set_ylabel('Accuracy of Remaining Voxels')
            axes[1].set_title(f'Global Sparsification Plot (AUSE = {ause:.4f})')
            axes[1].legend()
            axes[1].grid(True, linestyle='--', alpha=0.6)
            
            plt.tight_layout()
            save_path = os.path.join(args.out_dir, "global_uncertainty_evaluation.png")
            plt.savefig(save_path, dpi=300)
            plt.close()
            print(f"  全局评估图表已保存: {save_path}")
            print(f"  Global AUSE: {ause:.4f}")
            
        except Exception as e:
            print(f"  [Error] 绘制全局评估图表失败: {e}")
            import traceback
            traceback.print_exc()
    # ----------------------------------------

    # 保存CSV/JSON
    import csv
    csv_path = os.path.normpath(os.path.join(args.out_dir, 'uncertainty_metrics_vs_dice.csv'))
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        # 从 records 自动推导字段
        if records:
            fieldnames = list(records[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(r)
    json_path = os.path.normpath(os.path.join(args.out_dir, 'uncertainty_metrics_vs_dice.json'))
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {valid_cases} valid records to:\n  {csv_path}\n  {json_path}")

    # 进行病例排序提取和相关性分析
    if records:
        # 构建不确定度指标列表
        uncertainty_metrics = ['mpd_uncertainty']

        print(f"\n{'='*60}")
        print("开始提取所有病例按不确定度排序...")
        extract_all_cases_sorted_by_uncertainty(records, uncertainty_metrics, args.out_dir)

        print(f"\n{'='*60}")
        print("开始进行不确定度与Dice的相关性分析...")
        uncertainty_correlation_analysis(records, uncertainty_metrics, args.out_dir)

        print(f"\n{'='*60}")
        print(f"开始进行拒绝分析（基于{valid_cases}个有效病例）...")
        rejection_analysis(records, uncertainty_metrics, args.out_dir)
    else:
        print("无有效病例记录，跳过拒绝分析。")


if __name__ == "__main__":
    main()
