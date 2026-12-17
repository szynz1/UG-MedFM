import math
import os
import numpy as np
import torch
from monai import data, transforms
import itertools
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Dataset, ConcatDataset
import os
import ast
from scipy import sparse
import random
from scipy.ndimage import binary_opening, binary_closing
from scipy.ndimage import label as label_structure
from scipy.ndimage import sum as sum_structure
import json

class UnionDataset(Dataset):
    def __init__(self, concat_dataset, datasets):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.offsets = torch.cumsum(torch.tensor([0] + self.lengths), dim=0)
        self.concat_dataset = concat_dataset
        
    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, idx):
        return self.concat_dataset[idx]

class UniversalDataset(Dataset):
    def __init__(self, data, transform, test_mode, organ_list):
        self.data = data
        self.transform = transform
        # one pos point is base set
        self.num_positive_extra_max = 10
        self.num_negative_extra_max = 10
        self.test_mode = test_mode
        self.bbox_shift = 10 if test_mode else 0
        print(organ_list)
        organ_list.remove('background')
        self.target_list = organ_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # get path
        item_dict = self.data[idx]
        ct_path, gt_path = item_dict['image'], item_dict['label']
        pseudo_seg_path = ct_path.replace('image.npy', 'pseudo_mask.npy')
        gt_shape = ast.literal_eval(gt_path.split('.')[-2].split('_')[-1])

        # load data
        ct_array = np.load(ct_path)[0]
        allmatrix_sp= sparse.load_npz(gt_path)
        gt_array = allmatrix_sp.toarray().reshape(gt_shape)

        # transform
        if self.test_mode:
            item_ori = {
                'image': ct_array,
                'label': gt_array,
                }
        else:
            pseudo_seg_array = np.load(pseudo_seg_path).squeeze()
            rebuild_transform = transforms.Compose(
                    [transforms.AddChannel(),
                     transforms.Resize(spatial_size=ct_array.shape),])
            pseudo_seg_array = rebuild_transform(pseudo_seg_array)
            item_ori = {
                'image': ct_array,
                'label': gt_array,
                'pseudo_seg': pseudo_seg_array,
                }
        if self.transform is not None:
            item = self.transform(item_ori)

        if type(item) == list:
            assert len(item) == 1
            item = item[0]
        
        assert type(item) != list
        item['organ_name_list'] = self.target_list
        item['post_label'] = item['label']
        item['pseudo_seg_cleaned'] = self.cleanse_pseudo_label(item['pseudo_seg'])
        post_item = self.std_keys(item)
        return post_item
    
    def std_keys(self, post_item):
        keys_to_remain = ['image', 'post_label', 'organ_name_list', 'pseudo_seg_cleaned']
        keys_to_remove = post_item.keys() - keys_to_remain
        for key in keys_to_remove:
            del post_item[key]
        return post_item

    def cleanse_pseudo_label(self, pseudo_seg):
        total_voxels = pseudo_seg.numel()
        threshold = total_voxels * 0.001
        unique_values = torch.unique(pseudo_seg)

        for value in unique_values:
            voxel_count = (pseudo_seg == value).sum()
            if voxel_count < threshold:
                pseudo_seg[pseudo_seg == value] = -1

        for label in torch.unique(pseudo_seg):
            if label == -1:
                continue

            binary_mask = pseudo_seg == label
            open = binary_opening(binary_mask.squeeze())
            close = binary_closing(open)
            processed_mask = torch.tensor(close)

            labeled_mask, num_labels = label_structure(processed_mask)
            label_sizes = sum_structure(processed_mask, labeled_mask, range(num_labels + 1))
            small_labels = np.where(label_sizes < threshold)[0]
            for label_del in small_labels:
                processed_mask[labeled_mask == label_del] = False

            pseudo_seg[binary_mask] = -1
            pseudo_seg[processed_mask.unsqueeze(0)] = label

        return pseudo_seg

class BatchedDistributedSampler(DistributedSampler):
    def __init__(self, dataset, shuffle, batch_size, num_replicas=None, rank=None):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.batch_size = batch_size

    def __iter__(self):
        print('run BatchedDistributedSampler iter')
        indices = list(range(len(self.dataset)))
        # indices += indices[:(self.total_size - len(indices))]
        # assert len(indices) == self.total_size

        indices = [indices[i:i + l] for i, l in zip(self.dataset.offsets[:-1], self.dataset.lengths)]

        if self.shuffle:
            for idx, subset_indices in enumerate(indices):
                random.shuffle(indices[idx])

        # drop subset last
        for idx, subset_indices in enumerate(indices):
            r = len(subset_indices) % self.batch_size
            if r > 0:
                indices[idx] = indices[idx][:-r]
        indices = list(itertools.chain(*indices))
        indices = [indices[i:i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            random.shuffle(indices)
        
        batch_num = len(indices)
        replicas_size = batch_num // self.num_replicas
        start = self.rank * replicas_size
        end = start + replicas_size if self.rank != self.num_replicas - 1 else batch_num
        batched_indices = list(itertools.chain(*(indices[start:end])))
        ##
        indices = list(itertools.chain(*indices))
        self.total_size = len(indices)
        self.num_samples = self.total_size // self.num_replicas
        ##
        return iter(batched_indices)


class WeightedBatchedDistributedSampler(DistributedSampler):
    """
    支持加权采样的分布式Sampler
    用于处理真实样本和伪标签样本的不平衡问题
    
    Args:
        dataset: 数据集对象
        batch_size: batch大小
        num_real_samples: 真实标注样本数量(位于数据集前面)
        real_sample_ratio: 真实样本在batch中的目标占比 (0-1之间)
        shuffle: 是否打乱batch顺序
        num_replicas: 分布式训练的进程数
        rank: 当前进程的rank
        seed: 随机种子
    """
    def __init__(
        self, 
        dataset, 
        batch_size,
        num_real_samples,
        real_sample_ratio=0.6,
        shuffle=True,
        num_replicas=None, 
        rank=None,
        seed=0
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.batch_size = batch_size
        self.num_real_samples = num_real_samples
        self.real_sample_ratio = real_sample_ratio
        self.seed = seed
        
        # 计算总样本数
        self.dataset_size = len(self.dataset)
        self.num_pseudo_samples = self.dataset_size - self.num_real_samples
        
        # 计算采样权重
        self.weights = self._compute_weights()
        
        # 计算每个epoch的采样数量(保持与原数据集大小一致)
        self.num_samples_per_epoch = self.dataset_size
        
        # 计算每个rank的样本数
        self.num_samples = int(math.ceil(self.num_samples_per_epoch * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        
        print(f'WeightedBatchedDistributedSampler initialized:')
        print(f'  - Total samples: {self.dataset_size}')
        print(f'  - Real samples: {self.num_real_samples} (indices 0-{self.num_real_samples-1})')
        print(f'  - Pseudo samples: {self.num_pseudo_samples} (indices {self.num_real_samples}-{self.dataset_size-1})')
        print(f'  - Real sample ratio: {self.real_sample_ratio}')
        print(f'  - Real sample weight: {self.weights[0]:.6f}')
        print(f'  - Pseudo sample weight: {self.weights[self.num_real_samples]:.6f}')
        print(f'  - Weight ratio (real/pseudo): {self.weights[0]/self.weights[self.num_real_samples]:.2f}x')
    
    def _compute_weights(self):
        """
        计算每个样本的采样权重
        
        真实样本权重: real_sample_ratio / num_real_samples
        伪标签样本权重: (1 - real_sample_ratio) / num_pseudo_samples
        """
        weights = torch.zeros(self.dataset_size, dtype=torch.float)
        
        # 真实样本权重
        real_weight = self.real_sample_ratio / self.num_real_samples
        weights[:self.num_real_samples] = real_weight
        
        # 伪标签样本权重
        pseudo_weight = (1.0 - self.real_sample_ratio) / self.num_pseudo_samples
        weights[self.num_real_samples:] = pseudo_weight
        
        return weights
    
    def __iter__(self):
        print('run WeightedBatchedDistributedSampler iter')
        
        # 设置随机种子,保证可复现性
        if self.shuffle:
            # 每个epoch使用不同的种子
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
        else:
            g = None
        
        # 使用加权随机采样(有放回采样)
        # 这样真实样本可以被多次采样,达到目标比例
        indices = torch.multinomial(
            self.weights, 
            num_samples=self.num_samples_per_epoch,
            replacement=True,  # 允许重复采样
            generator=g
        ).tolist()
        
        # 统计采样结果(用于验证)
        real_count = sum(1 for idx in indices if idx < self.num_real_samples)
        real_ratio = real_count / len(indices)
        print(f'  - Sampled {len(indices)} samples: {real_count} real ({real_ratio:.2%}), '
              f'{len(indices)-real_count} pseudo ({1-real_ratio:.2%})')
        
        # 将索引组织成batch
        # 先按batch_size分组
        batches = [indices[i:i + self.batch_size] 
                   for i in range(0, len(indices), self.batch_size)]
        
        # 丢弃最后一个不完整的batch(如果有)
        if len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        
        # 如果需要shuffle,打乱batch顺序
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(batches)
        
        # 分布式训练:将batches分配给各个rank
        batch_num = len(batches)
        batches_per_rank = batch_num // self.num_replicas
        start = self.rank * batches_per_rank
        end = start + batches_per_rank if self.rank != self.num_replicas - 1 else batch_num
        
        # 获取当前rank的batches
        rank_batches = batches[start:end]
        
        # 展平成索引列表
        batched_indices = list(itertools.chain(*rank_batches))
        
        # 更新统计信息
        self.total_size = len(indices)
        self.num_samples = len(batched_indices)
        
        print(f'  - Rank {self.rank}: {len(rank_batches)} batches, {len(batched_indices)} samples')
        
        return iter(batched_indices)
    
    def __len__(self):
        return self.num_samples
    
    def set_epoch(self, epoch):
        """
        设置epoch,用于改变每个epoch的随机采样结果
        """
        self.epoch = epoch


class DynamicWeightedBatchedDistributedSampler(DistributedSampler):
    """
    支持动态调整采样概率的分布式Sampler
    结合预热阶段和线性衰减策略
    
    训练分为两个阶段:
    1. 预热阶段 (Warm-up Phase): 只使用真实标注样本 (P(real) = 1.0)
    2. 动态混合阶段 (Dynamic Mixing Phase): 真实样本采样概率从1.0线性衰减到final_ratio
    
    Args:
        dataset: 数据集对象
        batch_size: batch大小
        num_real_samples: 真实标注样本数量(位于数据集前面)
        initial_real_ratio: 初始真实样本采样概率 (默认1.0，即预热阶段只用真实样本)
        final_real_ratio: 最终真实样本采样概率 (默认0.5，即最终真伪样本各占50%)
        warmup_epochs: 预热阶段的epoch数 (默认5)
        total_epochs: 总训练epoch数
        shuffle: 是否打乱batch顺序
        num_replicas: 分布式训练的进程数
        rank: 当前进程的rank
        seed: 随机种子
    """
    def __init__(
        self, 
        dataset, 
        batch_size,
        num_real_samples,
        initial_real_ratio=1.0,
        final_real_ratio=0.5,
        warmup_epochs=5,
        total_epochs=30,
        shuffle=True,
        num_replicas=None, 
        rank=None,
        seed=0
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.batch_size = batch_size
        self.num_real_samples = num_real_samples
        self.initial_real_ratio = initial_real_ratio
        self.final_real_ratio = final_real_ratio
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.seed = seed
        
        # 计算总样本数
        self.dataset_size = len(self.dataset)
        self.num_pseudo_samples = self.dataset_size - self.num_real_samples
        
        # 当前的真实样本采样概率 (初始为1.0)
        self.current_real_ratio = initial_real_ratio
        
        # 计算采样权重 (会在每个epoch动态更新)
        self.weights = self._compute_weights(self.current_real_ratio)
        
        # 计算每个epoch的采样数量(保持与原数据集大小一致)
        self.num_samples_per_epoch = self.dataset_size
        
        # 计算每个rank的样本数
        self.num_samples = int(math.ceil(self.num_samples_per_epoch * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        
        print(f'\n{"="*80}')
        print(f'DynamicWeightedBatchedDistributedSampler initialized:')
        print(f'{"="*80}')
        print(f'Dataset Configuration:')
        print(f'  - Total samples: {self.dataset_size}')
        print(f'  - Real samples: {self.num_real_samples} (indices 0-{self.num_real_samples-1})')
        print(f'  - Pseudo samples: {self.num_pseudo_samples} (indices {self.num_real_samples}-{self.dataset_size-1})')
        print(f'\nSampling Strategy:')
        print(f'  - Phase 1 (Warm-up): Epochs 0-{warmup_epochs-1}')
        print(f'    * Real sample ratio: {initial_real_ratio:.1%} (fixed)')
        print(f'  - Phase 2 (Dynamic Mixing): Epochs {warmup_epochs}-{total_epochs-1}')
        print(f'    * Real sample ratio: {initial_real_ratio:.1%} → {final_real_ratio:.1%} (linear decay)')
        print(f'{"="*80}\n')
    
    def _compute_weights(self, real_ratio):
        """
        根据当前的真实样本采样概率计算采样权重
        
        Args:
            real_ratio: 真实样本的目标采样概率
        
        Returns:
            weights: 每个样本的采样权重
        """
        weights = torch.zeros(self.dataset_size, dtype=torch.float)
        
        # 真实样本权重
        real_weight = real_ratio / self.num_real_samples
        weights[:self.num_real_samples] = real_weight
        
        # 伪标签样本权重
        pseudo_weight = (1.0 - real_ratio) / self.num_pseudo_samples if self.num_pseudo_samples > 0 else 0.0
        weights[self.num_real_samples:] = pseudo_weight
        
        return weights
    
    def _update_sampling_ratio(self, epoch):
        """
        根据当前epoch更新真实样本的采样概率
        
        策略:
        - Epoch 0 ~ warmup_epochs-1: 预热阶段，P(real) = initial_real_ratio (通常为1.0)
        - Epoch warmup_epochs ~ total_epochs-1: 动态混合阶段，P(real)线性衰减
        
        线性衰减公式:
        P(real) = initial_real_ratio - (initial_real_ratio - final_real_ratio) * progress
        其中 progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        """
        if epoch < self.warmup_epochs:
            # 预热阶段: 使用初始比例 (通常为1.0，即只用真实样本)
            self.current_real_ratio = self.initial_real_ratio
            phase = "Warm-up"
        else:
            # 动态混合阶段: 线性衰减
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            progress = min(progress, 1.0)  # 确保不超过1.0
            self.current_real_ratio = self.initial_real_ratio - (self.initial_real_ratio - self.final_real_ratio) * progress
            phase = "Dynamic Mixing"
        
        # 更新采样权重
        self.weights = self._compute_weights(self.current_real_ratio)
        
        # 打印当前采样策略
        print(f'\n--- Epoch {epoch} [{phase}] ---')
        print(f'Real sample ratio: {self.current_real_ratio:.4f} ({self.current_real_ratio:.2%})')
        print(f'Real sample weight: {self.weights[0]:.6f}')
        if self.num_pseudo_samples > 0:
            print(f'Pseudo sample weight: {self.weights[self.num_real_samples]:.6f}')
            print(f'Weight ratio (real/pseudo): {self.weights[0]/self.weights[self.num_real_samples]:.2f}x')
    
    def __iter__(self):
        print(f'Run DynamicWeightedBatchedDistributedSampler iter (Epoch {self.epoch})')
        
        # 设置随机种子,保证可复现性
        if self.shuffle:
            # 每个epoch使用不同的种子
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
        else:
            g = None
        
        # 使用加权随机采样(有放回采样)
        # 这样真实样本可以被多次采样,达到目标比例
        indices = torch.multinomial(
            self.weights, 
            num_samples=self.num_samples_per_epoch,
            replacement=True,  # 允许重复采样
            generator=g
        ).tolist()
        
        # 统计采样结果(用于验证)
        real_count = sum(1 for idx in indices if idx < self.num_real_samples)
        pseudo_count = len(indices) - real_count
        real_ratio_actual = real_count / len(indices)
        print(f'  ✓ Sampled {len(indices)} samples:')
        print(f'    - Real: {real_count} ({real_ratio_actual:.2%})')
        print(f'    - Pseudo: {pseudo_count} ({1-real_ratio_actual:.2%})')
        print(f'    - Target ratio: {self.current_real_ratio:.2%}, Actual ratio: {real_ratio_actual:.2%}')
        
        # 将索引组织成batch
        # 先按batch_size分组
        batches = [indices[i:i + self.batch_size] 
                   for i in range(0, len(indices), self.batch_size)]
        
        # 丢弃最后一个不完整的batch(如果有)
        if len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        
        # 如果需要shuffle,打乱batch顺序
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(batches)
        
        # 分布式训练:将batches分配给各个rank
        batch_num = len(batches)
        batches_per_rank = batch_num // self.num_replicas
        start = self.rank * batches_per_rank
        end = start + batches_per_rank if self.rank != self.num_replicas - 1 else batch_num
        
        # 获取当前rank的batches
        rank_batches = batches[start:end]
        
        # 展平成索引列表
        batched_indices = list(itertools.chain(*rank_batches))
        
        # 更新统计信息
        self.total_size = len(indices)
        self.num_samples = len(batched_indices)
        
        print(f'  ✓ Rank {self.rank}: {len(rank_batches)} batches, {len(batched_indices)} samples\n')
        
        return iter(batched_indices)
    
    def __len__(self):
        return self.num_samples
    
    def set_epoch(self, epoch):
        """
        设置epoch,用于:
        1. 改变每个epoch的随机采样结果
        2. 动态调整真实样本的采样概率
        """
        self.epoch = epoch
        # 根据当前epoch更新采样概率
        self._update_sampling_ratio(epoch)

def collate_fn(batch):
        images = []
        pseudo_seg_cleaned = []
        organ_name_list = None
        post_labels = []

        for sample in batch:
            images.append(sample['image'])
            pseudo_seg_cleaned.append(sample['pseudo_seg_cleaned'])
            assert organ_name_list is None or organ_name_list == sample['organ_name_list']
            organ_name_list = sample['organ_name_list']
            post_labels.append(sample['post_label'])
        return {
            'image': torch.stack(images, dim=0),
            'pseudo_seg_cleaned': torch.stack(pseudo_seg_cleaned, dim=0),
            'organ_name_list': organ_name_list,
            'post_label': torch.stack(post_labels, dim=0)
        }
        
class MinMaxNormalization(transforms.Transform):
    def __call__(self, data):
        d = dict(data)
        k = "image"
        d[k] = d[k] - d[k].min()
        d[k] = d[k] / np.clip(d[k].max(), a_min=1e-8, a_max=None)
        return d

class DimTranspose(transforms.Transform):
    def __init__(self, keys):
        self.keys = keys
    
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key] = np.swapaxes(d[key], -1, -3)
        return d
        
def build_concat_dataset(root_path, dataset_codes, transform):
    concat_dataset = []
    CombinationDataset_len = 0
    for dataset_code in dataset_codes:
        datalist_json = os.path.join(root_path, dataset_code, f'{dataset_code}.json')
        with open(datalist_json, 'r') as f:
            dataset_dict = json.load(f)
        datalist = dataset_dict['train']
        universal_ds = UniversalDataset(data=datalist, transform=transform, test_mode=False, organ_list=list(dataset_dict['labels'].values()))
        concat_dataset.append(universal_ds)
        CombinationDataset_len += len(universal_ds)
    print(f'CombinationDataset loaded, dataset size: {CombinationDataset_len}')
    return UnionDataset(ConcatDataset(concat_dataset), concat_dataset)

def get_loader(args):
    train_transform = transforms.Compose(
        [
            transforms.AddChanneld(keys=["image"]),
            DimTranspose(keys=["image", "label", "pseudo_seg"]),
            MinMaxNormalization(),
            transforms.CropForegroundd(keys=["image", "label", "pseudo_seg"], source_key="image"),
            transforms.SpatialPadd(keys=["image", "label", "pseudo_seg"], spatial_size=args.spatial_size, mode='constant'),
            transforms.OneOf(transforms=[
                transforms.Resized(keys=["image", "label", "pseudo_seg"],spatial_size=args.spatial_size),
                transforms.RandCropByPosNegLabeld(
                    keys=["image", "label", "pseudo_seg"],
                    label_key="label",
                    spatial_size=args.spatial_size,
                    pos=2,
                    neg=1,
                    num_samples=1,
                    image_key="image",
                    image_threshold=0,
                ),
                ],
                weights=[1, 1] # 原来是1和1
            ),
            transforms.RandFlipd(keys=["image", "label", "pseudo_seg"], prob=args.RandFlipd_prob, spatial_axis=0),
            transforms.RandFlipd(keys=["image", "label", "pseudo_seg"], prob=args.RandFlipd_prob, spatial_axis=1),
            transforms.RandFlipd(keys=["image", "label", "pseudo_seg"], prob=args.RandFlipd_prob, spatial_axis=2),
            transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=args.RandScaleIntensityd_prob),
            transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=args.RandShiftIntensityd_prob),
            transforms.Resized(keys=["image", "label", "pseudo_seg"],spatial_size=args.spatial_size),
            transforms.ToTensord(keys=["image", "label", "pseudo_seg"]),
        ]
    )

    print(f'----- train on combination dataset -----')
    combination_train_ds = build_concat_dataset(root_path=args.data_dir, dataset_codes=args.dataset_codes, transform=train_transform)
    
    # 选择采样策略: 动态采样 > 加权采样 > 普通采样
    use_dynamic_sampling = getattr(args, 'use_dynamic_sampling', False)
    use_weighted_sampling = getattr(args, 'use_weighted_sampling', False)
    
    if use_dynamic_sampling:
        print(f'----- Using Dynamic Weighted Sampling (with Linear Decay) -----')
        num_real_samples = getattr(args, 'num_real_samples', 10)
        initial_real_ratio = getattr(args, 'initial_real_ratio', 1.0)
        final_real_ratio = getattr(args, 'final_real_ratio', 0.5)
        warmup_epochs = getattr(args, 'warmup_epoch', 5)  # 使用已有的warmup_epoch参数
        total_epochs = getattr(args, 'num_epochs', 30)
        
        train_sampler = DynamicWeightedBatchedDistributedSampler(
            combination_train_ds,
            batch_size=args.batch_size,
            num_real_samples=num_real_samples,
            initial_real_ratio=initial_real_ratio,
            final_real_ratio=final_real_ratio,
            warmup_epochs=warmup_epochs,
            total_epochs=total_epochs,
            shuffle=True,
            seed=getattr(args, 'seed', 0)
        ) if args.dist else None
    elif use_weighted_sampling:
        print(f'----- Using Weighted Sampling -----')
        num_real_samples = getattr(args, 'num_real_samples', 10)
        real_sample_ratio = getattr(args, 'real_sample_ratio', 0.7)
        
        train_sampler = WeightedBatchedDistributedSampler(
            combination_train_ds,
            batch_size=args.batch_size,
            num_real_samples=num_real_samples,
            real_sample_ratio=real_sample_ratio,
            shuffle=True,
            seed=getattr(args, 'seed', 0)
        ) if args.dist else None
    else:
        print(f'----- Using Standard Sampling -----')
        train_sampler = BatchedDistributedSampler(
            combination_train_ds, 
            shuffle=True, 
            batch_size=args.batch_size
        ) if args.dist else None
    
    train_loader = data.DataLoader(
        combination_train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.num_workers,
        sampler=train_sampler,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
    )
    return train_loader


