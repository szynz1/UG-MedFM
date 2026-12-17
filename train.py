import os
import torch
import argparse
from datetime import datetime
from network.model import SegVol
from segment_anything_volumetric import sam_model_registry
import torch.multiprocessing as mp
import shutil
from utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from utils.loss import BCELoss, BinaryDiceLoss
from data_utils import get_loader
from tensorboardX import SummaryWriter
from tqdm import tqdm
from batch_inference import inference_single_ct
from data_process.demo_data_process import process_ct_gt
import copy

def validate(args, model, epoch, rank):
    """
    验证函数：在内部验证集上计算 Dice
    """
    # 仅在 rank 0 执行
    if rank != 0:
        return 0.0
        
    print(f"\n[Validation] Start validating at epoch {epoch}...")
    
    # 构造验证所需的 args
    val_args = copy.copy(args)
    val_args.use_zoom_in = True
    val_args.use_text_prompt = True
    val_args.use_box_prompt = True
    val_args.use_point_prompt = False
    val_args.visualize = False 
    val_args.test_mode = True
    
    # 验证集路径
    val_ct_dir = os.path.join("test", "Images")
    val_label_dir = os.path.join("test", "Labels")
    categories = ["Cervical cancer"]
    
    if not os.path.exists(val_ct_dir):
        print(f"[Validation] Directory {val_ct_dir} does not exist!")
        return 0.0
        
    ct_files = sorted([f for f in os.listdir(val_ct_dir) if f.endswith(".nii.gz")])
    if not ct_files:
        print(f"[Validation] No .nii.gz files found in {val_ct_dir}")
        return 0.0
    
    dice_scores = []
    
    # 临时切换到测试模式，以避免 SegVol.forward 中的 train_organs 检查
    original_test_mode = False
    if hasattr(model, 'module'):
        original_test_mode = model.module.test_mode
        model.module.test_mode = True
    else:
        original_test_mode = model.test_mode
        model.test_mode = True

    model.eval()
    
    # 使用 tqdm 显示进度
    for ct_file in tqdm(ct_files, desc=f"Validating Epoch {epoch}", unit="case"):
        ct_path = os.path.join(val_ct_dir, ct_file)
        gt_path = os.path.join(val_label_dir, ct_file)
        
        if not os.path.exists(gt_path):
            print(f"Label not found for {ct_file}, skip.")
            continue
            
        try:
            # 处理数据
            data_item = process_ct_gt(ct_path, gt_path, categories, val_args.spatial_size)
            
            # 推理
            with torch.no_grad():
                dice_dict, _, _ = inference_single_ct(val_args, model, data_item, categories, ct_path)
            
            for v in dice_dict.values():
                dice_scores.append(v)
                
        except Exception as e:
            print(f"[Validation] Error processing {ct_file}: {e}")
            # 打印堆栈以便调试
            # import traceback
            # traceback.print_exc()
            
    mean_dice = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0
    print(f"[Validation] Epoch {epoch} finished. Mean Dice: {mean_dice:.4f}")
    
    # 记录到 tensorboard
    if hasattr(args, 'writer') and args.writer is not None:
        args.writer.add_scalar('val/dice', mean_dice, epoch)
        
    # 恢复原始模式
    if hasattr(model, 'module'):
        model.module.test_mode = original_test_mode
    else:
        model.test_mode = original_test_mode

    model.train() # 恢复训练模式
    return mean_dice

def set_parse():
    parser = argparse.ArgumentParser()
    # %% set up parser
    parser.add_argument("--pretrain", type=str, default='')
    parser.add_argument("--resume", type=str, default='')
    parser.add_argument("--data_dir", type=str, default='')
    parser.add_argument("--dataset_codes", type=str, default='0001')  # 改为str类型
    # config
    parser.add_argument("--test_mode", default=False, type=bool)
    parser.add_argument("-infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=tuple)
    parser.add_argument('-work_dir', type=str, default='./work_dir')
    parser.add_argument("--clip_ckpt", type=str, default='./config/clip')
    parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
    parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float,
                        help="RandScaleIntensityd aug probability")
    parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float,
                        help="RandShiftIntensityd aug probability")
    parser.add_argument('-num_workers', type=int, default=4)
    # dist
    parser.add_argument('--dist', dest='dist', type=bool, default=True,
                        help='distributed training or not')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank')
    parser.add_argument('--init_method', type=str, default="env://")
    parser.add_argument('--bucket_cap_mb', type=int, default=25,
                        help='The amount of memory in Mb that DDP will accumulate before firing off gradient communication for the bucket (need to tune)')
    # key params
    parser.add_argument('-lr', type=float, default=1e-6)
    parser.add_argument('-weight_decay', type=float, default=1e-5)
    parser.add_argument('-warmup_epoch', type=int, default=5)
    parser.add_argument('-num_epochs', type=int, default=30)
    parser.add_argument('-batch_size', type=int, default=1)
    parser.add_argument("--use_pseudo_label", default=False, type=bool)
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="maximum gradient norm for clipping")
    
    # Weighted sampling parameters
    parser.add_argument('--use_weighted_sampling', action='store_true', 
                        help='Enable weighted sampling for real and pseudo-labeled samples')
    parser.add_argument('--num_real_samples', type=int, default=10,
                        help='Number of real labeled samples (located at the front of dataset)')
    parser.add_argument('--real_sample_ratio', type=float, default=0.6,
                        help='Target ratio of real samples in each batch (0.0-1.0)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for reproducibility')
    
    # Dynamic sampling parameters (优先级高于weighted sampling)
    parser.add_argument('--use_dynamic_sampling', action='store_true',
                        help='Enable dynamic sampling with linear decay strategy')
    parser.add_argument('--initial_real_ratio', type=float, default=1.0,
                        help='Initial real sample ratio in warmup phase (default: 1.0, only real samples)')
    parser.add_argument('--final_real_ratio', type=float, default=0.5,
                        help='Final real sample ratio after decay (default: 0.5, balanced real/pseudo)')
    parser.add_argument('--freeze_image_encoder', action='store_true',
                        help='Freeze Image Encoder, only train Mask Decoder and Prompt Encoder')
    
    args = parser.parse_args()

    # 在解析后转换为列表
    if isinstance(args.dataset_codes, str):
        args.dataset_codes = [args.dataset_codes]

    return args


def train_epoch(args, segvol_model, train_dataloader, optimizer, scheduler, epoch, rank, gpu, iter_num):
    epoch_loss = 0
    epoch_sl_loss = 0
    epoch_ssl_loss = 0

    epoch_iterator = tqdm(
        train_dataloader, desc=f"[RANK {rank}: GPU {gpu}]", dynamic_ncols=True
    )
    if args.dist:
        train_dataloader.sampler.set_epoch(epoch)
        torch.distributed.barrier()

    for batch in epoch_iterator:
        image, gt3D = batch["image"].cuda(), batch["post_label"].cuda()
        pseudo_seg_cleaned = batch['pseudo_seg_cleaned'].cuda()
        organ_name_list = batch['organ_name_list']

        loss_step_avg = 0
        sl_loss_step_avg = 0
        ssl_loss_step_avg = 0
        for cls_idx in range(len(organ_name_list)):
            optimizer.zero_grad()
            organs_cls = organ_name_list[cls_idx]
            labels_cls = gt3D[:, cls_idx]

            if torch.sum(labels_cls) == 0:
                print(f'[RANK {rank}: GPU {gpu}] ITER-{iter_num} --- No object, skip iter')
                continue

            sl_loss, ssl_loss = segvol_model(image, organs=None, boxes=None, points=None,
                                             train_organs=organs_cls,
                                             train_labels=labels_cls,
                                             pseudo_seg_cleaned=pseudo_seg_cleaned)

            # 无论是否使用伪标签，都先用监督损失初始化loss
            loss = sl_loss
            sl_loss_step_avg += sl_loss.item()

            # 仅在使用伪标签时添加半监督损失
            if args.use_pseudo_label:
                loss = loss + 0.1 * ssl_loss
                ssl_loss_step_avg += ssl_loss.item()

            loss_step_avg += loss.item()

            loss.backward()
            
            # 添加梯度裁剪
            torch.nn.utils.clip_grad_norm_(segvol_model.parameters(), args.max_grad_norm)
            
            optimizer.step()
            print(
                f'[RANK {rank}: GPU {gpu}] ITER-{iter_num} --- loss {loss.item()}, sl_loss, {sl_loss.item()}, ssl_loss {ssl_loss.item()}')
            iter_num += 1

        loss_step_avg /= len(organ_name_list)
        sl_loss_step_avg /= len(organ_name_list)
        ssl_loss_step_avg /= len(organ_name_list)
        print(
            f'[RANK {rank}: GPU {gpu}] AVG loss {loss_step_avg}, sl_loss, {sl_loss_step_avg}, ssl_loss {ssl_loss_step_avg}')
        if rank == 0:
            args.writer.add_scalar('train_iter/loss', loss_step_avg, iter_num)
            args.writer.add_scalar('train_iter/sl_loss', sl_loss_step_avg, iter_num)
            args.writer.add_scalar('train_iter/ssl_loss', ssl_loss_step_avg, iter_num)

        epoch_loss += loss_step_avg
        epoch_sl_loss += sl_loss_step_avg
        if args.use_pseudo_label:
            epoch_ssl_loss += ssl_loss_step_avg
    scheduler.step()
    epoch_loss /= len(train_dataloader) + 1e-12
    epoch_ssl_loss /= len(train_dataloader) + 1e-12
    epoch_sl_loss /= len(train_dataloader) + 1e-12
    print(f'{args.model_save_path} ==> [RANK {rank}: GPU {gpu}] ',
          'epoch_loss: {}, ssl_loss: {}'.format(epoch_loss, epoch_ssl_loss))
    if rank == 0:
        args.writer.add_scalar('train/loss', epoch_loss, epoch)
        args.writer.add_scalar('train/sl_loss', epoch_sl_loss, epoch)
        args.writer.add_scalar('train/ssl_loss', epoch_ssl_loss, epoch)
        args.writer.add_scalar('train/lr', scheduler.get_last_lr()[0], epoch)
        
        # 记录动态采样比例 (如果使用动态采样)
        if hasattr(train_dataloader.sampler, 'current_real_ratio'):
            args.writer.add_scalar('train/real_sample_ratio', 
                                   train_dataloader.sampler.current_real_ratio, epoch)
    return epoch_loss, iter_num


def main_worker(gpu, ngpus_per_node, args):
    node_rank = int(args.node_rank)
    rank = node_rank * ngpus_per_node + gpu
    world_size = ngpus_per_node  # args.world_size
    print(f"[Rank {rank}]: Use GPU: {gpu} for training")
    is_main_host = rank == 0
    if is_main_host:
        os.makedirs(args.model_save_path, exist_ok=True)
        shutil.copyfile(__file__, os.path.join(args.model_save_path, args.run_id + '_' + os.path.basename(__file__)))
    torch.cuda.set_device(gpu)

    torch.distributed.init_process_group(
        backend="nccl",
        init_method=args.init_method,
        rank=rank,
        world_size=world_size,
    )
    print('init_process_group finished')

    sam_model = sam_model_registry['vit'](args=args, checkpoint=None)  # checkpoint for pretrained vit
    segvol_model = SegVol(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
        clip_ckpt=args.clip_ckpt,
        roi_size=args.spatial_size,
        patch_size=args.patch_size,
        test_mode=args.test_mode,
    ).cuda()

    if hasattr(args, 'freeze_image_encoder') and args.freeze_image_encoder:
        for param in segvol_model.image_encoder.parameters():
            param.requires_grad = False
        print(f"[Rank {rank}] Image Encoder frozen, only training Mask Decoder and Prompt Encoder")

    segvol_model = torch.nn.parallel.DistributedDataParallel(
        segvol_model,
        device_ids=[gpu],
        output_device=gpu,
        gradient_as_bucket_view=True,
        find_unused_parameters=True,
        bucket_cap_mb=args.bucket_cap_mb
    )

    optimizer = torch.optim.AdamW(
        segvol_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=args.warmup_epoch, max_epochs=args.num_epochs)

    # %% train
    num_epochs = args.num_epochs
    iter_num = 0

    train_dataloader = get_loader(args)

    start_epoch = 0
    best_dice = 0.0

    if args.resume is not None:
        if os.path.isfile(args.resume):
            print(rank, "=> loading checkpoint '{}'".format(args.resume))
            loc = 'cuda:{}'.format(gpu)
            checkpoint = torch.load(args.resume, map_location=loc)
            segvol_model.load_state_dict(checkpoint['model'])
            # start_epoch = checkpoint['epoch'] # 从epoch为0开始
            # scheduler.last_epoch = start_epoch
            # print(rank, "=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
            print(rank, "=> loaded model weights from checkpoint '{}'".format(args.resume))
            print(rank, "=> starting new training phase with epoch=0, fresh scheduler")            
        torch.distributed.barrier()

    # 初始化 TensorBoard writer
    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir='./tb_log/' + args.run_id)
        args.writer = writer
        print('Writing Tensorboard logs to ', './tb_log/' + args.run_id)

    # 初始化计算：微调前，先计算一次内部验证集的初始 Dice 值
    print(f"[Rank {rank}] Performing initial validation before training...")
    torch.distributed.barrier()
    if rank == 0:
        initial_dice = validate(args, segvol_model, start_epoch - 1, rank)
        best_dice = initial_dice
        print(f"Initial Dice: {initial_dice:.4f}")
    torch.distributed.barrier()

    try:
        for epoch in range(start_epoch, num_epochs):
            with segvol_model.join():
                epoch_loss, iter_num = train_epoch(args, segvol_model, train_dataloader, optimizer, scheduler, epoch, rank,
                                                   gpu, iter_num)

            print(f'Time: {datetime.now().strftime("%Y%m%d-%H%M")}, Epoch: {epoch}, Loss: {epoch_loss}')
            # save the model checkpoint
            if is_main_host and (epoch + 1) % 10 == 0:
                checkpoint = {
                    'model': segvol_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'scheduler': scheduler.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.model_save_path, f'segvol_model_e{epoch + 1}.pth'))
            
            # 定期计算：从第 30 个 epoch 开始每 2 个 epoch 计算一次内部验证集的 Dice
            if (epoch + 1) >= 30 and (epoch + 1) % 2 == 0:
                torch.distributed.barrier()
                if rank == 0:
                    current_dice = validate(args, segvol_model, epoch, rank)
                    
                    # 保存最佳模型
                    if current_dice > best_dice:
                        best_dice = current_dice
                        best_checkpoint = {
                            'model': segvol_model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'epoch': epoch,
                            'scheduler': scheduler.state_dict(),
                            'best_dice': best_dice
                        }
                        save_path = os.path.join(args.model_save_path, 'best_model.pth')
                        torch.save(best_checkpoint, save_path)
                        print(f"New best model saved to {save_path} with Dice: {best_dice:.4f}")
                torch.distributed.barrier()
            else:
                # 如果不验证，也需要 barrier 保持同步（可选，但为了保险）
                torch.distributed.barrier()

            torch.distributed.barrier()

    finally:
        # 确保在清理分布式进程组之前正确关闭 TensorBoard
        if rank == 0 and writer is not None:
            print("Closing TensorBoard writer...")
            writer.close()
            del writer  # 显式删除writer对象，避免ResourceWarning
            # 等待一下让 TensorBoard 完全关闭
            import time
            time.sleep(2)
        
        # 同步所有进程，确保主进程完成了 TensorBoard 的关闭
        torch.distributed.barrier()
        
        # 清理分布式进程组
        torch.distributed.destroy_process_group()

def main():
    # set seeds - 使用更小的种子值避免溢出
    torch.manual_seed(42)  # 改为42，避免使用过大的种子值
    torch.cuda.empty_cache()
    args = set_parse()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.run_id = datetime.now().strftime("%Y%m%d-%H%M")
    model_save_path = os.path.join(args.work_dir, args.run_id)
    args.model_save_path = model_save_path
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '12222'
    if args.use_pseudo_label:
        print('----- use pseudo_label -----')
    ngpus_per_node = torch.cuda.device_count()
    print("Spwaning processces, ngpus_per_node={}".format(ngpus_per_node))
    print(f"=====> project save at {args.model_save_path}")
    mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))


if __name__ == "__main__":
    main()