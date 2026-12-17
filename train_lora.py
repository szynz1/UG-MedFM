import argparse
import os
import shutil
from datetime import datetime

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from network.lora_layers import (
    count_trainable_parameters,
    get_lora_state_dict,
    inject_lora,
    load_lora_state_dict,
    mark_only_lora_as_trainable,
)


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("true", "1", "yes", "y"):
        return True
    if lowered in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_int_tuple(value):
    if isinstance(value, tuple):
        return value
    items = value.replace("(", "").replace(")", "").split(",")
    parsed = tuple(int(item.strip()) for item in items if item.strip())
    if len(parsed) != 3:
        raise argparse.ArgumentTypeError(f"Expected 3 comma-separated integers, got {value}")
    return parsed


def parse_lora_targets(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def set_parse():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for SegVol")
    parser.add_argument("--pretrain", type=str, default="")
    parser.add_argument("--resume", type=str, default="", help="Base SegVol checkpoint")
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--dataset_codes", type=str, default="0002")

    parser.add_argument("--test_mode", default=False, type=str2bool)
    parser.add_argument("-infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
    parser.add_argument("-spatial_size", default=(32, 256, 256), type=parse_int_tuple)
    parser.add_argument("-patch_size", default=(4, 16, 16), type=parse_int_tuple)
    parser.add_argument("-work_dir", type=str, default="./work_dir")
    parser.add_argument("--clip_ckpt", type=str, default="./config/clip")
    parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
    parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
    parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
    parser.add_argument("-num_workers", type=int, default=4)

    parser.add_argument("--dist", dest="dist", type=str2bool, default=True, help="distributed training or not")
    parser.add_argument("--node_rank", type=int, default=0, help="Node rank")
    parser.add_argument("--init_method", type=str, default="env://")
    parser.add_argument("--bucket_cap_mb", type=int, default=25)

    parser.add_argument("-lr", type=float, default=1e-4)
    parser.add_argument("-weight_decay", type=float, default=1e-4)
    parser.add_argument("-warmup_epoch", type=int, default=0)
    parser.add_argument("-num_epochs", type=int, default=100)
    parser.add_argument("-batch_size", type=int, default=2)
    parser.add_argument("--use_pseudo_label", default=False, type=str2bool)
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="maximum gradient norm for clipping")
    parser.add_argument("--accumulation_steps", default=8, type=int, help="gradient accumulation steps")

    parser.add_argument("--use_weighted_sampling", action="store_true", help="Enable weighted sampling")
    parser.add_argument("--num_real_samples", type=int, default=10)
    parser.add_argument("--real_sample_ratio", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_dynamic_sampling", action="store_true")
    parser.add_argument("--initial_real_ratio", type=float, default=1.0)
    parser.add_argument("--final_real_ratio", type=float, default=0.5)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_targets",
        type=parse_lora_targets,
        default=parse_lora_targets("image_encoder,mask_decoder.transformer"),
    )
    parser.add_argument("--lora_resume", type=str, default="", help="Existing LoRA adapter checkpoint")
    parser.add_argument("--save_full_model", action="store_true")
    parser.add_argument("--train_bias", action="store_true")

    args = parser.parse_args()
    if isinstance(args.dataset_codes, str):
        args.dataset_codes = [item.strip() for item in args.dataset_codes.split(",") if item.strip()]
    return args


def strip_module_prefix(state_dict):
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_base_checkpoint(model, checkpoint_path, map_location):
    if not checkpoint_path:
        print("No --resume checkpoint provided; training LoRA on randomly initialized base model.")
        return
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Base checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = strip_module_prefix(state_dict)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"=> loaded base checkpoint: {checkpoint_path}")
    if missing_keys:
        print(f"=> base checkpoint missing keys: {len(missing_keys)}")
    if unexpected_keys:
        print(f"=> base checkpoint unexpected keys: {len(unexpected_keys)}")


def load_lora_checkpoint(model, checkpoint_path, map_location, strict=False):
    if not checkpoint_path:
        return 0
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint.get("lora_state_dict", checkpoint)
    missing_keys, unexpected_keys = load_lora_state_dict(model, state_dict, strict=strict)
    print(f"=> loaded LoRA adapter: {checkpoint_path}")
    if missing_keys:
        print(f"=> LoRA missing keys: {len(missing_keys)}")
    if unexpected_keys:
        print(f"=> LoRA unexpected keys: {len(unexpected_keys)}")
    return int(checkpoint.get("epoch", -1)) + 1 if isinstance(checkpoint, dict) else 0


def load_lora_training_state(optimizer, scheduler, checkpoint_path, map_location):
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict):
        return
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("=> restored LoRA optimizer state")
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
        print("=> restored LoRA scheduler state")


def get_trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]


def serializable_args(args):
    allowed_types = (str, int, float, bool, type(None), list, tuple, dict)
    return {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, allowed_types)
    }


def train_epoch(args, segvol_model, train_dataloader, optimizer, scheduler, epoch, rank, gpu, iter_num):
    epoch_loss = 0
    epoch_sl_loss = 0
    epoch_ssl_loss = 0
    accumulation_steps = args.accumulation_steps
    trainable_params = get_trainable_parameters(segvol_model)

    epoch_iterator = tqdm(train_dataloader, desc=f"[RANK {rank}: GPU {gpu}]", dynamic_ncols=True)
    if args.dist:
        train_dataloader.sampler.set_epoch(epoch)
        torch.distributed.barrier()

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(epoch_iterator):
        image, gt3D = batch["image"].cuda(), batch["post_label"].cuda()
        pseudo_seg_cleaned = None
        if args.use_pseudo_label:
            if "pseudo_seg_cleaned" not in batch:
                raise KeyError(
                    "pseudo_seg_cleaned is missing from the batch. "
                    "Run script/build_pseudo_mask.sh first or set --use_pseudo_label False."
                )
            pseudo_seg_cleaned = batch["pseudo_seg_cleaned"].cuda()
        organ_name_list = batch["organ_name_list"]

        loss_step_avg = 0
        sl_loss_step_avg = 0
        ssl_loss_step_avg = 0
        valid_cls_count = 0

        for cls_idx in range(len(organ_name_list)):
            organs_cls = organ_name_list[cls_idx]
            labels_cls = gt3D[:, cls_idx]

            if torch.sum(labels_cls) == 0:
                print(f"[RANK {rank}: GPU {gpu}] ITER-{iter_num} --- No object, skip iter")
                continue

            model_output = segvol_model(
                image,
                organs=None,
                boxes=None,
                points=None,
                train_organs=organs_cls,
                train_labels=labels_cls,
                pseudo_seg_cleaned=pseudo_seg_cleaned,
                use_pseudo_label=args.use_pseudo_label,
            )
            if args.use_pseudo_label:
                sl_loss, ssl_loss = model_output
            else:
                sl_loss = model_output
                ssl_loss = torch.zeros((), device=sl_loss.device, dtype=sl_loss.dtype)

            loss = sl_loss
            sl_loss_step_avg += sl_loss.item()

            if args.use_pseudo_label:
                loss = loss + 0.1 * ssl_loss
                ssl_loss_step_avg += ssl_loss.item()

            loss_step_avg += loss.item()
            valid_cls_count += 1

            loss = loss / accumulation_steps
            loss.backward()

            print(
                f"[RANK {rank}: GPU {gpu}] ITER-{iter_num} --- "
                f"loss {loss.item() * accumulation_steps}, sl_loss {sl_loss.item()}, ssl_loss {ssl_loss.item()}"
            )
            iter_num += 1

        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            torch.cuda.empty_cache()

        if valid_cls_count == 0:
            continue

        loss_step_avg /= valid_cls_count
        sl_loss_step_avg /= valid_cls_count
        ssl_loss_step_avg /= valid_cls_count
        print(
            f"[RANK {rank}: GPU {gpu}] AVG loss {loss_step_avg}, "
            f"sl_loss {sl_loss_step_avg}, ssl_loss {ssl_loss_step_avg}"
        )
        if rank == 0:
            args.writer.add_scalar("train_iter/loss", loss_step_avg, iter_num)
            args.writer.add_scalar("train_iter/sl_loss", sl_loss_step_avg, iter_num)
            args.writer.add_scalar("train_iter/ssl_loss", ssl_loss_step_avg, iter_num)

        epoch_loss += loss_step_avg
        epoch_sl_loss += sl_loss_step_avg
        if args.use_pseudo_label:
            epoch_ssl_loss += ssl_loss_step_avg

    if len(train_dataloader) % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.empty_cache()

    scheduler.step()
    epoch_loss /= len(train_dataloader) + 1e-12
    epoch_ssl_loss /= len(train_dataloader) + 1e-12
    epoch_sl_loss /= len(train_dataloader) + 1e-12
    print(
        f"{args.model_save_path} ==> [RANK {rank}: GPU {gpu}] "
        f"epoch_loss: {epoch_loss}, ssl_loss: {epoch_ssl_loss}"
    )
    if rank == 0:
        args.writer.add_scalar("train/loss", epoch_loss, epoch)
        args.writer.add_scalar("train/sl_loss", epoch_sl_loss, epoch)
        args.writer.add_scalar("train/ssl_loss", epoch_ssl_loss, epoch)
        args.writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)
        args.writer.add_scalar("train/lora_lr", scheduler.get_last_lr()[0], epoch)

        if hasattr(train_dataloader.sampler, "current_real_ratio"):
            args.writer.add_scalar("train/real_sample_ratio", train_dataloader.sampler.current_real_ratio, epoch)
    return epoch_loss, iter_num


def save_lora_checkpoint(args, model, optimizer, scheduler, epoch, filename):
    unwrapped_model = model.module if hasattr(model, "module") else model
    checkpoint = {
        "lora_state_dict": get_lora_state_dict(unwrapped_model),
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_substrings": args.lora_targets,
            "train_bias": args.train_bias,
        },
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "args": serializable_args(args),
    }
    torch.save(checkpoint, os.path.join(args.model_save_path, filename))


def save_full_checkpoint(args, model, optimizer, scheduler, epoch, filename):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "scheduler": scheduler.state_dict(),
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_substrings": args.lora_targets,
            "train_bias": args.train_bias,
        },
    }
    torch.save(checkpoint, os.path.join(args.model_save_path, filename))


def main_worker(gpu, ngpus_per_node, args):
    from data_utils import get_loader
    from network.model import SegVol
    from segment_anything_volumetric import sam_model_registry
    from tensorboardX import SummaryWriter
    from utils.lr_scheduler import LinearWarmupCosineAnnealingLR

    node_rank = int(args.node_rank)
    rank = node_rank * ngpus_per_node + gpu
    world_size = ngpus_per_node
    print(f"[Rank {rank}]: Use GPU: {gpu} for LoRA training")
    is_main_host = rank == 0

    if is_main_host:
        os.makedirs(args.model_save_path, exist_ok=True)
        shutil.copyfile(__file__, os.path.join(args.model_save_path, args.run_id + "_" + os.path.basename(__file__)))

    torch.cuda.set_device(gpu)
    torch.distributed.init_process_group(
        backend="nccl",
        init_method=args.init_method,
        rank=rank,
        world_size=world_size,
    )
    print("init_process_group finished")

    sam_model = sam_model_registry["vit"](args=args, checkpoint=None)
    segvol_model = SegVol(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
        clip_ckpt=args.clip_ckpt,
        roi_size=args.spatial_size,
        patch_size=args.patch_size,
        test_mode=args.test_mode,
    )

    loc = f"cuda:{gpu}"
    load_base_checkpoint(segvol_model, args.resume, map_location=loc)

    replaced_names = inject_lora(
        segvol_model,
        target_substrings=args.lora_targets,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    mark_only_lora_as_trainable(segvol_model, train_bias=args.train_bias)
    lora_start_epoch = load_lora_checkpoint(segvol_model, args.lora_resume, map_location=loc, strict=False)

    total_params, trainable_params, trainable_ratio = count_trainable_parameters(segvol_model)
    if rank == 0:
        print(f"LoRA replaced {len(replaced_names)} nn.Linear modules")
        print("First LoRA modules:")
        for module_name in replaced_names[:20]:
            print(f"  - {module_name}")
        print(f"Total params: {total_params}")
        print(f"Trainable params: {trainable_params}")
        print(f"Trainable ratio: {trainable_ratio:.6%}")

    segvol_model = segvol_model.cuda()
    segvol_model = torch.nn.parallel.DistributedDataParallel(
        segvol_model,
        device_ids=[gpu],
        output_device=gpu,
        gradient_as_bucket_view=True,
        find_unused_parameters=True,
        bucket_cap_mb=args.bucket_cap_mb,
    )

    optimizer_params = get_trainable_parameters(segvol_model)
    if not optimizer_params:
        raise RuntimeError("No trainable parameters found after LoRA injection")
    optimizer = torch.optim.AdamW(optimizer_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=args.warmup_epoch, max_epochs=args.num_epochs)
    load_lora_training_state(optimizer, scheduler, args.lora_resume, map_location=loc)

    train_dataloader = get_loader(args)
    start_epoch = lora_start_epoch if args.lora_resume else 0
    iter_num = 0

    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir="./tb_log/" + args.run_id)
        args.writer = writer
        args.writer.add_scalar("train/trainable_params", trainable_params, 0)
        args.writer.add_scalar("train/trainable_ratio", trainable_ratio, 0)
        print("Writing Tensorboard logs to ", "./tb_log/" + args.run_id)

    torch.distributed.barrier()

    try:
        for epoch in range(start_epoch, args.num_epochs):
            with segvol_model.join():
                epoch_loss, iter_num = train_epoch(
                    args, segvol_model, train_dataloader, optimizer, scheduler, epoch, rank, gpu, iter_num
                )

            print(f"Time: {datetime.now().strftime('%Y%m%d-%H%M')}, Epoch: {epoch}, Loss: {epoch_loss}")
            if is_main_host and (epoch + 1) % 10 == 0:
                save_lora_checkpoint(args, segvol_model, optimizer, scheduler, epoch, f"lora_adapter_e{epoch + 1}.pth")
                if args.save_full_model:
                    save_full_checkpoint(
                        args, segvol_model, optimizer, scheduler, epoch, f"segvol_lora_full_e{epoch + 1}.pth"
                    )
            torch.distributed.barrier()

        if is_main_host:
            final_epoch = max(start_epoch, args.num_epochs - 1)
            save_lora_checkpoint(args, segvol_model, optimizer, scheduler, final_epoch, "lora_adapter_final.pth")
    finally:
        if rank == 0 and writer is not None:
            print("Closing TensorBoard writer...")
            writer.close()
            del writer
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def main():
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    args = set_parse()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.run_id = datetime.now().strftime("%Y%m%d-%H%M-lora")
    args.model_save_path = os.path.join(args.work_dir, args.run_id)
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "12222")

    if args.use_pseudo_label:
        print("----- use pseudo_label -----")
    print(f"LoRA targets: {args.lora_targets}")
    ngpus_per_node = torch.cuda.device_count()
    if ngpus_per_node <= 0:
        raise RuntimeError("No CUDA devices found. This training script requires CUDA.")
    print(f"Spawning processes, ngpus_per_node={ngpus_per_node}")
    print(f"=====> project save at {args.model_save_path}")
    mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))


if __name__ == "__main__":
    main()
