export SEGVOL_CKPT="/data/szy/SegVol_v1.pth"
export WORK_DIR="/data/szy/SegVol"
export DATA_DIR="/data/szy/SegVol/dataset_post"
export DATASET_CODES="0003"

CUDA_VISIBLE_DEVICES=0 python train_lora.py \
--resume "$SEGVOL_CKPT" \
-work_dir "$WORK_DIR" \
--data_dir "$DATA_DIR" \
--dataset_codes "$DATASET_CODES" \
--lora_r 8 \
--lora_alpha 16 \
--lora_dropout 0.05 \
-lr 1e-4 \
-weight_decay 1e-4 \
-batch_size 2 \
--accumulation_steps 8 \
--use_pseudo_label False
