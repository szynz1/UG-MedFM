export SEGVOL_CKPT="/data/szy/SegVol_v1.pth"
export WORK_DIR="/data/szy/SegVol"
export DATA_DIR="/data/szy/SegVol/dataset_post"
export DATASET_CODES="0003"
# !!! remember to config the dataset_codes used to train in train.py !!!

CUDA_VISIBLE_DEVICES=0 python train3.py \
--resume $SEGVOL_CKPT \
-work_dir $WORK_DIR \
--data_dir $DATA_DIR \
--dataset_codes $DATASET_CODES
