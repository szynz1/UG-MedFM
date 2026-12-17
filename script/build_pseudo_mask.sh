# ct & gt should be generated first
export DATASET_ROOT="/data/szy/SegVol/dataset_post"
export DATASET_CODE="0003"

python data_process/pseudo_mask_process.py \
-dataset_code $DATASET_CODE \
-datasets_root $DATASET_ROOT

#python data_process/pseudo_mask_process.py -dataset_code "0001" -datasets_root "D:/Szy_projects/SegVol-main/dataset_post"