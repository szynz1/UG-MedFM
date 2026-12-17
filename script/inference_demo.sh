export segvol_ckpt="/mnt/d/Szy_projects/SegVol_v1.pth"
export work_dir="/mnt/d/Szy_projects/SegVol-main"
export demo_config_path="./config/config_demo.json"

CUDA_VISIBLE_DEVICES=0 python inference_demo.py \
--resume $segvol_ckpt \
-work_dir $work_dir \
--demo_config $demo_config_path 
