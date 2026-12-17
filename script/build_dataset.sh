export SAVE_ROOT="/data/szy/SegVol/dataset_post"   # 你希望保存处理后数据的目录
export DATASET_CODE="0021"                                # 给你的数据集一个编号
export IMAGE_DIR="/data/szy/Datasets/Pancreas/ImagesTr"
export LABEL_DIR="/data/szy/Datasets/Pancreas/LabelsTr"
export TEST_RATIO=0                                         # 验证/测试集比例

# !!! 记得配置 data_process/train_data_process.py 里的类别 !!!
python data_process/train_data_process.py \
-image_dir "$IMAGE_DIR" \
-label_dir "$LABEL_DIR" \
-dataset_code "$DATASET_CODE" \
-save_root "$SAVE_ROOT" \
-test_ratio "$TEST_RATIO"

# python data_process/train_data_process.py -image_dir "D:/Szy_projects/SegVol-main/dataset/Images" -label_dir "D:/Szy_projects/SegVol-main/dataset/Images" -dataset_code "0001" -save_root "D:/Szy_projects/SegVol-main/dataset_post" -test_ratio 0.2