# 案例四：推理并保存一个数据集的mask和label

[`test_save_images.py`](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/training_scripts/test_save_images.py) 用一个 checkpoint 对一个数据集做推理，输出预测掩码。如果模型返回图像级预测，还会保存每张图的分数。

## 更新版本

此功能从 [0.1.36](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.36) 开始提供。0.1.46 修复了相对路径重复拼接的问题。升级后请用新目录初始化，对照更新旧项目中的 `test_save_images.py`。

## 准备

先按[数据集准备](./0_dataprepare.md)整理数据，准备[与模型匹配的权重](./2_load_ckpt.md)。在 `benco init model_zoo` 生成的项目中，打开 `runs/test_save_images/save_image_mvss.sh`。使用 `benco init` 的自定义模型项目可参考 `test_save_image_mymodel.sh`。

- `--test_data_path` 传一个数据集目录或一个图像和掩码的 JSON 样本列表。
- `--checkpoint_path` 传一个 `.pth` 文件。下例假设你把 MVSS-Net 权重放到了项目内的 `checkpoints/mvss/` 目录。

## 使用

在项目根目录运行 `bash runs/test_save_images/save_image_mvss.sh`，或使用下面的单卡示例。请先替换数据路径。单进程、批大小为 1 时，可避免最后一个不完整批次被丢弃。

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  ./test_save_images.py \
  --model MVSSNet --edge_mask_width 7 \
  --test_data_path "<your own path>/CASIA1.0" \
  --checkpoint_path "./checkpoints/mvss/checkpoint-0.pth" \
  --test_batch_size 1 --image_size 512 --if_resizing --no_model_eval \
  --output_dir ./save_img_dir_mvss --log_dir ./save_img_dir_mvss
```

`--if_resizing` 或 `--if_padding` 应与训练设置一致。输出位于 `./save_img_dir_mvss/` 下。

- `pred/` 保存恢复到原图尺寸的 PNG 掩码。不同目录的同名文件可能相互覆盖，建议确保文件主名唯一。
- `pred_label_rank{rank}.json` 记录各进程的图像级预测。主进程按文件名合并到 `pred_label_combined.json`。模型没有图像级输出时会跳过这些文件。

合并后的示例

```json
{
    "image_001.jpg": 0.99996,
    "image_002.jpg": 0.0142
}
```

<CommentService/>
