

[`test_save_images.py`](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/training_scripts/test_save_images.py) evaluates one checkpoint on one dataset and saves predicted masks. It also saves per-image scores when the model returns image-level predictions.

## Update Version

This feature debuted in [0.1.36](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.36). Version 0.1.46 fixes duplicate path segments when loading a relative checkpoint path. After upgrading, initialize a fresh directory and compare its `test_save_images.py` with your local copy.

## Preparation

[Prepare the dataset](./0_dataprepare.md) and a [matching checkpoint](./2_load_ckpt.md). In a project created with `benco init model_zoo`, edit `runs/test_save_images/save_image_mvss.sh`. For a custom model created with `benco init`, use `test_save_image_mymodel.sh` as a starting point.

- `--test_data_path` takes a single dataset directory or a JSON list of image and mask pairs.
- `--checkpoint_path` takes one `.pth` file. This example assumes you placed the MVSS-Net weights under `checkpoints/mvss/` in the project.

## Usage

Run `bash runs/test_save_images/save_image_mvss.sh` from the project root, or use the single-GPU example below after replacing the dataset path. One process with a batch size of one avoids dropping an incomplete final batch.

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  ./test_save_images.py \
  --model MVSSNet --edge_mask_width 7 \
  --test_data_path "<your own path>/CASIA1.0" \
  --checkpoint_path "./checkpoints/mvss/checkpoint-0.pth" \
  --test_batch_size 1 --image_size 512 --if_resizing --no_model_eval \
  --output_dir ./save_img_dir_mvss --log_dir ./save_img_dir_mvss
```

Match `--if_resizing` or `--if_padding` to the training configuration. Look under `./save_img_dir_mvss/` for the outputs.

- `pred/` contains PNG masks at the original image dimensions. Use unique file stems to avoid overwriting masks from different folders.
- `pred_label_rank{rank}.json` stores image-level scores for each process. The main process merges these by filename into `pred_label_combined.json`. Models without image-level predictions skip these files.

Example of merged scores

```json
{
    "image_001.jpg": 0.99996,
    "image_002.jpg": 0.0142
}
```

<CommentService/>
