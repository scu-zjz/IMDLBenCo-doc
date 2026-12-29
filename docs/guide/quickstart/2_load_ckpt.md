# Case Two: Using Model Zoo with Checkpoint for Quick Testing

[Install IMDLBenCo](./install.md) and run `benco init model_zoo` in an empty directory, or use an existing project. Run the following commands from the project root.

<span id="quick-testing-using-model-zoo-with-checkpoint"></span>

## Checkpoint Links

Checkpoints for experiments in the [IMDL-BenCo paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f280a398c243b5fdaa09f57ece880fc9-Abstract-Datasets_and_Benchmarks_Track.html) are available on [Baidu Netdisk](https://pan.baidu.com/s/1DtkOwLCTunvI3d_GAAj2Dg?pwd=bchm) (code `bchm`) and [Google Drive](https://drive.google.com/drive/folders/1DCqc016-N4YvoMKKA87bFtrCdPVIDxAp?usp=sharing). For other models, check `model_zoo/README.md` or the [model list](../../imdl_data_model_hub/models/benco.md).

## Format Issues to Note

`test.py` reads every `.pth` file in the **directory** supplied to `--checkpoint_path` and parses the epoch from each filename. Use a separate directory per model and configuration. Keep only files named `checkpoint-<epoch>.pth` there, such as `checkpoint-0.pth`.

Evaluation reads the `model` key. The compact paper checkpoints support evaluation but omit optimizer state needed to resume training. Third-party weights may require conversion even after renaming. Load checkpoints only from trusted sources.

For `test_robust.py` and [`test_save_images.py`](./4_save_images.md), pass a **single file** to `--checkpoint_path`, such as `./checkpoints/iml_vit/checkpoint-0.pth`.

## How to Use the Downloaded Checkpoint for Inference

1. For IML-ViT, copy the downloaded `iml_vit_casiav2.pth` to `./checkpoints/iml_vit/checkpoint-0.pth`. Here `0` simply identifies this file.
2. Edit [`test_datasets.json`](./0_dataprepare.md). Keep only the datasets you have prepared and replace `<your own path>` with their actual paths.
3. In `runs/demo_test_iml_vit.sh`, set `--checkpoint_path` to `"./checkpoints/iml_vit"`. Keep `--model IML_ViT` and `--test_data_json "./test_datasets.json"`. Match the image size and padding or resizing policy used for training.

```bash
bash runs/demo_test_iml_vit.sh
```

Check `./eval_dir/logs.log` for results and `./eval_dir/error.log` for errors. The following demos use the same test dataset map.

## APSC-Net

Download and verify the official weights using the [APSC-Net guide](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/apsc_net/README.md). Place `APSC-Net.pth` in the project root and run the converter.

```bash
python -m IMDLBenCo.model_zoo.apsc_net.convert_checkpoint \
  --input ./APSC-Net.pth \
  --output-dir ./checkpoints/apsc_net/imdlbenco
```

The converter writes `checkpoint-0.pth` by default. Set `--checkpoint_path "./checkpoints/apsc_net/imdlbenco"` in `runs/demo_test_apsc_net.sh`. Keep `--model APSCNet` and the 512 × 512 resize policy.

```bash
bash runs/demo_test_apsc_net.sh
```

## HiFi-Net

The [HiFi-Net guide](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/hifi_net/README.md) lists results, checkpoints, hashes and training logs for Protocol-MVSS and Protocol-CAT. Choose one protocol and frequency-stem setting. Save its epoch 199 checkpoint as `./checkpoints/hifi_net/checkpoint-199.pth` in a dedicated directory.

Check the following settings in `runs/demo_test_hifi_net.sh`.

- Set `--hrnet_pretrain_path` to the HRNet initialization file `hrnet_w18_small_v2.pth`. Set `--checkpoint_path "./checkpoints/hifi_net"` to the directory containing the trained localization checkpoint.
- Keep `--model HiFi_Net`, `--image_size 256` and `--if_resizing`. Add `--freq_stem True` only for a checkpoint marked `on`.
- The demo uses seven GPUs by default. For a single GPU, set `CUDA_VISIBLE_DEVICES=0` and `--nproc_per_node=1`.

```bash
bash runs/demo_test_hifi_net.sh
```

<CommentService/>
