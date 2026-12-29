# 案例二：使用Model Zoo配合checkpoint快速测试

先[安装 IMDLBenCo](./install.md)，在空目录运行 `benco init model_zoo`。已初始化的项目可以直接使用。以下命令都在项目根目录执行。

## Checkpoint 链接

[IMDL-BenCo 论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f280a398c243b5fdaa09f57ece880fc9-Abstract-Datasets_and_Benchmarks_Track.html) 中部分实验使用的权重可以从[百度网盘](https://pan.baidu.com/s/1DtkOwLCTunvI3d_GAAj2Dg?pwd=bchm)（提取码 `bchm`）或 [Google Drive](https://drive.google.com/drive/folders/1DCqc016-N4YvoMKKA87bFtrCdPVIDxAp?usp=sharing) 下载。其他模型请查看 `model_zoo/README.md` 或[模型列表](../../imdl_data_model_hub/models/benco.md)。

## 需要注意的格式问题

`test.py` 从 `--checkpoint_path` 指定的**目录**中读取所有 `.pth` 文件，按文件名解析轮次。每个模型和配置使用独立目录，里面只放 `checkpoint-<epoch>.pth` 格式的文件，例如 `checkpoint-0.pth`。

测试时从权重字典的 `model` 字段加载参数。论文发布的精简权重可以直接用于评测，但缺少恢复训练所需的优化器等状态。第三方权重可能还需转换格式，改名只会改变文件名。请仅加载可信来源的权重。

`test_robust.py` 和 [`test_save_images.py`](./4_save_images.md) 的 `--checkpoint_path` 接收**单个文件**，例如 `./checkpoints/iml_vit/checkpoint-0.pth`。

## 如何使用下载的checkpoint完成推理

1. 以 IML-ViT 为例，将下载的 `iml_vit_casiav2.pth` 复制为 `./checkpoints/iml_vit/checkpoint-0.pth`。这里的 `0` 仅用于标识这个文件。
2. 编辑 [`test_datasets.json`](./0_dataprepare.md)，只保留准备好的数据集，并将 `<your own path>` 替换为实际路径。
3. 在 `runs/demo_test_iml_vit.sh` 中将 `--checkpoint_path` 设为 `"./checkpoints/iml_vit"`。保留 `--model IML_ViT` 和 `--test_data_json "./test_datasets.json"`。确保输入尺寸及填充或缩放方式与训练时一致。

```bash
bash runs/demo_test_iml_vit.sh
```

查看 `./eval_dir/logs.log` 中的结果和 `./eval_dir/error.log` 中的报错。下面两个模型复用同一份测试集映射。

## APSC-Net

按 [APSC-Net 指南](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/apsc_net/README.md) 下载并核验官方权重。将 `APSC-Net.pth` 放在项目根目录后，运行转换工具。

```bash
python -m IMDLBenCo.model_zoo.apsc_net.convert_checkpoint \
  --input ./APSC-Net.pth \
  --output-dir ./checkpoints/apsc_net/imdlbenco
```

转换工具默认生成 `checkpoint-0.pth`。在 `runs/demo_test_apsc_net.sh` 中设置 `--checkpoint_path "./checkpoints/apsc_net/imdlbenco"`，保留 `--model APSCNet` 和 512 × 512 缩放。

```bash
bash runs/demo_test_apsc_net.sh
```

## HiFi-Net

[HiFi-Net 指南](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/hifi_net/README.md) 列出了 Protocol-MVSS 和 Protocol-CAT 的结果、权重、校验值和训练日志。选择一个协议和频域分支配置，将对应的第 199 轮权重单独保存为 `./checkpoints/hifi_net/checkpoint-199.pth`。

在 `runs/demo_test_hifi_net.sh` 中检查以下设置。

- `--hrnet_pretrain_path` 指向 HRNet 初始化文件 `hrnet_w18_small_v2.pth`。`--checkpoint_path "./checkpoints/hifi_net"` 指向训练好的定位模型所在目录。
- 保留 `--model HiFi_Net`、`--image_size 256` 和 `--if_resizing`。仅当权重对应的频域分支为 `on` 时，加入 `--freq_stem True`。
- 默认使用 7 张 GPU。单卡测试时设置 `CUDA_VISIBLE_DEVICES=0` 和 `--nproc_per_node=1`。

```bash
bash runs/demo_test_hifi_net.sh
```

<CommentService/>
