# 案例一：使用Model Zoo训练复现SoTA论文

这里用 HiFi-Net 演示从初始化到训练的过程。已有模型权重时，可以直接看[快速测试](./2_load_ckpt.md)。

## 通过benco init初始化

[安装 IMDLBenCo](./install.md) 后，创建一个空目录。后续所有命令都在这个项目根目录中执行。

```bash
mkdir benco-project
cd benco-project
benco init model_zoo
```

0.1.46 生成的项目包含以下文件（节选）。模型实现仍由安装的 Python 包提供。数据集和权重需单独准备。

```text
.
├── train.py
├── test.py
├── test_robust.py
├── test_save_images.py
├── test_complexity.py
├── balanced_dataset.json
├── test_datasets.json
├── configs/
│   ├── CAT_full.yaml
│   └── trufor.yaml
├── model_zoo/
│   ├── README.md
│   ├── apsc_net/README.md
│   ├── hifi_net/README.md
│   └── ...
└── runs/
    ├── demo_train_hifi_net.sh
    ├── demo_test_hifi_net.sh
    ├── demo_test_apsc_net.sh
    ├── test_save_images/
    ├── test_complexity/
    └── ...
```

打开 `model_zoo/README.md`，按索引进入 `model_zoo/<模型目录>/README.md`，也可[在线浏览全部 13 个模型](../../imdl_data_model_hub/models/benco.md)。升级已有项目时，建议在新目录生成模板再对比，避免覆盖已修改的脚本。

## 修改传入数据集

只需编辑本次运行的 `runs/` 脚本及其引用的 JSON、YAML 文件。将 `<your own path>` 换成自己的路径，保留引号。数据和权重可以放在不同位置。相对路径从项目根目录解析，因此保留 `./test_datasets.json` 等已生成文件的相对路径。

| 入口 | 数据参数 | `--checkpoint_path` |
| --- | --- | --- |
| `train.py` | `--data_path` 传训练目录、样本列表或 `./balanced_dataset.json`。`--test_data_path` 传验证目录或数据集映射 JSON。 | 预训练权重使用模型专属参数 |
| `test.py` | `--test_data_json "./test_datasets.json"` | 包含 `checkpoint-<epoch>.pth` 的目录 |
| `test_robust.py`, `test_save_images.py` | `--test_data_path` 传单个数据集目录或样本列表 JSON | 单个 `.pth` 文件 |

具体格式见[数据集准备](./0_dataprepare.md)。例如，`runs/demo_catnet_protocol_iml_vit.sh` 使用注册名 `IML_ViT`，通过 `--data_path "./balanced_dataset.json"` 读取混合训练集。

## 预训练权重下载

按 [HiFi-Net 指南](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/hifi_net/README.md) 下载 HRNet 初始化权重。在 `runs/demo_train_hifi_net.sh` 中修改以下参数。这里的训练和验证目录名只是示例。

```text
--hrnet_pretrain_path "<your own path>/hrnet_w18_small_v2.pth"
--data_path "<your own path>/CASIA2.0"
--test_data_path "<your own path>/CASIA1.0"
```

默认脚本使用 256 × 256 缩放，关闭频域分支。如需使用频域分支，在训练和测试脚本中都加上 `--freq_stem True`。脚本默认启动 7 个进程。单卡运行时，将 `CUDA_VISIBLE_DEVICES` 改为 `0`，并设置 `--nproc_per_node=1`。改变 GPU 数量会影响训练的有效批大小。

## 运行 Shell 脚本

```bash
bash runs/demo_train_hifi_net.sh
```

该脚本把标准输出和错误分别写入 `./output_dir_hifi_net/logs.log` 和 `./output_dir_hifi_net/error.log`。训练保存的 `checkpoint-<epoch>.pth` 也在这个目录下。可以用 TensorBoard 查看训练曲线。

```bash
tensorboard --logdir ./output_dir_hifi_net
```

<span id="通过shell传入nn-module的超参数-语法糖"></span>

## 传入模型参数

`--model` 选择注册的模型。脚本会把模型专属参数传给对应类的 `__init__`。例如，`runs/demo_train_trufor.sh` 中的 `Trufor` 接收以下参数。

```text
--np_pretrain_weights "<your own path>/noiseprint.pth"
--mit_b2_pretrain_weights "<your own path>/mit_b2.pth"
--config_path "./configs/trufor.yaml"
--phase 2
```

同时检查 `configs/trufor.yaml` 中的 `MODEL_FILE`。你可以按实验需要修改生成的 Python 脚本，例如更换评估指标或预处理方式。

<CommentService/>
