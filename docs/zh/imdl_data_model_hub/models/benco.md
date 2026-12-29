# BenCo 内置模型

在空目录中运行 `benco init model_zoo`，打开 `model_zoo/README.md`。下表对应 0.1.46 的 13 份指南。点击模型名查看该版本的在线指南，也可以按目录名打开本地的 `model_zoo/<目录名>/README.md`。

`--model` 区分大小写。先按指南准备数据和权重，再从项目根目录执行 `runs/` 下的脚本。SparseViT 一行列出的是训练脚本。

| 模型与指南 | `--model` | 目录名 | 示例脚本 |
| --- | --- | --- | --- |
| [APSC-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/apsc_net/README.md) | `APSCNet` | `apsc_net` | `demo_test_apsc_net.sh` |
| [CAT-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/cat_net/README.md) | `Cat_Net` | `cat_net` | `demo_test_cat_net.sh` |
| [HiFi-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/hifi_net/README.md) | `HiFi_Net` | `hifi_net` | `demo_test_hifi_net.sh` |
| [IML-ViT](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/iml_vit/README.md) | `IML_ViT` | `iml_vit` | `demo_test_iml_vit.sh` |
| [ManTra-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/mantra_net/README.md) | `MantraNet` | `mantra_net` | `demo_test_mantra_net.sh` |
| [Mesorch](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/mesorch/README.md) | `Mesorch` | `mesorch` | `demo_test_mesorch.sh` |
| [MSCDI-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/mscdi_net/README.md) | `MSCDI_Net` | `mscdi_net` | `demo_test_mscdi_net.sh` |
| [MVSS-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/mvss_net/README.md) | `MVSSNet` | `mvss_net` | `demo_test_mvss.sh` |
| [ObjectFormer](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/object_former/README.md) | `ObjectFormer` | `object_former` | `demo_test_object_former.sh` |
| [PSCC-Net](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/pscc_net/README.md) | `PSCC_Net` | `pscc_net` | `demo_test_pscc.sh` |
| [SPAN](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/span/README.md) | `SPAN` | `span` | `demo_test_span.sh` |
| [SparseViT](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/sparse_vit/README.md) | `SparseViT` | `sparse_vit` | `demo_train_sparse_vit.sh` |
| [TruFor](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/model_zoo/trufor/README.md) | `Trufor` | `trufor` | `demo_test_trufor.sh` |

## 0.1.46 新增模型

- **APSC-Net (CVPR 2024)** 使用纯 PyTorch 实现。使用 `test.py` 前先[转换官方权重](../../guide/quickstart/2_load_ckpt.md#apsc-net)。`demo_train_apsc_net.sh` 仅供实验性微调，未复现论文的完整训练流程。
- **HiFi-Net (CVPR 2023)** 提供二值掩码定位基线，移除了层次化分类分支。频域分支默认关闭。请根据 [Protocol-MVSS 或 Protocol-CAT 的权重](../../guide/quickstart/2_load_ckpt.md#hifi-net) 选择对应配置。

[配置训练脚本](../../guide/quickstart/1_model_zoo.md) · [测试已有权重](../../guide/quickstart/2_load_ckpt.md)

<CommentService/>
