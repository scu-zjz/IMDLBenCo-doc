# Models Implemented in BenCo

Run `benco init model_zoo` in an empty directory and open `model_zoo/README.md`. The table lists all 13 guides in 0.1.46. Select a model for its online guide or open `model_zoo/<folder>/README.md` locally.

The `--model` argument is case-sensitive. Prepare the data and weights using the guide, then run the script under `runs/` from the project root. The SparseViT example is a training script.

| Model guide | `--model` | Folder | Example script |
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

## New in 0.1.46

- **APSC-Net (CVPR 2024)** uses a pure PyTorch adapter. [Convert the official checkpoint](../../guide/quickstart/2_load_ckpt.md#apsc-net) before using `test.py`. The experimental `demo_train_apsc_net.sh` fine-tunes the released checkpoint. It does not reproduce full training from the paper.
- **HiFi-Net (CVPR 2023)** provides a binary-mask localization baseline without the hierarchical classification branch. The frequency stem is off by default. Match it to the [Protocol-MVSS or Protocol-CAT checkpoint](../../guide/quickstart/2_load_ckpt.md#hifi-net).

[Configure training](../../guide/quickstart/1_model_zoo.md) · [Evaluate a checkpoint](../../guide/quickstart/2_load_ckpt.md)

<CommentService/>
