---
sidebar: false
---

# 快速上手

[安装或升级 IMDLBenCo](./guide/quickstart/install.md) 后，在空目录中运行以下命令，生成 0.1.46 的训练脚本、配置文件和模型指南。

```bash
benco -v
benco init model_zoo
```

打开 `model_zoo/README.md` 选择模型，按指南准备数据和权重。所有脚本从当前目录运行。

| 目标 | 参考教程 |
| --- | --- |
| 选择内置模型 | [13 个模型的指南和注册名](./imdl_data_model_hub/models/benco.md) |
| 准备数据 | [数据集目录和 JSON 格式](./guide/quickstart/0_dataprepare.md) |
| 训练模型 | [使用 HiFi-Net 训练脚本](./guide/quickstart/1_model_zoo.md) |
| 评测已有权重 | [IML-ViT, APSC-Net, HiFi-Net](./guide/quickstart/2_load_ckpt.md) |
| 导出预测结果 | [保存掩码和图像级分数](./guide/quickstart/4_save_images.md) |

如果要[实现自己的模型](./guide/quickstart/3_demo.md)，请另建空目录运行 `benco init`。
