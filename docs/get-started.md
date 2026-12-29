---
sidebar: false
---

# Quick start

After [installing IMDLBenCo](./guide/quickstart/install.md), run these commands in an empty directory to check the version and generate the scripts, configuration files and model guides used in the 0.1.46 tutorials.

```bash
benco -v
benco init model_zoo
```

Open `model_zoo/README.md`, choose a model and follow its setup instructions for data and weights. Launch scripts from the project root.

| Task | Guide |
| --- | --- |
| Choose a built-in model | [Guides and registered names for 13 models](./imdl_data_model_hub/models/benco.md) |
| Prepare data | [Directories and JSON formats](./guide/quickstart/0_dataprepare.md) |
| Train a model | [Train HiFi-Net](./guide/quickstart/1_model_zoo.md) |
| Evaluate a checkpoint | [IML-ViT, APSC-Net, HiFi-Net](./guide/quickstart/2_load_ckpt.md) |
| Export predictions | [Save masks and image scores](./guide/quickstart/4_save_images.md) |

To [implement your own model](./guide/quickstart/3_demo.md), run `benco init` in a separate empty directory.
