---
home: true
title: Home
heroImage: images/IMDL_BenCo.png
actions:
  - text: Quick Start
    link: /guide/quickstart/install.md
    type: primary

  - text: Introduction
    link: /guide/base/introduction.md
    type: secondary


features:
  - title: Modular Design
    details: Based on object-oriented encapsulation, supplemented by a few callback functions and registration mechanisms, making it easy to call and redevelop.
  - title: Research-Oriented
    details: A framework designed for the characteristics of Image manipulation detection/localization (IMDL) research. It includes rich IMDL preprocessing, highly customizable model and loss function design, and efficient GPU-accelerated evaluation metric computation.
  - title: User-Friendly
    details: Installation via PyPI and command line invocation, separating training scripts from the core framework code, allowing you to customize your workflow without modifying the source code, making it easy to get started.

footer: CC-BY-4.0 Licensed | Copyright © Colledge of Computer Science, Sichuan University
---

## Install or upgrade

```bash
python -m pip install --upgrade imdlbenco
```

[IMDLBenCo 0.1.46](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.46) adds APSC-Net and HiFi-Net. Run `benco init model_zoo` to get local guides for all 13 models.

[Check your installation](./guide/quickstart/install.md) · [Quick start](./get-started.md) · [Browse models](./imdl_data_model_hub/models/benco.md) · [Evaluate a checkpoint](./guide/quickstart/2_load_ckpt.md)
