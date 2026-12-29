---
home: true
title: Home
heroImage: images/IMDL_BenCo.png
actions:
  - text: 开始体验
    link: /zh/guide/quickstart/install.md
    type: primary

  - text: 简介
    link: /zh/guide/base/introduction.md
    type: secondary

features:
  - title: 模块化设计
    details: 基于面向对象封装，辅以少量回调函数和注册机制，便于调用和二次开发。
  - title: 面向研究的
    details: 针对篡改检测科研的特点设计的框架。包含丰富的篡改检测预处理，高度自定义的模型和损失函数设计，高效的GPU加速评价指标计算等功能。
  - title: 用户友好的
    details: 基于PyPI安装和命令行调用，分离训练脚本与基础框架源码，可以方便地在不改源码的情况下定制你自己的工作流程，易于上手。


footer: CC-BY-4.0 协议 | 版权所有 © 四川大学计算机学院
---

## 安装或升级

```bash
python -m pip install --upgrade imdlbenco
```

[IMDLBenCo 0.1.46](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.46) 新增 APSC-Net 和 HiFi-Net。运行 `benco init model_zoo` 即可在本地查看 13 个模型的使用指南。

[安装与版本检查](./guide/quickstart/install.md) · [快速上手](./get-started.md) · [浏览模型](./imdl_data_model_hub/models/benco.md) · [使用已有权重测试](./guide/quickstart/2_load_ckpt.md)
