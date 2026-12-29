# 安装

## 对于普通用户

建议在独立的 Python 环境中通过 [PyPI](https://pypi.org/project/imdlbenco/) 安装或升级。

```bash
python -m pip install --upgrade imdlbenco
benco -v
```

`benco -v` 和 `benco --version` 都会先显示本地版本，再联网检查 PyPI。以 [0.1.46](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.46) 为例，第一行应为

```text
IMDLBenCo codebase version: 0.1.46
```

要复现本教程的环境，可以用 `python -m pip install imdlbenco==0.1.46` 指定版本。运行 `benco -h` 可查看命令帮助。

## 选择工作目录

在空目录中执行以下命令之一。

- `benco init model_zoo` 生成[内置模型的训练和测试脚本](./1_model_zoo.md)、配置和本地模型指南。
- `benco init` 等同于 `benco init base`，生成[自定义模型模板](./3_demo.md)。

升级安装包不会改写已生成的脚本。已有项目可以先在新目录中初始化，再对比并合入所需的改动，以保留本地路径和自定义代码。

## 对于想为官方仓库贡献的开发者

如需改动框架源码，请克隆[主仓库](https://github.com/scu-zjz/IMDLBenCo) 或自己的 fork，然后以可编辑模式安装。

```bash
git clone https://github.com/scu-zjz/IMDLBenCo.git
cd IMDLBenCo
python -m pip install -e .
python -m pip show imdlbenco
```

检查 `Editable project location` 是否指向刚克隆的目录。

<CommentService/>
