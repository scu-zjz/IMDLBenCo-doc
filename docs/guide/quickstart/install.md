# Installation

## For Regular Users

Use a dedicated Python environment to install or upgrade IMDLBenCo from [PyPI](https://pypi.org/project/imdlbenco/).

```bash
python -m pip install --upgrade imdlbenco
benco -v
```

Both `benco -v` and `benco --version` print the installed version before checking PyPI. For [0.1.46](https://github.com/scu-zjz/IMDLBenCo/releases/tag/v0.1.46), the first line reads

```text
IMDLBenCo codebase version: 0.1.46
```

To use the exact release in these examples, run `python -m pip install imdlbenco==0.1.46`. Run `benco -h` for help.

## Choose a working directory

Run one of these commands in an empty directory.

- `benco init model_zoo` creates [training and evaluation scripts](./1_model_zoo.md), configuration files and local guides for the built-in models.
- `benco init` is shorthand for `benco init base` and generates a [custom model template](./3_demo.md).

Upgrading the package leaves existing scripts in place. To update a project, initialize a fresh directory and compare the files before copying changes into your customized scripts.

## For Developers Contributing to the Official Repository

To change the framework itself, clone the [repository](https://github.com/scu-zjz/IMDLBenCo) or your fork and install it in editable mode.

```bash
git clone https://github.com/scu-zjz/IMDLBenCo.git
cd IMDLBenCo
python -m pip install -e .
python -m pip show imdlbenco
```

Check that `Editable project location` points to your clone.

<CommentService/>
