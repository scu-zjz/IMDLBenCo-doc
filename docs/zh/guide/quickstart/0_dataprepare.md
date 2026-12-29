# 数据集准备

## 重要

`benco init` 和 `benco init model_zoo` 都会在当前目录创建 `balanced_dataset.json` 和 `test_datasets.json`。这两个文件是路径模板。数据可以放在任意位置，只需把用到的 `<your own path>` 替换为本机路径。相对路径从启动脚本时的工作目录解析，建议始终从项目根目录运行。

## 篡改检测任务数据集简介

- 目前篡改检测一般包含两种任务：
  - **以Detection形式组织**，对一张图整图进行image-level的二分类，判断这张图是否是篡改的。
  - **以Segmentation形式组织**，对一张图生成一个pixel-level的二分类mask，分割出篡改区域。
- 所以，一般来说，一个篡改检测数据集的一条记录包含如下内容：
  - 一张篡改图像，image
  - 一张对应的篡改区域的二值mask
  - 一个0，1标签，代表这张图是否被篡改。
- 以下是两对典型的篡改图像图和对应的mask：
  - ![](/images/assets/demo.png)
- 很多论文只使用“仅包含篡改图像的数据集”。最近一些论文会尝试引入真图一起训练，虽然可以降低假阳性率，但是会导致总体的指标略微降低（模型会倾向于不预测，错过一些阳性点）。

## 数据集格式和特点

先根据数据组织方式选择格式。前两种格式描述单个数据集，第三种用于混合训练。

## 具体定义格式

### ManiDataset

传入包含 `Tp/` 和 `Gt/` 两个子目录的数据集目录。`Tp/` 存图像，`Gt/` 存二值掩码。两个目录的文件名分别按字典序排序后逐一配对，请先检查数量和顺序。可参考 [IML-ViT 示例目录](https://github.com/SunnyHaze/IML-ViT/tree/main/images/sample_iml_dataset)。

### JsonDataset

用 JSON 数组列出图像和掩码的路径。真实图像的第二项填字符串 `"Negative"`，框架会生成全黑掩码。

```json
[
    ["<your own path>/Tp/001.jpg", "<your own path>/Gt/001.png"],
    ["<your own path>/Au/002.jpg", "Negative"]
]
```

### BalancedDataset

混合训练时，设置 `--data_path "./balanced_dataset.json"`。每一行依次填写数据集类型和路径。以下是 0.1.46 的模板。

```json
[
    ["ManiDataset", "<your own path>/CASIA2.0"],
    ["JsonDataset", "<your own path>/FantasticReality_v1/FantasticReality.json"],
    ["ManiDataset", "<your own path>/IMD_20_1024"],
    ["JsonDataset", "<your own path>/tampCOCO/sp_COCO_list.json"],
    ["JsonDataset", "<your own path>/tampCOCO/cm_COCO_list.json"],
    ["JsonDataset", "<your own path>/tampCOCO/bcm_COCO_list.json"],
    ["JsonDataset", "<your own path>/tampCOCO/bcmc_COCO_list.json"]
]
```

[BalancedDataset](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/datasets/balanced_dataset.py) 默认每轮从每个子数据集中有放回地随机抽取 1,840 个样本。保留全部 7 项时，每轮数据集长度为 12,880。可以按需增减条目。复现 Protocol-CAT 时请核对目标实验的数据组成，IMDLBenCo 的默认配置与[原始 CAT-Net 协议](https://github.com/scu-zjz/IMDLBenCo/issues/65)有差异。

## 对于高分辨率图片的预处理
有一些数据集本身有很高的分辨率，比如NIST16和CAT-Protocol中的compRAISE数据集都含有4000x4000的图片。这些数据集如果在训练时直接读取会带来极高的I/O负担。尤其是作为训练数据集时。

所以我们尤其建议使用这些数据集时提前将图片resize到小尺寸，比如保持长宽比的情况下缩小到长边等于1024。否则训练速度可能会被极大拖慢，请参考[IMDL-BenCo issue #40](https://github.com/scu-zjz/IMDLBenCo/issues/40)。

我们这里提供一个基于线程池的Resize代码，可以高效地通过多线程将一个路径下的所有图片转换为期望的分辨率：
```python
import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

def process_image(filename, directory, output_directory, target_size):
    try:
        with Image.open(os.path.join(directory, filename)) as img:
            width, height = img.size
            print(f'Processing Image: {filename} | Resolution: {width}x{height}')

            # 确定长边为1024的缩放比例
            if max(width, height) > target_size:
                if width > height:
                    new_width = target_size
                    new_height = int((target_size / width) * height)
                else:
                    new_height = target_size
                    new_width = int((target_size / height) * width)

                # 调整图片尺寸
                img_resized = img.resize((new_width, new_height), Image.ANTIALIAS)

                # 保存图片到指定文件夹
                output_path = os.path.join(output_directory, filename)
                img_resized.save(output_path)
                print(f'Resized and saved {filename} to {output_directory} with resolution {new_width}x{new_height}')
            else:
                # 如果图片不需要调整，直接复制到目标文件夹
                img.save(os.path.join(output_directory, filename))
                print(f'Image {filename} already meets the target size and was saved without resizing.')
            return 1  # 返回处理成功的计数
    except Exception as e:
        print(f"Cannot process {filename}: {e}")
        return 0  # 返回处理失败的计数

def get_image_resolutions_and_resize(directory='.', output_directory='resized_images', target_size=1024):
    # 创建输出文件夹，如果不存在则创建
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # 获取所有图片文件
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff'))]
    
    # 使用线程池处理图片
    total_processed = 0
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_image, filename, directory, output_directory, target_size) for filename in image_files]
        
        # 等待所有线程完成并累加处理的数量
        for future in futures:
            total_processed += future.result()

    # 输出总图片数量
    print(f"\nTotal number of images processed: {total_processed}")

# 执行函数
get_image_resolutions_and_resize(
    directory="./compRAISE",
    output_directory="./compRAISE1024",
    target_size=1024
)
```

## 测试用数据集JSON

`test_datasets.json` 把日志中显示的数据集名称映射到 `ManiDataset` 目录或 `JsonDataset` 样本列表文件。只保留已准备好的数据集。即使只测一个数据集，`test.py` 也需要这个映射。

```json
{
    "Columbia": "<your own path>/Columbia.json",
    "NIST16_1024": "<your own path>/NIST16_1024",
    "NIST16_cleaned": "<your own path>/NIST16_1024_cleaning",
    "coverage": "<your own path>/coverage.json",
    "CASIAv1": "<your own path>/CASIA1.0",
    "IMD20_1024": "<your own path>/IMD_20_1024"
}
```

- `test.py` 使用 `--test_data_json "./test_datasets.json"`。
- `train.py` 验证时使用 `--test_data_path`，可以传单个数据集目录，也可以传 `"./test_datasets.json"`。
- `test_robust.py` 和 `test_save_images.py` 的 `--test_data_path` 只接收单个数据集目录或样本列表 JSON。

<CommentService/>
