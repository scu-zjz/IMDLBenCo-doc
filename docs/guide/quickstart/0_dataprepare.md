# Dataset Preparation

## Important

Both `benco init` and `benco init model_zoo` create `balanced_dataset.json` and `test_datasets.json` in the current directory. These are path templates. Store datasets wherever you like and replace `<your own path>` with your paths. Relative paths resolve from the working directory, so launch scripts from the project root.

## Tampering Detection Task Dataset Introduction

- Currently, tampering detection generally includes two types of tasks:
  - **Organized in Detection form**, perform image-level binary classification on a whole image to determine whether the image is tampered with.
  - **Organized in Segmentation form**, generate a pixel-level binary classification mask for an image to segment the tampered area.
- Therefore, generally speaking, a record in a tampering detection dataset includes the following content:
  - A tampered image, image
  - A corresponding binary mask of the tampered area
  - A 0, 1 label representing whether the image has been tampered with.
- Below are two typical pairs of tampered images and their corresponding masks:
  - ![](/images/assets/demo.png)
- Many papers only use "datasets that only contain tampered images". Recently, some papers have tried to introduce real images for training. Although this can reduce the false positive rate, it will cause a slight decrease in overall metrics (the model will tend not to predict, missing some positive points).

## Dataset Format and Features

Choose a format based on how you store your data. The first two describe individual datasets. The third combines datasets for training.

## Specific Definition Format

<span id="specific-format-definitions"></span>

### ManiDataset

Pass a directory containing images under `Tp/` and binary masks under `Gt/`. The loader sorts each list of filenames lexicographically and pairs the two lists by position. Check the counts and order against the [IML-ViT sample](https://github.com/SunnyHaze/IML-ViT/tree/main/images/sample_iml_dataset).

### JsonDataset

List image and mask paths in a JSON array. For an authentic image, set the second entry to the string `"Negative"` to generate an all-black mask.

```json
[
    ["<your own path>/Tp/001.jpg", "<your own path>/Gt/001.png"],
    ["<your own path>/Au/002.jpg", "Negative"]
]
```

### BalancedDataset

For mixed training, set `--data_path "./balanced_dataset.json"`. Each row contains a dataset class name and a path. Here is the template shipped with 0.1.46.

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

[BalancedDataset](https://github.com/scu-zjz/IMDLBenCo/blob/v0.1.46/IMDLBenCo/datasets/balanced_dataset.py) defaults to 1,840 random draws with replacement per dataset per epoch. With all seven entries, the dataset length is 12,880. Add or remove rows as needed. For Protocol-CAT, check the dataset mixture for the experiment you want to reproduce. The default mixture differs from the [original CAT-Net protocol](https://github.com/scu-zjz/IMDLBenCo/issues/65).

## Preprocessing for High-Resolution Images
Some datasets have very high resolutions, such as the NIST16 and compRAISE datasets in the CAT-Protocol, which contain 4000x4000 images. These datasets, if directly read during training, will bring a very high I/O burden. Especially when used as training datasets.

So we particularly recommend resizing the images to a smaller size in advance when using these datasets, such as reducing to a long side equal to 1024 while maintaining the aspect ratio. Otherwise, the training speed may be greatly slowed down, please refer to [IMDL-BenCo issue #40](https://github.com/scu-zjz/IMDLBenCo/issues/40).

We provide a Resize code based on a thread pool here, which can efficiently convert all images in a path to the desired resolution through multi-threading:
```python
import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

def process_image(filename, directory, output_directory, target_size):
    try:
        with Image.open(os.path.join(directory, filename)) as img:
            width, height = img.size
            print(f'Processing Image: {filename} | Resolution: {width}x{height}')

            # Determine the scaling ratio with the long side as 1024
            if max(width, height) > target_size:
                if width > height:
                    new_width = target_size
                    new_height = int((target_size / width) * height)
                else:
                    new_height = target_size
                    new_width = int((target_size / height) * width)

                # Resize the image
                img_resized = img.resize((new_width, new_height), Image.ANTIALIAS)

                # Save the image to the specified folder
                output_path = os.path.join(output_directory, filename)
                img_resized.save(output_path)
                print(f'Resized and saved {filename} to {output_directory} with resolution {new_width}x{new_height}')
            else:
                # If the image does not need to be adjusted, directly copy it to the target folder
                img.save(os.path.join(output_directory, filename))
                print(f'Image {filename} already meets the target size and was saved without resizing.')
            return 1  # Return the count of successful processing
    except Exception as e:
        print(f"Cannot process {filename}: {e}")
        return 0  # Return the count of failed processing

def get_image_resolutions_and_resize(directory='.', output_directory='resized_images', target_size=1024):
    # Create the output folder, create if it does not exist
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # Get all image files
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff'))]
    
    # Use a thread pool to process images
    total_processed = 0
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_image, filename, directory, output_directory, target_size) for filename in image_files]
        
        # Wait for all threads to complete and accumulate the number of processed
        for future in futures:
            total_processed += future.result()

    # Output the total number of images
    print(f"\nTotal number of images processed: {total_processed}")

# Execute the function
get_image_resolutions_and_resize(
    directory="./compRAISE",
    output_directory="./compRAISE1024",
    target_size=1024
)
```

## Test Dataset JSON

`test_datasets.json` maps names shown in the logs to `ManiDataset` directories or `JsonDataset` sample list files. Keep only datasets you have prepared. `test.py` needs this map even when evaluating a single dataset.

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

- `test.py` uses `--test_data_json "./test_datasets.json"`.
- `train.py` accepts a validation directory or `"./test_datasets.json"` via `--test_data_path`.
- `test_robust.py` and `test_save_images.py` take one dataset directory or one JSON sample list via `--test_data_path`.

<CommentService/>
