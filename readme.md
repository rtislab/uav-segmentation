# User Guide

The segmentation pipeline consists of two scripts:
- `batch_crst.py`
- `segmentation_pipeline.py`
  
Note: One may find this paper helpful: [Plot-Level Semantic Segmentation](https://hdrfs-data.re.nevada.net/apps/files/files/559060?dir=/hdrfs/individual/DDotson/Documents&editing=false&openfile=true) 
## Hardware Requirements

These scripts are designed to run on any basic consumer PC:
- **CPU:** A multi-core CPU is not strictly required, though strongly recommended for faster image loading and preprocessing.
- **GPU:** Not required—the pipeline can run on CPU alone—but a dedicated GPU will drastically speed up training.
- **Display:** No monitor or GUI environment is required; plotting automatically falls back to a non-interactive backend (`Agg`) when no display is detected.

## Software Requirements

- **OS tested:** Linux (x86-64)
- **Python:** `3.11.18` (via Miniconda)
- **Required libraries (tested versions):**
  - `opencv` `4.13.0` *(`conda`; use `opencv-python` with `pip`)*
  - `numpy` `1.26.4` *(`conda`)*
  - `matplotlib` `3.11.2` *(`conda-forge`)*
  - `albumentations` `2.0.8` *(`conda-forge` — legacy `2.x` branch, not `albumentationsx`)*
  - `torchmetrics` `1.9.0` *(`conda-forge`)*
  - `torch` `2.11.0+cu128` *(`pip`)*
  - `segmentation-models-pytorch` `0.6.0` *(`pip`)*

*(Note: `json`, `os`, `random`, and `argparse` are part of the Python standard library and do not need to be installed. Also make sure `torch` is installed **before** `segmentation-models-pytorch` so `pip` doesn't pull in a different PyTorch build.)*

## Installation

This pipeline was developed and tested using **Miniconda** (installing Conda packages first, then `pip` packages last).

### Option 1: Miniconda / Conda *(Recommended)*
1. Create and activate the environment from `environment.yml`:
   ```bash
   conda env create -f environment.yml
   conda activate segmentation-env
   ```
   *(Rename `segmentation-env` if you change `name:` inside `environment.yml`.)*
2. Install **PyTorch** for your OS and accelerator (CPU, CUDA, ROCm, or MPS) using the [official PyTorch selector](https://pytorch.org/get-started/locally/). To match the tested CUDA 12.8 build exactly:
   ```bash
   pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
   ```

3. Install `segmentation-models-pytorch`:
   ```bash
   pip install segmentation-models-pytorch==0.6.0
   ```

### Option 2: Standard `pip` *(Python 3.11)*
1. Install **PyTorch** first using the [official PyTorch selector](https://pytorch.org/get-started/locally/) (or the `cu128` command above).
2. Install the remaining libraries:
   ```bash
   pip install numpy==1.26.4 opencv-python matplotlib==3.11.2 albumentations==2.0.8 torchmetrics==1.9.0 segmentation-models-pytorch==0.6.0
   ```
   *(Swap `opencv-python` for `opencv-python-headless` if you run on a server without a display and don't call `cv2.imshow()`.)*

## Dataset Preparation
If you want to prepare a dataset for training, you need the following:
- Folder containing all annotated images (can be downloaded from [here](https://hdrfs-data.re.nevada.net/apps/files/files/556657?dir=/hdrfs/public/redrock/plot-photos/annotated-photos "Go to Nextcloud"))
  - Note: Annotations are kept separate from images
- JSON file containing all annotations for that batch
  - Note: These JSON files must be exported from Label Studio

You may, and are encouraged, to do batches so you can have a larger dataset size. You will need to edit the names in the 'batch_crst.py' for this to run properly.
For example, say you have a JSON file called 'march_annotations.json', a directory of the images called 'march_images', and similar naming for april, the section would need to be updated like so:
```python
SOURCES = [
{
    "prefix": "batch1",
    "json_path": "march_annotations.json",
    "img_dir": "march_images",
},
{
    "prefix": "batch2",
    "json_path": "april_annotations.json",
    "img_dir": "april_images",
},
]
```
This assumes the JSON files and the image directories are in the same directory as the script. 
Once updated, one may simply run the script in the command line via:
```bash
python batch_crst.py
```
This will then crop the images so non-annotated portions are taken out, rasterizes the given polygon coordinates into 
an image, and splits the dataset into 80% train, 10% validation, 10% test, and tiles the images into 512 x 512 pixel patches.

## Training the Model

After preparing your dataset with `batch_crst.py`, you can train your model—and run inference—using `segmentation_pipeline.py`. Because the model backbones come pretrained, training is essentially transfer learning. You can choose which of the three architectures (`unet`, `deeplab`, or `segformer`) to train via `--arch`, and customize the other training, path, and tiling parameters as needed.

```bash
python segmentation_pipeline.py [OPTIONS]
```

*(Run `python segmentation_pipeline.py --help` in your terminal to see the built-in summary. Note that `batch_crst.py` does not take CLI flags—edit its paths and settings directly in the `CONFIGURATION` section at the top of the file.)*

### Command-Line Arguments

| Flag | Type / Choices | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode` | `train`, `predict`, `both` | `both` | Run training, inference, or both in sequence. |
| `--arch` | `unet`, `deeplab`, `segformer` | `deeplab` | Segmentation model architecture to use. |
| `--dataset-dir` | `str` | `./dataset_cropped_512` | Path to the tiled dataset directory (must contain `class_map.json`). |
| `--checkpoint-dir` | `str` | `./checkpoints` | Directory where trained model weights are saved. |
| `--output-dir` | `str` | `./predictions` | Directory where inference overlays are saved. |
| `--checkpoint` | `str` | `None` | Specific `.pth` weights file to use in `predict` mode. |
| `--image` | `str` | `None` | Specific image path to run inference on in `predict` mode. |
| `--batch-size` | `int` | `8` | Number of tiles processed per batch. |
| `--epochs` | `int` | `30` | Number of training epochs. |
| `--lr` | `float` | `1e-4` | Optimizer learning rate. |
| `--num-workers` | `int` | `min(8, os.cpu_count() or 4)` | Worker processes for data loading (caps at `8`; falls back to `4` if CPU count is unavailable). |
| `--tile-size` | `int` | `512` | Tile side length in pixels. |
| `--stride` | `int` | `384` | Step size between adjacent tiles in pixels (`384` gives a `128` px overlap with `512` px tiles). |

### Examples

**Run with all defaults (trains and then runs inference):**
```bash
python segmentation_pipeline.py
```

**Train only with a different architecture and hyperparameters:**
```bash
python segmentation_pipeline.py --mode train --arch unet --epochs 50 --batch-size 4 --lr 5e-5
```

**Run inference only on a specific image using a saved checkpoint:**
```bash
python segmentation_pipeline.py --mode predict --checkpoint ./checkpoints/best_model.pth --image path/to/image.jpg --output-dir ./predictions
```

### Runtime Notes

- **Device selection:** Automatically uses CUDA (`cuda`) if available and enables `torch.backends.cudnn.benchmark = True` to optimize fixed-size convolutions; otherwise, it falls back to `cpu`.
- **`class_map.json` is always required:** The script loads `<dataset-dir>/class_map.json` before starting either `train` or `predict` mode. If you only run inference, make sure `--dataset-dir` still points to a directory containing `class_map.json`.
