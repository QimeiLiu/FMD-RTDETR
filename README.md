# FMD-RTDETR

Official implementation of **FMD-RTDETR**, an end-to-end deep learning model for
epithelial cell detection and quantification of positively expressing cells in
multichannel immunofluorescence (mIF) images.

The model is built upon [Ultralytics RT-DETR](https://github.com/ultralytics/ultralytics)
and introduces three customized components:

- **HRFP** — a feature-refinement block based on structurally re-parameterizable
  Conv3XC units, whose training-time convolutional branches are fused into
  equivalent single convolutions for deployment.
- **CFC (CFC_CRB)** — a context-focused cross-position attention module.
- **SFC (SFC_G2)** — a spatial feature-calibration module with deformable alignment.

## 1. Environment Setup

Recommended: **Python 3.10**, CUDA 11.8 (verified on an NVIDIA RTX 3090).

```bash
# 1) Create and activate a virtual environment
python -m venv venv
# Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 2) Install PyTorch (GPU, CUDA 11.8)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# 3) Install the remaining dependencies
pip install -r requirements.txt
```

For a CPU-only run (structure/parameter verification only), install the CPU wheel:

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
```

## 2. Dataset Preparation

The FSBEC dataset is publicly available at https://doi.org/10.57760/sciencedb.19181.

Arrange the dataset in the Ultralytics layout under the `dataset/` directory. Running
`dataset/split_data.py` splits the images and labels into train/val sets (there is no
independent test set):

```
code_root/
└── dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

Then update the paths in `dataset/dataset.yaml` (the number of classes `nc` and class
names should match your data):

```yaml
train: dataset/images/train
val: dataset/images/val
nc: 4
names: ["R-EPcell", "G-EPcell", "Neg-EPcell", "Db-EPcell"]
```

## 3. Training

The model configuration is `ultralytics/cfg/models/rt-detr/FMD-RTDETR.yaml`.

```bash
python train.py
```

Key defaults in `train.py`: `imgsz=640`, `epochs=200`, `batch=8`, `workers=4`,
`device=0`. The best checkpoint is saved to `runs/<name>/weights/best.pt`.

## 4. Inference

Place the images to be detected in a folder and run `detect.py` (adjust the source
path inside the script). Results are written under the runs/detect output directory.

```bash
python detect.py
```

## License

This project is released under the AGPL-3.0 license, consistent with Ultralytics.
