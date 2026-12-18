# PAG-SR：Prior-Aware Guided Super-Resolution for Digital Elevation Models

PyTorch implementation of **PAG-SR**, a prior-aware guided super-resolution method for digital elevation models (DEMs). PAG-SR progressively fuses a spatially continuous elevation residual prior derived from SRTM DEM and ICESat-2/ATL08 elevations with EDSR backbone features to reconstruct high-resolution terrain and fill gaps in the HMA 8-m DEM across the Qilian Mountains.

## Repository Structure

```text
PAG-SR/
├── datasets/            # Data preprocessing utilities
├── PAGSR_PRPF_model.py  # PAG-SR architecture and progressive residual prior fusion
├── README.md            # Installation, data preparation, and usage
├── test_pagsr.py        # Model testing and evaluation
└── train_pagsr.py       # Model training
```

## Environment

| Component | Version |
| --- | --- |
| Operating system | Windows |
| Python | 3.10.19 |
| PyTorch | 2.11.0.dev20260105+cu128 |
| TorchVision | 0.25.0.dev20260105+cu128 |
| CUDA (PyTorch build) | 12.8 |
| NumPy | 1.23.1 |
| scikit-image | 0.19.3 |
| Matplotlib | 3.5.2 |
| tqdm | 4.65.2 |

## Recommended Minimal Installation

```bash
conda create -n pagsr python=3.10
conda activate pagsr
pip install torch torchvision torchaudio
pip install numpy rasterio scikit-image matplotlib tqdm
```

## Data Preparation

Download the datasets and trained model checkpoints from [Figshare](https://doi.org/10.6084/m9.figshare.35238718). Extract the dataset archive for the desired upscaling factor (3× or 4×) and set `--data_root` to the folder containing `train/`, `val/`, and `test/`.
Organize the dataset as follows:

```text
path/to/your/dataset/
├── train/
│   ├── hr/        # High-resolution reference DEMs
│   ├── lr/        # Low-resolution input DEMs
│   └── residual/  # Elevation residual priors
├── val/
│   ├── hr/
│   ├── lr/
│   └── residual/
└── test/
    ├── hr/
    ├── lr/
    └── residual/
```

For each sample, the low-resolution DEM, high-resolution reference DEM, and elevation residual prior should cover the same geographic area.

## Data Configuration

In `train_pagsr.py`, update the training and validation paths to point to the `train/` and `val/` folders, respectively. In `test_pagsr.py`, update the test paths to point to the `test/` folder. Use the corresponding `hr/`, `lr/`, and `residual/` subfolders for each split.


## Training

Run the following command from the repository root in PowerShell. Replace `path/to/your/dataset` with your dataset root.

```powershell
python .\train_pagsr.py `
  --data_root "path/to/your/dataset" `
  --save_path "results/pagsr_prpf_x4" `
  --scale 4 `
  --n_resblocks 32 `
  --n_feats 64 `
  --batch_size 8 `
  --epoch_max 200 `
  --lr 1e-4 `
  --lr_decay_step 60 120 180 `
  --lr_decay_gamma 0.6 `
  --residual_l1_loss_weight 1.0 `
  --residual_loss_domain norm `
  --norm_mode_lrhr hr_minmax `
  --norm_mode_residual minmax `
  --num_workers 0 `
  --device cuda
```

## Evaluation

Run the commands from the repository root in PowerShell. For each experiment, replace path/to/your/dataset with the corresponding dataset root and path/to/your/best_x3.pth or path/to/your/best_x4.pth with the path to the corresponding downloaded model checkpoint.

### 3× Same-Source Reconstruction (90 m to 30 m)

```powershell
python .\test_pagsr.py `
  --model_path "path/to/your/best_x3.pth" `
  --data_root "path/to/your/dataset" `
  --split test `
  --batch_size 8 `
  --num_workers 0 `
  --device cuda `
  --pixel_size_x 30 `
  --pixel_size_y 30 `
  --z_factor 1.0
```

### 4× Cross-Source Reconstruction (32 m to 8 m)

```powershell
python .\test_pagsr.py `
  --model_path "path/to/your/best_x4.pth" `
  --data_root "path/to/your/dataset" `
  --split test `
  --batch_size 8 `
  --num_workers 0 `
  --device cuda `
  --pixel_size_x 8 `
  --pixel_size_y 8 `
  --z_factor 1.0
```
