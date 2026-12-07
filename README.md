# PAG-SR：Prior-Aware Guided Super-Resolution for Digital Elevation Models

PyTorch implementation of **PAG-SR**, a prior-aware guided super-resolution method for digital elevation models (DEMs). PAG-SR progressively fuses a spatially continuous elevation residual prior derived from SRTM DEM and ICESat-2/ATL08 elevations with EDSR backbone features to reconstruct high-resolution terrain and fill gaps in the HMA 8-m DEM across the Qilian Mountains.

##  Repository Structure

```text
PAG-SR/
├── pag_sr.py           # EDSR backbone and four-stage residual prior fusion
├── generate_prior.py   # XGBoost-based elevation residual prior generation
├── train.py            # Model training and validation
├── test.py             # DEM reconstruction and accuracy evaluation
└── README.md           # Installation, data preparation, and usage
```

