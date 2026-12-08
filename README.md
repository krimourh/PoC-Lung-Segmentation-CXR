# PoC-Lung-Segmentation-CXR
Official 5-fold OOF training &amp; evaluation code for NCAIRA 2026 Paper ID 26
# Comparative Analysis of Attention-Guided and Evolutionary Lightweight Networks for Point-of-Care Lung Segmentation in Chest X-Rays (NCAIRA 2026)

Official repository containing leak-free 5-fold Out-of-Fold (OOF) training and evaluation pipelines (`512x512`, `seed=42`) for:
- **Paradigm A (`SE-UNet3+`)**: `paradigm_a_se_unet3plus.py` & `evaluate_se_unet3plus.py`
- **Paradigm B (`LGC-UNet`)**: `paradigm_b_lgc_unet.py` & `evaluate_lgc_unet.py`

## Requirements
```bash
pip install tensorflow albumentations opencv-python scikit-learn scipy pandas tqdm matplotlib
