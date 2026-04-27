# EA-ResNetUNet v2 — Edge-Attention ResNet-UNet with Decoder Attention

## 🔥 What Changed from v1 (ea+unet)

| Problem (v1) | Fix (v2) |
|---|---|
| Edge was ONLY an output | Edge is now also an **attention map inside the decoder** at every stage |
| Only 2 skips saved (block1, root) | Now saves **3 skips** (block2, block1, root) — fixes channel mismatch |
| CNN edge predictions were faint | Strong edge supervision + decoder attention forces the branch to learn |

## Architecture

```
Input [B, 4, H, W]
    │
    ▼
 ResNet v2 Encoder
    ├── root    → skip1 [B, 64, H/2,  W/2 ]
    ├── block1  → skip2 [B,256, H/4,  W/4 ]  ← EdgeAttentionBranch reads this
    ├── block2  → skip3 [B,512, H/8,  W/8 ]  ← NEW: now saved as skip
    └── block3  → bottleneck [B,1024, H/16, W/16]
                                          ↕ (parallel, read-only)
 EdgeAttentionBranch ← block1 features
    └── lateral_edge [B, 1, H, W]  (full res, raw logit)
                                          │
                                          ▼ (attention used here)
 DecoderCup ← bottleneck + skips + lateral_edge
    ├── stage0: upsample + block2_skip → x * σ(edge)
    ├── stage1: upsample + block1_skip → x * σ(edge)
    ├── stage2: upsample + root_skip   → x * σ(edge)
    └── stage3: upsample (no skip)     → x * σ(edge)
                                          │
 SegmentationHead [B, num_classes, H, W]
```

## Training Loss

```
total_loss = 0.5 × CrossEntropy(logits, gt)
           + 0.5 × DiceLoss(logits, gt)
           + 0.3 × EdgeBCEDiceLoss(lateral_edge, edge_target)
```

`edge_target` = morphological boundary of the GT mask (GPU-native, no OpenCV)

## Quick Start

### 1. Preprocess (if raw 3D data)
```powershell
python preprocess_brats_2d.py --root_path "../../BraTS2021_Training_Data"
```

### 2. Train
```powershell
python train_brats.py
# Or with custom settings:
python train_brats.py --max_epochs 150 --base_lr 0.005 --img_size 256
```

### 3. Inference
```powershell
python test_brats.py --save_edge_maps true
```

### 4. Evaluation
```powershell
python evaluation_metrics/evaluate_metrics.py
```

## Files

| File | Purpose |
|---|---|
| `networks/EA_resnet_decoder.py` | **Model v2** — encoder + edge branch + decoder with attention |
| `trainer_brats.py` | Training loop, loss functions, checkpointing |
| `train_brats.py` | Entry point (CLI arguments + model init) |
| `test_brats.py` | Inference + edge map visualization |
| `dataset_brats.py` | Dataset loader (raw 3D or preprocessed 2D) |
| `visualize.py` | Plotting utilities |
| `performance_profile.py` | Auto-detect batch size and worker count |
| `preprocess_brats_2d.py` | Convert raw 3D NIfTI → 2D .npy slices |
| `metrics_multiclass.py` | Metric computation (Dice, HD95, IoU, etc.) |

## Key Concepts for Your Guide

1. **Edge Attention Channel**: `lateral_edge` is computed by `EdgeAttentionBranch`
   from `block1` features (256ch). It is a **learnable** 1-channel boundary map.

2. **Used inside decoder**: `sigmoid(lateral_edge)` is resized and multiplied
   into the decoder at EVERY stage. This is the **real edge attention**.

3. **Edge loss**: `BCEWithLogitsLoss + Dice` on `(lateral_edge, edge_target)`
   supervises the branch to actually learn boundaries.

4. **Canny(mask) role**: Used only in `dataset_brats.py` for **visualization**
   and in the v1 analysis notebook. NOT used at training time.
   At training time, `extract_edge_from_mask()` (morphological erosion on GPU)
   provides the boundary GT.

## Expected Improvement Over v1

- ✅ Sharper tumor boundaries (edge attention forces boundary focus)
- ✅ Better Dice on foreground classes (especially ED boundary)
- ✅ CNN edge predictions become visible (proper supervision + decoder routing)
- ✅ Less blurry interiors (skip channel mismatch is fixed)
