# Edge-Attention ResNet-UNet v2

This repository contains the code for **Edge-Aware Medical Image Segmentation** on the BraTS dataset, featuring a ResNet-based UNet with an integrated Edge Attention branch.

## 🚀 Deployment (Streamlit App)
The root directory is configured for immediate deployment to **Streamlit Cloud**, **Vercel**, or **Hugging Face Spaces**.

- **Entry Point**: `app.py`
- **Model**: `best_model.pth` (Stored via Git LFS)
- **Features**: 
  - Multi-modality MRI upload (T1, T1ce, T2, FLAIR).
  - Real-time tumor segmentation prediction.
  - Interactive Edge Attention map visualization.
  - Pixel-wise region analysis.

### Local Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🏗️ Project Structure
- `app.py`: Main Streamlit application.
- `best_model.pth`: Pre-trained model weights.
- `models/`: Architecture implementation (Shared).
- `training/`: Full training pipeline, preprocessing scripts, and evaluation metrics.
  - `training/train_brats.py`: Training entry point.
  - `training/preprocess_brats_2d.py`: Data preparation.
- `requirements.txt`: Combined dependencies for both app and training.

---

## 📈 Training Details
For detailed instructions on how to train the model from scratch, please refer to the documentation in the `training/` directory.

## 🔗 Repository
[https://github.com/shivanshu-1609/Edge-Attention-ResNet-UNet](https://github.com/shivanshu-1609/Edge-Attention-ResNet-UNet)
