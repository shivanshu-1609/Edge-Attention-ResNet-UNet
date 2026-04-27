import os
import sys
import torch
import numpy as np
import cv2
import nibabel as nib
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import tempfile
import re

# Add current directory to path for imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from models import ResNetUNet

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & UI SETUP
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BraTS 3D Edge-Aware Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a clean medical UI
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #4CAF50; color: white; }
    .reportview-container .main .block-container { padding-top: 2rem; }
    h1 { color: #1e3d59; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .stAlert { border-radius: 10px; }
    .slice-info { font-weight: bold; color: #d32f2f; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧠 BraTS 3D Medical Segmentation")
st.markdown("### 3D Volumetric Edge-Attention ResNet-UNet v2")
st.info("Upload all 4 NIfTI modalities (.nii or .nii.gz) for a patient. The model will analyze all 155 slices.")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetUNet(num_classes=4, input_channels=4).to(device)
    checkpoint_path = os.path.join(BASE_DIR, "best_model.pth")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        return model, device
    else:
        st.error(f"Checkpoint not found at {checkpoint_path}. Please check the folder.")
        return None, None

model, device = load_model()

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PROCESSING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def normalize_modality(volume):
    """Z-score normalize MRI intensities using only non-zero voxels."""
    volume = volume.astype(np.float32)
    non_zero_mask = volume != 0
    if not np.any(non_zero_mask):
        return volume
    pixels = volume[non_zero_mask]
    mean = pixels.mean()
    std = max(pixels.std(), 1e-8)
    normalized = np.zeros_like(volume, dtype=np.float32)
    normalized[non_zero_mask] = (volume[non_zero_mask] - mean) / std
    return normalized

def get_overlay(base_img, mask, alpha=0.5):
    """Create a colored overlay of the mask on the base image."""
    colors = [
        [0, 0, 0],       # Background
        [255, 0, 0],     # NCR/NET (Red)
        [0, 255, 0],     # ED (Green)
        [255, 255, 0]    # ET (Yellow)
    ]
    
    # Normalize base image for display
    base_min, base_max = base_img.min(), base_img.max()
    base_display = ((base_img - base_min) / (base_max - base_min + 1e-8) * 255).astype(np.uint8)
    base_rgb = cv2.cvtColor(base_display, cv2.COLOR_GRAY2RGB)

    overlay = base_rgb.copy()
    for c in range(1, 4):
        overlay[mask == c] = colors[c]
    
    return cv2.addWeighted(base_rgb, 1 - alpha, overlay, alpha, 0)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR: UPLOAD & SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.header("📁 Volumetric Input")
uploaded_files = st.sidebar.file_uploader(
    "Select all 4 .nii files (T1, T1ce, T2, FLAIR)", 
    type=['nii', 'gz'], 
    accept_multiple_files=True
)

overlay_alpha = st.sidebar.slider("Mask Opacity", 0.0, 1.0, 0.4)

st.sidebar.markdown("---")
st.sidebar.markdown("### Class Legend")
st.sidebar.markdown("🔴 **NCR/NET**: Necrotic Core")
st.sidebar.markdown("🟢 **ED**: Peritumoral Edema")
st.sidebar.markdown("🟡 **ET**: Enhancing Tumor")

# ─────────────────────────────────────────────────────────────────────────────
# FILE HANDLING & INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

if uploaded_files:
    if len(uploaded_files) < 4:
        st.warning(f"Found {len(uploaded_files)} files. Please upload all 4 modalities.")
    else:
        # Match modalities
        files_dict = {}
        for f in uploaded_files:
            name = f.name.lower()
            if 't1ce' in name: files_dict['t1ce'] = f
            elif 't1' in name: files_dict['t1'] = f
            elif 't2' in name: files_dict['t2'] = f
            elif 'flair' in name: files_dict['flair'] = f
        
        missing = [m for m in ['t1', 't1ce', 't2', 'flair'] if m not in files_dict]
        
        if missing:
            st.error(f"Could not identify modalities for: {', '.join(missing)}. Please rename files to include modality name (e.g., patient_flair.nii).")
        else:
            st.success("All modalities identified. Loading volumes...")
            
            try:
                # Load volumes into temp files for Nibabel
                volumes = {}
                for m, f in files_dict.items():
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.nii' + ('.gz' if f.name.endswith('.gz') else '')) as tmp:
                        tmp.write(f.getvalue())
                        tmp_path = tmp.name
                    vol = nib.load(tmp_path).get_fdata()
                    volumes[m] = normalize_modality(vol)
                    os.unlink(tmp_path)
                
                # Verify shapes
                shape = volumes['flair'].shape
                num_slices = shape[2]
                st.write(f"Volume Shape: {shape[0]}x{shape[1]}x{shape[2]}")
                
                # Perform Inference on all slices
                @st.cache_data(show_spinner=False)
                def run_volumetric_inference(_model, _volumes, _num_slices):
                    results = []
                    tumor_slices = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i in range(_num_slices):
                        status_text.text(f"Processing Slice {i+1}/{_num_slices}...")
                        # Stack modalities [4, H, W]
                        slice_data = np.stack([
                            cv2.resize(_volumes['t1'][:, :, i], (192, 192)),
                            cv2.resize(_volumes['t1ce'][:, :, i], (192, 192)),
                            cv2.resize(_volumes['t2'][:, :, i], (192, 192)),
                            cv2.resize(_volumes['flair'][:, :, i], (192, 192))
                        ], axis=0)
                        
                        input_tensor = torch.from_numpy(slice_data).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            logits, lateral_edge = _model(input_tensor)
                            pred_mask = torch.argmax(torch.softmax(logits, dim=1), dim=1)[0].cpu().numpy()
                            edge_prob = torch.sigmoid(lateral_edge)[0, 0].cpu().numpy()
                        
                        # Resize pred_mask back to original HxW if needed, 
                        # but for display we use the 192x192 version of FLAIR too
                        
                        has_tumor = np.any(pred_mask > 0)
                        results.append({
                            'mask': pred_mask,
                            'edge': edge_prob,
                            'has_tumor': has_tumor
                        })
                        if has_tumor:
                            tumor_slices.append(i)
                        
                        progress_bar.progress((i + 1) / _num_slices)
                    
                    status_text.empty()
                    progress_bar.empty()
                    return results, tumor_slices

                all_results, tumor_indices = run_volumetric_inference(model, volumes, num_slices)
                
                # ─────────────────────────────────────────────────────────────────────
                # DISPLAY RESULTS
                # ─────────────────────────────────────────────────────────────────────
                
                st.markdown("---")
                col_ctrl, col_stats = st.columns([2, 1])
                
                with col_stats:
                    st.subheader("📊 Volume Statistics")
                    st.metric("Total Slices", num_slices)
                    st.metric("Slices with Tumor", len(tumor_indices))
                    if tumor_indices:
                        st.write(f"Tumor Range: Slices {min(tumor_indices)} to {max(tumor_indices)}")
                    
                    if tumor_indices:
                        st.write("### 🚨 Tumor Detected In:")
                        # Display list of tumor slices in a scrollable area
                        tumor_list = ", ".join([str(i) for i in tumor_indices])
                        st.caption(tumor_list)

                with col_ctrl:
                    st.subheader("🖼️ Slice Viewer")
                    selected_slice = st.slider("Select Slice", 0, num_slices - 1, num_slices // 2)
                    
                    # Navigation buttons for tumor slices
                    c1, c2, c3 = st.columns(3)
                    if tumor_indices:
                        if c1.button("⬅️ Previous Tumor Slice"):
                            prev_slices = [i for i in tumor_indices if i < selected_slice]
                            if prev_slices: selected_slice = prev_slices[-1]
                        if c3.button("Next Tumor Slice ➡️"):
                            next_slices = [i for i in tumor_indices if i > selected_slice]
                            if next_slices: selected_slice = next_slices[0]
                    
                # Visuals
                res = all_results[selected_slice]
                flair_slice = cv2.resize(volumes['flair'][:, :, selected_slice], (192, 192))
                
                v1, v2, v3 = st.columns(3)
                with v1:
                    st.image(flair_slice, caption=f"FLAIR (Slice {selected_slice})", use_container_width=True, clamp=True)
                with v2:
                    overlay_img = get_overlay(flair_slice, res['mask'], alpha=overlay_alpha)
                    st.image(overlay_img, caption="Segmentation Overlay", use_container_width=True)
                with v3:
                    edge_vis = plt.cm.hot(res['edge'])[:, :, :3]
                    st.image(edge_vis, caption="Edge Attention Map", use_container_width=True)
                
                if res['has_tumor']:
                    st.markdown(f"<p class='slice-info'>⚠️ Tumor present in this slice.</p>", unsafe_allow_html=True)
                else:
                    st.markdown("<p style='color: gray;'>No tumor detected in this slice.</p>", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error processing volumes: {e}")
                st.exception(e)

else:
    st.warning("Please upload the 4 NIfTI files to begin analysis.")
    st.image("https://via.placeholder.com/1200x400.png?text=Waiting+for+Volumetric+Input...", use_container_width=True)

st.markdown("---")
st.caption("Developed for BraTS 2021 Segmentation | Edge-Aware ResNet-UNet v2 | 3D Volumetric Analysis")
