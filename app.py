#!/usr/bin/env python3
"""
Lip-ka - Deep Learning Lip Reading Demo
3D CNN + Bidirectional LSTM trained on GRID Corpus
Performance: WER 4.6%, CER 1.9%
"""

import streamlit as st
import sys
import os
import torch
import random
import cv2
import tempfile
import subprocess

# Add VIPL LipNet to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'vipl_lipnet'))
from demo import *

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_PATH = os.path.join(SCRIPT_DIR, "vipl_lipnet/pretrain/LipNet_overlap_loss_0.07664558291435242_wer_0.04644484056248762_cer_0.019676921477851092.pt")
DATASET_DIR = os.path.join(SCRIPT_DIR, "sample_videos")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Lip-ka - Lip Reading AI",
    page_icon="👄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("👄 Lip-ka - Lip Reading AI")
st.markdown("### 3D CNN + Bidirectional LSTM Model trained on GRID Corpus")
st.markdown(f"**Performance:** WER: 4.6% | CER: 1.9% | Device: {DEVICE.upper()}")

# ============================================================================
# LOAD MODEL
# ============================================================================
@st.cache_resource
def load_model():
    """Load the VIPL LipNet model"""
    with st.spinner("Loading model..."):
        model = LipNet()
        model = model.to(DEVICE)

        pretrained_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)

        model.eval()
    return model

def load_alignment(video_path):
    """Load ground truth from alignment file"""
    align_path = video_path.replace('.mpg', '.align')

    if not os.path.exists(align_path):
        return None

    with open(align_path) as f:
        tokens = [line.split()[2] for line in f if len(line.split()) >= 3 and line.split()[2] != 'sil']

    return ' '.join(tokens)

def convert_video_for_preview(video_path):
    """Convert video to H.264 MP4 for browser preview"""
    import imageio_ffmpeg
    import subprocess

    mp4_path = video_path.rsplit('.', 1)[0] + '_preview.mp4'

    if os.path.exists(mp4_path):
        return mp4_path

    try:
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_path,
            '-i', video_path,
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-y',
            mp4_path
        ]

        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return mp4_path
    except:
        return video_path

def show_video_preview(video_path):
    """Display video preview using H.264 MP4"""
    # Check for pre-converted H.264 MP4 version
    mp4_path = video_path.rsplit('.', 1)[0] + '.mp4'

    if not os.path.exists(mp4_path):
        # Convert on-the-fly for uploaded files
        mp4_path = convert_video_for_preview(video_path)

    try:
        # Read video file as bytes and display
        with open(mp4_path, 'rb') as video_file:
            video_bytes = video_file.read()
            st.video(video_bytes)
    except Exception as e:
        st.warning(f"Video preview unavailable: {str(e)}")

def predict_video(model, video_path):
    """Make prediction on a video"""
    # Load and process video
    video, img_p = load_video(video_path)

    # Get prediction
    with torch.no_grad():
        y = model(video[None,...].to(DEVICE))
        txt = ctc_decode(y[0])
        prediction = txt[-1]  # Get final prediction

    # Cleanup
    shutil.rmtree(img_p, ignore_errors=True)

    return prediction

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("📊 Model Info")
    st.markdown("""
    **Lip-ka** - Deep Learning Lip Reading

    **Architecture:**
    - 3D CNN for spatial-temporal features
    - Bidirectional LSTM for sequence modeling
    - CTC loss for alignment-free training

    **Training Dataset:**
    - GRID Corpus audio-visual speech database
    - Single speaker (s1)
    - Structured sentence format
    """)

    st.divider()

    st.markdown(f"**Device:** {DEVICE.upper()}")
    st.markdown("**Sample Videos:** 20 GRID Corpus videos")

# ============================================================================
# MAIN APP
# ============================================================================

# Load model
model = load_model()
st.success("✅ Model loaded successfully!")

# Get available videos
video_files = [f for f in os.listdir(DATASET_DIR) if f.endswith('.mpg')]
video_files.sort()

st.markdown("---")

# Mode selection
mode = st.radio(
    "Choose mode:",
    ["📁 Test with Dataset Samples", "📤 Upload Your Own Video"],
    horizontal=True
)

st.markdown("---")

if mode == "📁 Test with Dataset Samples":
    st.subheader("🎬 Test with GRID Corpus Samples")

    col1, col2 = st.columns([2, 1])

    with col1:
        if st.button("🎲 Random Sample", type="secondary"):
            selected_video = random.choice(video_files)
            st.session_state['selected_video'] = selected_video

        if 'selected_video' not in st.session_state:
            st.session_state['selected_video'] = video_files[0]

        selected_video = st.selectbox(
            "Or select a specific video:",
            video_files,
            index=video_files.index(st.session_state.get('selected_video', video_files[0]))
        )

    with col2:
        st.info(f"**Selected:** {selected_video}")

    # Show video preview
    video_path = os.path.join(DATASET_DIR, selected_video)
    show_video_preview(video_path)

    if st.button("▶️ Run Prediction", type="primary"):
        st.markdown(f"**Processing:** `{selected_video}`")

        # Load ground truth
        ground_truth = load_alignment(video_path)

        with st.spinner("🔄 Processing video and detecting faces..."):
            try:
                prediction = predict_video(model, video_path)

                # Display results
                st.markdown("---")
                st.subheader("📊 Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Ground Truth:**")
                    if ground_truth:
                        st.success(f"🎯 {ground_truth}")
                    else:
                        st.info("N/A")

                with col2:
                    st.markdown("**Prediction:**")
                    st.info(f"🤖 {prediction}")

                # Calculate similarity
                if ground_truth:
                    from difflib import SequenceMatcher
                    similarity = SequenceMatcher(None, ground_truth.lower(), prediction.lower()).ratio()

                    st.markdown("---")
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Similarity", f"{similarity * 100:.1f}%")

                    with col2:
                        if similarity > 0.9:
                            st.success("✅ Excellent match!")
                        elif similarity > 0.7:
                            st.warning("⚠️ Good match")
                        else:
                            st.error("❌ Needs improvement")

                    with col3:
                        gt_words = ground_truth.lower().split()
                        pred_words = prediction.lower().split()
                        correct_words = sum(1 for i, w in enumerate(pred_words) if i < len(gt_words) and w == gt_words[i])
                        word_acc = correct_words / max(len(gt_words), 1) * 100
                        st.metric("Word Accuracy", f"{word_acc:.0f}%")

            except Exception as e:
                st.error(f"❌ Error processing video: {str(e)}")

else:
    st.subheader("📤 Upload Your Own Video")

    st.warning("⚠️ **Note:** For best results, use videos with:")
    st.markdown("""
    - Clear frontal face view
    - Good lighting
    - Clear lip movements
    - Similar to GRID corpus format (single speaker, close-up)
    """)

    uploaded_file = st.file_uploader(
        "Drop your video file here or click to browse",
        type=['mpg', 'mp4', 'avi', 'mov'],
        help="Supported formats: MPG, MP4, AVI, MOV"
    )

    if uploaded_file is not None:
        st.success(f"✅ File uploaded: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name

        # Show video preview
        show_video_preview(video_path)

        if st.button("▶️ Run Prediction", type="primary"):
            st.markdown(f"**Processing:** `{uploaded_file.name}`")

            with st.spinner("🔄 Processing video and detecting faces..."):
                try:
                    prediction = predict_video(model, video_path)

                    # Cleanup
                    try:
                        os.unlink(video_path)
                    except:
                        pass

                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Results")

                    st.markdown("**Prediction:**")
                    st.info(f"🤖 {prediction}")

                    st.info("""
                    **Note:** Uploaded videos may have lower accuracy because:
                    - Model is trained specifically on GRID corpus format
                    - Different lighting/angles affect performance
                    - Speaker and environment differences
                    """)

                except Exception as e:
                    st.error(f"❌ Error processing video: {str(e)}")
                    try:
                        if os.path.exists(video_path):
                            os.unlink(video_path)
                    except:
                        pass

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
    <p><b>Lip-ka</b> - Deep Learning Lip Reading Model</p>
    <p>3D CNN + Bidirectional LSTM | Trained on GRID Corpus | WER: 4.6% | CER: 1.9%</p>
</div>
""", unsafe_allow_html=True)
