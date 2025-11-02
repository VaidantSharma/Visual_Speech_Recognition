# Quick Setup Guide

## For GitHub Repository Owners

### Pushing to GitHub

1. Navigate to the project directory:
```bash
cd lip_reading_demo_github
```

2. Initialize git repository (if not already done):
```bash
git init
```

3. Add all files:
```bash
git add .
```

4. Commit the files:
```bash
git commit -m "Initial commit: Lip Reading AI Demo with VIPL LipNet"
```

5. Add your GitHub remote:
```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

6. Push to GitHub:
```bash
git push -u origin main
```

**Note**: The repository includes large files:
- Model weights: ~200MB (vipl_lipnet/pretrain/)
- Sample videos: ~8.4MB (sample_videos/)

Consider using Git LFS (Large File Storage) for the model weights:
```bash
git lfs install
git lfs track "*.pt"
git lfs track "*.pth"
git add .gitattributes
git commit -m "Configure Git LFS"
```

## For Users Cloning the Repository

### Installation Steps

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the demo:
```bash
streamlit run app.py
```

5. Open your browser to `http://localhost:8501`

### First Run Notes

- Face detection models will be downloaded automatically (~180MB)
- This happens only on first run
- Requires internet connection for initial setup

## System Requirements

### Minimum Requirements
- Python 3.7+
- 4GB RAM
- CPU: Any modern processor

### Recommended Requirements
- Python 3.8+
- 8GB+ RAM
- CUDA-capable GPU (NVIDIA)
- 2GB+ disk space (for models and cache)

## Testing the Demo

### Quick Test with Sample Videos

1. Launch the app: `streamlit run app.py`
2. Select "Test with Dataset Samples"
3. Click "Random Sample" or select a specific video
4. Watch the video preview
5. Click "Run Prediction"
6. View results and accuracy metrics

### Testing with Your Own Videos

1. Select "Upload Your Own Video"
2. Drag and drop a video file (MPG, MP4, AVI, MOV)
3. Watch the preview
4. Click "Run Prediction"
5. View lip reading results

**Best Results**: Use videos with clear frontal faces, good lighting, and clear lip movements.

## Troubleshooting

### Common Issues

**1. Module Import Errors**
```bash
pip install --upgrade -r requirements.txt
```

**2. CUDA/GPU Not Detected**
- App automatically falls back to CPU
- For GPU support, install PyTorch with CUDA:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**3. Video Preview Not Working**
- Ensure OpenCV is installed: `pip install opencv-python`
- Try using a different video format

**4. Face Detection Models Not Downloading**
- Ensure internet connection
- Check firewall settings
- Models download to `~/.cache/torch/hub/checkpoints/`

## File Structure

```
lip_reading_demo_github/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Main documentation
├── SETUP.md                   # This file
├── .gitignore                # Git ignore rules
├── sample_videos/            # 20 GRID corpus samples
│   ├── *.mpg                 # Video files
│   └── *.align               # Ground truth alignments
└── vipl_lipnet/              # VIPL LipNet model
    ├── model.py              # Model architecture
    ├── demo.py               # Demo utilities
    ├── dataset.py            # Dataset handling
    └── pretrain/             # Pre-trained weights
        └── LipNet_*.pt       # Model checkpoint
```

## Performance Optimization

### For CPU-only Systems
- Reduce batch size in model configuration
- Use smaller video resolutions
- Expect 5-10x slower processing

### For GPU Systems
- Ensure CUDA is properly installed
- Monitor GPU memory usage
- Processing is 5-10x faster than CPU

## Support

For issues, bugs, or feature requests:
1. Check existing issues on GitHub
2. Create a new issue with:
   - System information (OS, Python version)
   - Error messages
   - Steps to reproduce

## License

This project uses VIPL LipNet. Please refer to the original repository for license terms:
https://github.com/VIPL-Audio-Visual-Speech-Understanding/LipNet-PyTorch
