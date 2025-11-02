# Lip Reading AI Demo

Interactive web application for automated lip reading using the state-of-the-art VIPL LipNet model.

## Features

- **State-of-the-art Performance**: WER 4.6%, CER 1.9% on GRID Corpus
- **Video Preview**: Watch videos directly in the browser
- **Dual Mode Interface**:
  - Test with 20 pre-loaded GRID Corpus samples
  - Upload your own videos (MPG, MP4, AVI, MOV)
- **Real-time Predictions**: Get instant lip reading predictions
- **Ground Truth Comparison**: Compare predictions with actual text
- **Similarity Metrics**: View similarity scores and word accuracy

## Model Architecture

- **Base Model**: VIPL LipNet (PyTorch)
- **Architecture**: 3D CNN + Bidirectional LSTM
- **Training Dataset**: GRID Corpus (overlapped speakers)
- **Decoding**: CTC (Connectionist Temporal Classification)

## Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended)
- pip

### Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd lip_reading_demo_github
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. The model weights and sample videos are included in the repository (download may take some time on first clone due to file sizes).

## Usage

### Running the Demo

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### Testing with Sample Videos

1. Select "Test with Dataset Samples" mode
2. Choose a video from the dropdown or click "Random Sample"
3. Watch the video preview
4. Click "Run Prediction" to see the lip reading results

### Uploading Your Own Videos

1. Select "Upload Your Own Video" mode
2. Drag and drop or browse for a video file (MPG, MP4, AVI, MOV)
3. Watch the video preview
4. Click "Run Prediction" to analyze your video

**Note**: Best results are achieved with:
- Clear frontal face view
- Good lighting conditions
- Clear lip movements
- Similar format to GRID corpus (single speaker, close-up)

## Project Structure

```
lip_reading_demo_github/
├── app.py                  # Main Streamlit application
├── vipl_lipnet/           # VIPL LipNet model code
│   ├── model.py           # Model architecture
│   ├── demo.py            # Demo utilities
│   ├── dataset.py         # Dataset handling
│   └── pretrain/          # Pre-trained model weights
├── sample_videos/         # 20 GRID Corpus sample videos
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Technical Details

### Model Performance (GRID Corpus)

- **Word Error Rate (WER)**: 4.6%
- **Character Error Rate (CER)**: 1.9%

### Video Processing Pipeline

1. Face detection using face_alignment library
2. Lip region extraction and normalization
3. Spatial-temporal feature extraction (3D CNN)
4. Sequence modeling (Bidirectional LSTM)
5. CTC decoding to text

### Supported Video Formats

- MPG (MPEG-1)
- MP4 (H.264/MPEG-4)
- AVI
- MOV

Videos are automatically converted to MP4 for browser preview using OpenCV.

## Performance Notes

- **GPU**: Significantly faster processing (recommended)
- **CPU**: Slower but functional
- First run downloads face detection models (~180MB)
- Video conversion for preview may take a few seconds

## Acknowledgments

- **VIPL LipNet**: [GitHub Repository](https://github.com/VIPL-Audio-Visual-Speech-Understanding/LipNet-PyTorch)
- **GRID Corpus**: University of Sheffield audio-visual speech corpus

## License

This project uses VIPL LipNet which is subject to its original license terms.

## Troubleshooting

### Video Preview Not Showing
- Ensure OpenCV is properly installed: `pip install opencv-python`
- Check video file is not corrupted
- Try a different video format

### Prediction Errors
- Ensure face is clearly visible and frontal
- Check lighting conditions
- Verify video quality and resolution
- For best results, use videos similar to GRID corpus format

### CUDA/GPU Issues
- The app automatically falls back to CPU if CUDA is unavailable
- Ensure PyTorch is installed with CUDA support for GPU acceleration

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
