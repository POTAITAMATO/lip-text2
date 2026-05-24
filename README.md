# Lip-Text2 — English Lip-Reading Recognition System

A deep learning-based lip-reading system that recognizes spoken English words from video. Uses a **3D CNN + Bi-LSTM + Attention** architecture trained on the **GRID dataset**.

## Features

- **Video Upload**: Upload a short video clip (1–3s) of someone speaking a word
- **Webcam Recording**: Record yourself speaking via the browser and get real-time recognition
- **Word List**: Recognizes 16 common English words from the GRID dataset
- **Confidence Scoring**: Displays Top-5 predictions with confidence bars
- **Camera Diagnostics**: Built-in camera and face-detection troubleshooting

## Recognized Words

| Word | Word | Word | Word |
|------|------|------|------|
| bin | lay | place | set |
| blue | green | red | white |
| again | now | please | soon |
| one | two | three | four |

## Architecture

```
Input Video → Face Detection (dlib) → Lip ROI Crop → 3D CNN → Bi-LSTM → Attention → Classification
```

- **Face Detection**: dlib 68-point landmark predictor with CLAHE enhancement, inter-frame tracking, and multi-scale fallback
- **Visual Frontend**: 4-layer 3D CNN with BatchNorm and MaxPooling
- **Temporal Model**: Bidirectional LSTM with attention pooling over time
- **Training**: Label smoothing, AdamW optimizer, cosine annealing / ReduceLROnPlateau, data augmentation

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- dlib (face landmark predictor, ~100MB model auto-downloaded on first run)
- FFmpeg (for video processing in the web app)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/lip-text2.git
cd lip-text2

pip install -r requirements.txt
```

### Usage

```bash
# Generate sample data for testing
python run.py prepare

# Train the model
python run.py train

# Launch web interface
python run.py app

# Predict from a video file
python run.py video path/to/video.mp4

# Full pipeline: prepare → train → app
python run.py all
```

### GRID Dataset

For real training, download the GRID corpus and place it in `data/grid/`. The dataset can be obtained from:
- [GRID Corpus](https://www.sheffield.ac.uk/dcs/research/projects/grid) (University of Sheffield)

Run data preparation:
```bash
python data/prepare_grid.py --speaker 1 --samples-per-word 80
```

## Project Structure

```
lip-text2/
├── app/                  # Gradio web interface
├── src/                  # Core modules
│   ├── model.py          # 3D CNN + Bi-LSTM + Attention
│   ├── dataset.py        # PyTorch Dataset, augmentation, data loaders
│   ├── preprocessing.py  # Face detection & lip ROI extraction (dlib)
│   ├── train.py          # Training pipeline with label smoothing
│   └── predict.py        # Inference engine
├── data/                 # Dataset storage
├── config.py             # Hyperparameters & configuration
├── run.py                # CLI entry point
├── requirements.txt      # Dependencies
└── continue_training.py  # Resume training from checkpoint
```

## License

MIT
