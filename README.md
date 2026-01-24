# YOLOv8 Instance Segmentation Pipeline

A production-ready instance segmentation pipeline using YOLOv8 for real-time object detection and segmentation on images and videos.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🌟 Features

- ✅ **Auto-downloading models** - No manual weight downloads
- ✅ **Real-time segmentation** - 50+ FPS on GPU
- ✅ **80 COCO classes** - People, vehicles, animals, objects, and more
- ✅ **Batch processing** - Process entire directories
- ✅ **Video support** - Full video segmentation with progress tracking
- ✅ **Multiple model sizes** - From nano (fastest) to xlarge (most accurate)
- ✅ **Easy to use** - Simple command-line interface

## 📦 Installation

### Quick Install

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/yolov8-segmentation-pipeline.git
cd yolov8-segmentation-pipeline

# Run setup
python setup.py
```

### Manual Install

```bash
# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir -p input/images input/videos output/images output/videos models
```

## 🚀 Quick Start

### Process Images

```bash
# Single image
python yolo_segmentation.py --mode image --input input/images/test.jpg --output output/images/result.jpg

# All images in directory
python yolo_segmentation.py --mode image --input input/images --output output/images
```

### Process Videos

```bash
# Single video
python yolo_segmentation.py --mode video --input input/videos/test.mp4 --output output/videos/result.mp4

# All videos in directory
python batch_process.py --videos
```

### Batch Processing

```bash
# Process all images
python batch_process.py --images

# Process all videos
python batch_process.py --videos

# Process everything
python batch_process.py --all
```

## 🎯 Usage Examples

### Basic Usage

```bash
# Use default settings (nano model, 0.3 confidence)
python yolo_segmentation.py --mode image --input input/images --output output/images
```

### Advanced Usage

```bash
# Use medium model for better accuracy
python yolo_segmentation.py \
  --mode image \
  --input input/images \
  --output output/images \
  --model yolov8m-seg.pt \
  --confidence 0.5

# Hide labels and confidence scores
python yolo_segmentation.py \
  --mode image \
  --input input/images \
  --output output/images \
  --no-labels \
  --no-conf
```

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Model settings
DEFAULT_MODEL = 'yolov8n-seg.pt'
CONFIDENCE_THRESHOLD = 0.3

# Device
DEVICE = 'cuda'  # or 'cpu'

# Visualization
SHOW_LABELS = True
SHOW_CONFIDENCE = True
```

## 📊 Available Models

| Model | Size | Speed | mAP | Use Case |
|-------|------|-------|-----|----------|
| yolov8n-seg.pt | 6.7MB | Fastest | 30.5 | Real-time applications |
| yolov8s-seg.pt | 23.8MB | Fast | 36.8 | Balanced performance |
| yolov8m-seg.pt | 52.0MB | Medium | 40.8 | Better accuracy |
| yolov8l-seg.pt | 83.6MB | Slow | 42.6 | High accuracy |
| yolov8x-seg.pt | 141.8MB | Slowest | 43.4 | Best accuracy |

## 🎨 What Can It Detect?

All 80 COCO classes including:

**People & Animals:** person, cat, dog, horse, bird, etc.  
**Vehicles:** car, truck, bus, bicycle, motorcycle, airplane  
**Objects:** chair, couch, tv, laptop, phone, keyboard  
**Food:** pizza, banana, apple, sandwich, cake  

[See full list in config.py]

## 📁 Project Structure

```
yolov8-segmentation-pipeline/
├── yolo_segmentation.py    # Main segmentation script
├── batch_process.py         # Batch processing utility
├── config.py                # Configuration settings
├── setup.py                 # Setup script
├── requirements.txt         # Dependencies
├── README.md               # Documentation
├── .gitignore              # Git ignore rules
├── input/
│   ├── images/             # Place input images here
│   └── videos/             # Place input videos here
└── output/
    ├── images/             # Processed images
    └── videos/             # Processed videos
```

## 🔥 Performance Tips

### For Speed
```bash
# Use nano model
--model yolov8n-seg.pt

# Lower confidence threshold
--confidence 0.2

# Use GPU
# (automatic if CUDA available)
```

### For Accuracy
```bash
# Use larger model
--model yolov8x-seg.pt

# Higher confidence threshold
--confidence 0.5
```

### For Videos
```bash
# Process fewer frames for speed
# Edit config.py: SKIP_FRAMES = 2
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```bash
# Use smaller model
--model yolov8n-seg.pt

# Or use CPU
# Edit config.py: DEVICE = 'cpu'
```

### Slow Processing
```bash
# Make sure CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Use smaller model
--model yolov8n-seg.pt
```

## 📝 Command-Line Arguments

```
--mode              Processing mode: 'image' or 'video'
--input             Input file or directory
--output            Output file or directory
--model             Model size (default: yolov8n-seg.pt)
--confidence        Confidence threshold (default: 0.3)
--no-labels         Hide class labels
--no-conf           Hide confidence scores
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - The amazing YOLO framework
- [COCO Dataset](https://cocodataset.org/) - For the pre-trained models

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Made with ❤️ for easy instance segmentation**