"""
Configuration file for YOLOv8 Segmentation Pipeline
"""

# Model settings
DEFAULT_MODEL = 'yolov8n-seg.pt'  # Options: yolov8n/s/m/l/x-seg.pt
CONFIDENCE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.45

# Available models (download automatically on first use)
MODELS = {
    'nano': 'yolov8n-seg.pt',      # Fastest
    'small': 'yolov8s-seg.pt',     # Fast
    'medium': 'yolov8m-seg.pt',    # Balanced
    'large': 'yolov8l-seg.pt',     # Accurate
    'xlarge': 'yolov8x-seg.pt'     # Most accurate
}

# Paths
INPUT_IMAGE_DIR = 'input/images'
INPUT_VIDEO_DIR = 'input/videos'
OUTPUT_IMAGE_DIR = 'output/images'
OUTPUT_VIDEO_DIR = 'output/videos'
MODEL_DIR = 'models'

# Device settings
DEVICE = 'cuda'  # Options: 'cuda', 'cpu', '0', '1', etc.

# Visualization settings
SHOW_LABELS = True
SHOW_CONFIDENCE = True
SHOW_BOXES = True
SHOW_MASKS = True

# Video processing
VIDEO_SAVE_FPS = None  # None = use original FPS
SKIP_FRAMES = 1  # Process every Nth frame (1 = process all frames)

# Supported file formats
IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff']
VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']

# COCO Classes (80 classes)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]