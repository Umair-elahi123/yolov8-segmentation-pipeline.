"""
Image inference script for YOLACT
"""

import os
import argparse
from pathlib import Path
from model import YOLACTModel
from utils import load_image, save_image, draw_predictions, ensure_directories
import config


def process_single_image(model, image_path, output_path, threshold=None):
    """
    Process a single image
    
    Args:
        model: YOLACTModel instance
        image_path: Path to input image
        output_path: Path to save output
        threshold: Confidence threshold
    """
    print(f"Processing: {image_path}")
    
    # Load image
    image = load_image(image_path)
    
    # Run inference
    predictions = model.predict(image, threshold=threshold)
    
    # Draw predictions
    result = draw_predictions(image, predictions, model)
    
    # Save result
    save_image(result, output_path)
    
    # Print detection info
    if predictions['labels'] is not None:
        num_detections = len(predictions['labels'])
        print(f"  Detected {num_detections} objects")
        for i, (label, score) in enumerate(zip(predictions['labels'], predictions['scores'])):
            label_name = model.get_label_name(label)
            print(f"    {i+1}. {label_name}: {score:.3f}")
    else:
        print("  No objects detected")


def process_image_directory(model, input_dir, output_dir, threshold=None):
    """
    Process all images in a directory
    
    Args:
        model: YOLACTModel instance
        input_dir: Input directory path
        output_dir: Output directory path
        threshold: Confidence threshold
    """
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Process each image
    for img_path in image_files:
        output_path = os.path.join(output_dir, f"output_{img_path.name}")
        process_single_image(model, str(img_path), output_path, threshold)


def main():
    parser = argparse.ArgumentParser(description='YOLACT Image Inference')
    parser.add_argument('--input', type=str, help='Input image or directory')
    parser.add_argument('--output', type=str, help='Output path')
    parser.add_argument('--threshold', type=float, default=config.CONFIDENCE_THRESHOLD,
                        help='Confidence threshold')
    parser.add_argument('--device', type=str, default=config.DEVICE,
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Ensure directories exist
    ensure_directories()
    
    # Initialize model
    model = YOLACTModel(device=args.device)
    
    # Determine input/output
    if args.input:
        input_path = args.input
        output_path = args.output or os.path.join(config.OUTPUT_IMAGE_DIR, 
                                                   f"output_{os.path.basename(input_path)}")
    else:
        input_path = config.INPUT_IMAGE_DIR
        output_path = config.OUTPUT_IMAGE_DIR
    
    # Process
    if os.path.isfile(input_path):
        process_single_image(model, input_path, output_path, args.threshold)
    elif os.path.isdir(input_path):
        output_dir = output_path if os.path.isdir(output_path) else config.OUTPUT_IMAGE_DIR
        process_image_directory(model, input_path, output_dir, args.threshold)
    else:
        print(f"Invalid input path: {input_path}")


if __name__ == "__main__":
    main()