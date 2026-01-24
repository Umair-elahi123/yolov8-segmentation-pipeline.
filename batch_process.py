"""
Batch processing utility for YOLOv8 segmentation
Automatically processes all images and videos in input directories
"""

import utils.http_session
import utils.transport
import utils.session
import os
from pathlib import Path
from ultralytics import YOLO
import cv2
from tqdm import tqdm


def process_all_images(input_dir='input/images', output_dir='output/images', 
                       model_name='yolov8n-seg.pt', confidence=0.3):
    """Process all images in directory"""
    
    print(f"\n{'='*60}")
    print("Processing Images")
    print(f"{'='*60}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all images
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_files = []
    
    for ext in extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Load model
    model = YOLO(model_name)
    
    # Process each image
    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            output_path = os.path.join(output_dir, f"seg_{img_path.name}")
            
            # Run inference
            results = model(str(img_path), conf=confidence, verbose=False)
            
            # Save result
            annotated = results[0].plot()
            cv2.imwrite(output_path, annotated)
            
        except Exception as e:
            print(f"\nError processing {img_path.name}: {e}")
    
    print(f"\n✓ Saved {len(image_files)} images to {output_dir}")


def process_all_videos(input_dir='input/videos', output_dir='output/videos',
                       model_name='yolov8n-seg.pt', confidence=0.3):
    """Process all videos in directory"""
    
    print(f"\n{'='*60}")
    print("Processing Videos")
    print(f"{'='*60}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all videos
    extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
    video_files = []
    
    for ext in extensions:
        video_files.extend(Path(input_dir).glob(f"*{ext}"))
        video_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"No videos found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} videos")
    
    # Load model
    model = YOLO(model_name)
    
    # Process each video
    for idx, video_path in enumerate(video_files, 1):
        try:
            print(f"\nProcessing video {idx}/{len(video_files)}: {video_path.name}")
            
            output_path = os.path.join(output_dir, f"seg_{video_path.name}")
            
            cap = cv2.VideoCapture(str(video_path))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            for _ in tqdm(range(total_frames), desc=f"  {video_path.name}"):
                ret, frame = cap.read()
                if not ret:
                    break
                
                results = model(frame, conf=confidence, verbose=False)
                annotated = results[0].plot()
                out.write(annotated)
            
            cap.release()
            out.release()
            
            print(f"  ✓ Saved: {output_path}")
            
        except Exception as e:
            print(f"\nError processing {video_path.name}: {e}")
    
    print(f"\n✓ Processed {len(video_files)} videos")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch process images and videos')
    parser.add_argument('--images', action='store_true', help='Process images')
    parser.add_argument('--videos', action='store_true', help='Process videos')
    parser.add_argument('--all', action='store_true', help='Process both images and videos')
    parser.add_argument('--model', type=str, default='yolov8n-seg.pt',
                       help='Model to use (yolov8n-seg.pt, yolov8s-seg.pt, etc.)')
    parser.add_argument('--confidence', type=float, default=0.3,
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLOv8 Batch Processing")
    print("=" * 60)
    
    if args.all or args.images:
        process_all_images(model_name=args.model, confidence=args.confidence)
    
    if args.all or args.videos:
        process_all_videos(model_name=args.model, confidence=args.confidence)
    
    if not (args.all or args.images or args.videos):
        print("\nNo processing mode selected. Use --images, --videos, or --all")
        print("Example: python batch_process.py --all")
    
    print("\n" + "=" * 60)
    print("Batch processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()