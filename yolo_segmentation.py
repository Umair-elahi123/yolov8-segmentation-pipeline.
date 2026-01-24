"""
Video inference script for YOLACT
"""

import os
import argparse
import cv2
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from model import YOLACTModel
from utils import draw_predictions, ensure_directories
import config


def process_video(model, video_path, output_path, threshold=None, skip_frames=1):
    """
    Process a video file
    
    Args:
        model: YOLACTModel instance
        video_path: Path to input video
        output_path: Path to save output video
        threshold: Confidence threshold
        skip_frames: Process every Nth frame (1 = process all frames)
    """
    print(f"Processing video: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_CODEC)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    processed_count = 0
    
    # Process frames
    with tqdm(total=total_frames, desc="Processing frames") as pbar:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process every Nth frame
            if frame_count % skip_frames == 0:
                # Convert BGR to RGB for model
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                
                # Run inference
                predictions = model.predict(pil_image, threshold=threshold)
                
                # Draw predictions
                result = draw_predictions(pil_image, predictions, model)
                
                # Write frame
                out.write(result)
                processed_count += 1
            else:
                # Write original frame
                out.write(frame)
            
            frame_count += 1
            pbar.update(1)
    
    # Release resources
    cap.release()
    out.release()
    
    print(f"Processed {processed_count}/{total_frames} frames")
    print(f"Output saved to: {output_path}")


def process_video_directory(model, input_dir, output_dir, threshold=None, skip_frames=1):
    """
    Process all videos in a directory
    
    Args:
        model: YOLACTModel instance
        input_dir: Input directory path
        output_dir: Output directory path
        threshold: Confidence threshold
        skip_frames: Process every Nth frame
    """
    # Get all video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(Path(input_dir).glob(f"*{ext}"))
        video_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"No videos found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} videos")
    
    # Process each video
    for video_path in video_files:
        output_path = os.path.join(output_dir, f"output_{video_path.name}")
        process_video(model, str(video_path), output_path, threshold, skip_frames)


def main():
    parser = argparse.ArgumentParser(description='YOLACT Video Inference')
    parser.add_argument('--input', type=str, help='Input video or directory')
    parser.add_argument('--output', type=str, help='Output path')
    parser.add_argument('--threshold', type=float, default=config.CONFIDENCE_THRESHOLD,
                        help='Confidence threshold')
    parser.add_argument('--device', type=str, default=config.DEVICE,
                        help='Device (cuda/cpu)')
    parser.add_argument('--skip-frames', type=int, default=1,
                        help='Process every Nth frame (1 = all frames)')
    
    args = parser.parse_args()
    
    # Ensure directories exist
    ensure_directories()
    
    # Initialize model
    model = YOLACTModel(device=args.device)
    
    # Determine input/output
    if args.input:
        input_path = args.input
        output_path = args.output or os.path.join(config.OUTPUT_VIDEO_DIR, 
                                                   f"output_{os.path.basename(input_path)}")
    else:
        input_path = config.INPUT_VIDEO_DIR
        output_path = config.OUTPUT_VIDEO_DIR
    
    # Process
    if os.path.isfile(input_path):
        process_video(model, input_path, output_path, args.threshold, args.skip_frames)
    elif os.path.isdir(input_path):
        output_dir = output_path if os.path.isdir(output_path) else config.OUTPUT_VIDEO_DIR
        process_video_directory(model, input_path, output_dir, args.threshold, args.skip_frames)
    else:
        print(f"Invalid input path: {input_path}")


if __name__ == "__main__":
    main()