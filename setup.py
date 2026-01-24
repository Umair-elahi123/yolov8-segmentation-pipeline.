"""
Setup script for YOLOv8 Segmentation Pipeline
Run: python setup.py
"""

import os
import subprocess
import sys


def create_directories():
    """Create necessary project directories"""
    directories = [
        'input/images',
        'input/videos',
        'output/images',
        'output/videos',
        'models',
        'examples'
    ]
    
    print("Creating project directories...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        
        # Create .gitkeep for empty directories
        gitkeep = os.path.join(directory, '.gitkeep')
        if not os.path.exists(gitkeep):
            open(gitkeep, 'a').close()
    
    print("✓ Directories created")


def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    print("=" * 60)
    
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install dependencies")
        return False


def verify_installation():
    """Verify installation"""
    print("\nVerifying installation...")
    print("=" * 60)
    
    try:
        import ultralytics
        import cv2
        import numpy
        from PIL import Image
        
        print(f"✓ Ultralytics version: {ultralytics.__version__}")
        print(f"✓ OpenCV version: {cv2.__version__}")
        print(f"✓ NumPy version: {numpy.__version__}")
        
        # Check for CUDA
        try:
            import torch
            print(f"✓ PyTorch version: {torch.__version__}")
            print(f"✓ CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"✓ CUDA version: {torch.version.cuda}")
        except ImportError:
            print("⚠ PyTorch will be installed when you first run the model")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def main():
    print("=" * 60)
    print("YOLOv8 Instance Segmentation Pipeline Setup")
    print("=" * 60)
    print()
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("\nSetup failed. Please check the error messages above.")
        sys.exit(1)
    
    # Verify installation
    if not verify_installation():
        print("\nSetup completed but verification failed.")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Setup completed successfully!")
    print("=" * 60)
    print("\nQuick Start:")
    print("1. Place images in: input/images/")
    print("2. Place videos in: input/videos/")
    print("3. Run: python yolo_segmentation.py --mode image --input input/images --output output/images")
    print("\nFor more examples, see README.md")
    print("=" * 60)


if __name__ == "__main__":
    main()