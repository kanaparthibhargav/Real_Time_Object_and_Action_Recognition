import os
import urllib.request
import subprocess

def setup_environment():
    packages = [
        'opencv-python',
        'numpy'
    ]
    
    print("Installing required packages...")
    for package in packages:
        subprocess.check_call(['pip', 'install', package])

def download_models():
    # Create models directory
    os.makedirs('models/yolo', exist_ok=True)
    
    # Download YOLOv3-tiny files
    print("Downloading YOLO model files...")
    
    files = {
        'weights': ('https://pjreddie.com/media/files/yolov3-tiny.weights',
                   'models/yolo/yolov3.weights'),
        'config': ('https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg',
                  'models/yolo/yolov3.cfg'),
        'names': ('https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names',
                 'models/yolo/coco.names')
    }
    
    for file_type, (url, path) in files.items():
        print(f"Downloading {file_type}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Successfully downloaded {file_type}")
        except Exception as e:
            print(f"Error downloading {file_type}: {e}")
            raise
    
    print("Model setup complete!")

if __name__ == "__main__":
    setup_environment()
    download_models() 