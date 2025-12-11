import cv2
import numpy as np

class Preprocessor:
    def __init__(self):
        self.target_size = (640, 480)  # Standard webcam resolution

    def process(self, frame):
        # Resize frame
        frame = cv2.resize(frame, self.target_size)
        
        # Convert to RGB (optional)
        # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Basic noise reduction
        frame = cv2.GaussianBlur(frame, (5, 5), 0)
        
        return frame 