import cv2
from modules.object_detection import ObjectDetector
from modules.action_recognition import ActionRecognizer
from modules.alerts import AlertSystem
from utils.preprocessing import Preprocessor
from utils.logging import Logger
import time

class SurveillanceSystem:
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.action_recognizer = ActionRecognizer()
        self.alert_system = AlertSystem()
        self.preprocessor = Preprocessor()
        self.logger = Logger()

    def process_frame(self, frame):
        start_time = time.time()
        
        # 1. Preprocessing
        processed_frame = self.preprocessor.process(frame)
        
        # 2. Object Detection
        objects = self.object_detector.detect(processed_frame)
        
        # 3. Action Recognition
        actions = self.action_recognizer.recognize(processed_frame, objects)
        
        # Calculate frame processing time
        frame_time = time.time() - start_time
        
        # Check for suspicious activities and trigger alerts
        if self.alert_system.check_suspicious_activity(objects, actions):
            self.alert_system.trigger_alert()
        
        # Log events with performance data
        self.logger.log_events(objects, actions, frame_time)
        
        return processed_frame

def main():
    system = SurveillanceSystem()
    cap = cv2.VideoCapture(0)  # Initialize webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = system.process_frame(frame)
        
        # Display the frame
        cv2.imshow('Surveillance System', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 