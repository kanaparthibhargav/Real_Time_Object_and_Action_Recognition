import cv2
import numpy as np
import os
from collections import deque
from time import time

class ObjectDetector:
    def __init__(self):
        # Load YOLO model
        weights_path = 'models/yolo/yolov3.weights'
        config_path = 'models/yolo/yolov3.cfg'
        
        if not os.path.exists(weights_path) or not os.path.exists(config_path):
            raise FileNotFoundError(
                "YOLO model files not found. Please run setup_models.py first."
            )
        
        self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        
        # Load class names
        with open('models/yolo/coco.names', 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        # Get output layer names
        self.layer_names = self.net.getLayerNames()
        self.output_layers = [self.layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        # Detection parameters
        self.conf_threshold = 0.5
        self.nms_threshold = 0.4
        self.input_size = (416, 416)
        
        # Add detection persistence
        self.detection_history = {}  # Store recent detections
        self.detection_lifetime = 1.0  # How long to show detections (in seconds)
        self.cleanup_interval = 2.0  # How often to clean old detections
        self.last_cleanup = time()
    
    def detect(self, frame):
        detected_objects = []
        frame_height, frame_width = frame.shape[:2]
        current_time = time()
        
        # Cleanup old detections
        if current_time - self.last_cleanup > self.cleanup_interval:
            self._cleanup_old_detections(current_time)
            self.last_cleanup = current_time
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            frame, 
            1/255.0, 
            self.input_size, 
            swapRB=True, 
            crop=False
        )
        
        # Pass blob through network
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        # Initialize lists for detections
        boxes = []
        confidences = []
        class_ids = []
        
        # Process detections
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.conf_threshold:
                    # Scale box coordinates to frame size
                    center_x = int(detection[0] * frame_width)
                    center_y = int(detection[1] * frame_height)
                    w = int(detection[2] * frame_width)
                    h = int(detection[3] * frame_height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w/2)
                    y = int(center_y - h/2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        
        # Process valid detections
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                
                detection = {
                    'class': self.classes[class_ids[i]],
                    'confidence': confidences[i],
                    'bbox': (x, y, w, h),
                    'timestamp': current_time
                }
                
                detected_objects.append(detection)
                
                # Store detection in history
                det_id = f"{x}_{y}_{w}_{h}"
                self.detection_history[det_id] = detection
        
        # Draw all recent detections
        self._draw_recent_detections(frame, current_time)
        
        return detected_objects
    
    def _draw_recent_detections(self, frame, current_time):
        for det_id, detection in self.detection_history.items():
            if current_time - detection['timestamp'] <= self.detection_lifetime:
                x, y, w, h = detection['bbox']
                confidence = detection['confidence']
                class_name = detection['class']
                
                # Calculate fade effect
                age = current_time - detection['timestamp']
                alpha = 1.0 - (age / self.detection_lifetime)
                
                # Draw detection with fade effect
                color = self._get_confidence_color(confidence)
                color = tuple(int(c * alpha) for c in color)
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{class_name}: {confidence:.2f}"
                cv2.putText(frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def _cleanup_old_detections(self, current_time):
        # Remove detections older than lifetime
        self.detection_history = {
            det_id: detection 
            for det_id, detection in self.detection_history.items()
            if current_time - detection['timestamp'] <= self.detection_lifetime
        }
    
    def _get_confidence_color(self, confidence):
        if confidence > 0.7:
            return (0, 255, 0)  # Green for high confidence
        elif confidence > 0.5:
            return (0, 255, 255)  # Yellow for medium confidence
        else:
            return (0, 0, 255)  # Red for low confidence 