import cv2
import numpy as np
from collections import deque

class ActionRecognizer:
    def __init__(self):
        # Action classes for surveillance
        self.action_classes = [
            'Walking', 'Running', 'Standing', 'Sitting',
            'Fighting', 'Falling', 'Loitering'
        ]
        
        # Parameters for motion analysis
        self.position_history = {}
        self.velocity_history = {}
        self.history_size = 30
        self.loitering_threshold = 50  # pixels
        self.running_threshold = 15
        self.falling_threshold = 30
        
    def recognize(self, frame, objects):
        detected_actions = []
        
        for obj in objects:
            if obj['class'] == 'person':
                person_id = self._get_track_id(obj['bbox'])
                
                # Analyze motion and posture
                motion = self._analyze_motion(person_id)
                posture = self._analyze_posture(obj['bbox'])
                behavior = self._analyze_behavior(person_id)
                
                # Determine final action
                action = self._determine_action(motion, posture, behavior)
                confidence = self._calculate_confidence(motion, posture, behavior)
                
                detected_actions.append({
                    'person_id': person_id,
                    'action': action,
                    'confidence': confidence,
                    'bbox': obj['bbox']
                })
                
                # Draw action label
                x, y, w, h = obj['bbox']
                self._draw_action_label(frame, x, y, action, confidence)
        
        return detected_actions
    
    def _analyze_motion(self, person_id):
        if person_id in self.velocity_history:
            avg_velocity = np.mean(self.velocity_history[person_id])
            if avg_velocity > self.running_threshold:
                return 'Running'
            elif avg_velocity > 2:
                return 'Walking'
        return 'Standing'
    
    def _analyze_posture(self, bbox):
        x, y, w, h = bbox
        aspect_ratio = h / w
        if aspect_ratio > 2.2:
            return 'Standing'
        elif aspect_ratio < 1.5:
            return 'Sitting'
        return 'Standing'
    
    def _analyze_behavior(self, person_id):
        if person_id in self.position_history:
            positions = list(self.position_history[person_id])
            if len(positions) >= 2:
                # Check for falling
                recent_positions = positions[-2:]
                vertical_change = recent_positions[1][1] - recent_positions[0][1]
                if vertical_change > self.falling_threshold:
                    return 'Falling'
                
                # Check for loitering
                if len(positions) >= 10:
                    area = self._calculate_movement_area(positions)
                    if area < self.loitering_threshold:
                        return 'Loitering'
        return None
    
    def _calculate_movement_area(self, positions):
        if len(positions) < 2:
            return 0
        x_coords = [p[0] for p in positions]
        y_coords = [p[1] for p in positions]
        area = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
        return area
    
    def _determine_action(self, motion, posture, behavior):
        if behavior:
            return behavior
        if posture == 'Sitting':
            return posture
        return motion
    
    def _calculate_confidence(self, motion, posture, behavior):
        # Simple confidence calculation
        if behavior:
            return 0.9  # High confidence for detected behaviors
        if posture == 'Sitting':
            return 0.8  # Good confidence for posture
        return 0.7  # Base confidence for motion
    
    def _get_track_id(self, bbox):
        x, y, w, h = bbox
        center = (x + w//2, y + h//2)
        
        min_dist = float('inf')
        best_id = None
        
        for track_id, history in self.position_history.items():
            if history:
                prev_center = history[-1]
                dist = np.sqrt((center[0] - prev_center[0])**2 + 
                             (center[1] - prev_center[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_id = track_id
        
        if best_id is None or min_dist > 100:
            best_id = len(self.position_history)
            self.position_history[best_id] = deque(maxlen=self.history_size)
            self.velocity_history[best_id] = deque(maxlen=self.history_size)
        
        # Update histories
        self.position_history[best_id].append(center)
        if len(self.position_history[best_id]) >= 2:
            velocity = self._calculate_velocity(self.position_history[best_id][-2], center)
            self.velocity_history[best_id].append(velocity)
        
        return best_id
    
    def _calculate_velocity(self, pos1, pos2):
        return np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
    
    def _draw_action_label(self, frame, x, y, action, confidence):
        color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
        label = f"{action}: {confidence:.2f}"
        cv2.putText(frame, label, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2) 