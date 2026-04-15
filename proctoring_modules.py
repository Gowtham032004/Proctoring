"""
Additional Proctoring Features Module
======================================
Advanced monitoring features for the AI Proctoring System
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time


class EyeTracker:
    """Track eye movement and detect suspicious patterns"""
    
    def __init__(self, history_size=30):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices for MediaPipe
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Eye tracking history
        self.eye_position_history = deque(maxlen=history_size)
        self.blink_count = 0
        self.last_blink_time = time.time()
        self.gaze_direction_history = deque(maxlen=history_size)
        
    def calculate_eye_aspect_ratio(self, landmarks, eye_indices):
        """Calculate the eye aspect ratio to detect blinks"""
        points = []
        for idx in eye_indices:
            x = landmarks.landmark[idx].x
            y = landmarks.landmark[idx].y
            points.append([x, y])
        
        points = np.array(points)
        
        # Vertical distances
        v1 = np.linalg.norm(points[1] - points[5])
        v2 = np.linalg.norm(points[2] - points[4])
        
        # Horizontal distance
        h = np.linalg.norm(points[0] - points[3])
        
        ear = (v1 + v2) / (2.0 * h) if h > 0 else 0
        return ear
    
    def detect_blink(self, landmarks):
        """Detect if user is blinking"""
        left_ear = self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE)
        right_ear = self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE)
        
        avg_ear = (left_ear + right_ear) / 2.0
        
        # EAR threshold for blink detection
        EAR_THRESHOLD = 0.2
        
        is_blinking = avg_ear < EAR_THRESHOLD
        
        if is_blinking:
            current_time = time.time()
            if current_time - self.last_blink_time > 0.3:  # Minimum time between blinks
                self.blink_count += 1
                self.last_blink_time = current_time
        
        return {
            'is_blinking': is_blinking,
            'left_ear': left_ear,
            'right_ear': right_ear,
            'blink_count': self.blink_count
        }
    
    def estimate_gaze_direction(self, landmarks, image_width, image_height):
        """Estimate where the user is looking"""
        # Get iris centers
        left_iris_center = np.array([
            landmarks.landmark[468].x * image_width,
            landmarks.landmark[468].y * image_height
        ])
        right_iris_center = np.array([
            landmarks.landmark[473].x * image_width,
            landmarks.landmark[473].y * image_height
        ])
        
        # Get eye centers (average of eye corners)
        left_eye_center = np.array([
            (landmarks.landmark[33].x + landmarks.landmark[133].x) / 2 * image_width,
            (landmarks.landmark[33].y + landmarks.landmark[133].y) / 2 * image_height
        ])
        right_eye_center = np.array([
            (landmarks.landmark[362].x + landmarks.landmark[263].x) / 2 * image_width,
            (landmarks.landmark[362].y + landmarks.landmark[263].y) / 2 * image_height
        ])
        
        # Calculate iris offset from eye center
        left_offset = left_iris_center - left_eye_center
        right_offset = right_iris_center - right_eye_center
        
        avg_offset = (left_offset + right_offset) / 2
        
        # Normalize
        eye_width = np.linalg.norm(np.array([
            (landmarks.landmark[33].x - landmarks.landmark[133].x) * image_width,
            (landmarks.landmark[33].y - landmarks.landmark[133].y) * image_height
        ]))
        
        normalized_offset = avg_offset / (eye_width + 1e-6)
        
        # Determine gaze direction
        horizontal = "center"
        vertical = "center"
        
        if normalized_offset[0] < -0.15:
            horizontal = "left"
        elif normalized_offset[0] > 0.15:
            horizontal = "right"
        
        if normalized_offset[1] < -0.15:
            vertical = "up"
        elif normalized_offset[1] > 0.15:
            vertical = "down"
        
        gaze = f"{vertical}_{horizontal}"
        self.gaze_direction_history.append(gaze)
        
        return {
            'direction': gaze,
            'horizontal': horizontal,
            'vertical': vertical,
            'offset': normalized_offset.tolist()
        }
    
    def analyze_frame(self, frame):
        """Analyze a single frame for eye tracking"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        landmarks = results.multi_face_landmarks[0]
        height, width = frame.shape[:2]
        
        blink_data = self.detect_blink(landmarks)
        gaze_data = self.estimate_gaze_direction(landmarks, width, height)
        
        # Detect suspicious gaze patterns
        suspicious = self.detect_suspicious_gaze()
        
        return {
            'blink': blink_data,
            'gaze': gaze_data,
            'suspicious': suspicious
        }
    
    def detect_suspicious_gaze(self):
        """Detect suspicious eye movement patterns"""
        if len(self.gaze_direction_history) < 10:
            return {'is_suspicious': False, 'reason': None}
        
        recent_gazes = list(self.gaze_direction_history)[-10:]
        
        # Check for rapid eye movements (possible cheating)
        unique_directions = len(set(recent_gazes))
        if unique_directions > 5:  # Too much variation
            return {
                'is_suspicious': True,
                'reason': 'Rapid eye movement detected - possible external reference'
            }
        
        # Check for consistently looking away
        away_count = sum(1 for gaze in recent_gazes if 'left' in gaze or 'right' in gaze)
        if away_count > 7:
            return {
                'is_suspicious': True,
                'reason': 'Consistently looking away from screen'
            }
        
        return {'is_suspicious': False, 'reason': None}


class AudioMonitor:
    """Monitor audio for suspicious sounds/voices"""
    
    def __init__(self):
        self.audio_levels = deque(maxlen=100)
        self.voice_detected = False
        self.noise_threshold = 0.02
        
    def detect_voice_activity(self, audio_frame):
        """Detect voice activity in audio stream"""
        # Calculate RMS of audio frame
        rms = np.sqrt(np.mean(audio_frame**2))
        self.audio_levels.append(rms)
        
        # Simple voice detection based on energy
        is_voice = rms > self.noise_threshold
        
        if is_voice:
            self.voice_detected = True
        
        return {
            'level': float(rms),
            'is_voice': is_voice,
            'voice_detected_session': self.voice_detected
        }
    
    def analyze_audio_pattern(self):
        """Analyze audio patterns for suspicious activity"""
        if len(self.audio_levels) < 50:
            return {'suspicious': False}
        
        recent_levels = list(self.audio_levels)[-50:]
        avg_level = np.mean(recent_levels)
        std_level = np.std(recent_levels)
        
        # Detect sudden audio spikes (someone talking)
        if avg_level > self.noise_threshold * 2:
            return {
                'suspicious': True,
                'reason': 'Voice/Sound detected - possible communication',
                'level': float(avg_level)
            }
        
        return {'suspicious': False}


class ObjectDetector:
    """Detect prohibited objects like phones, books, etc."""
    
    def __init__(self):
        # For a production system, you'd use a proper object detection model
        # This is a simplified version using basic image processing
        self.suspicious_objects_history = deque(maxlen=30)
        
    def detect_suspicious_objects(self, frame):
        """Detect potentially suspicious objects in frame"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        suspicious_regions = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by size (potential phone/book size)
            if 5000 < area < 50000:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w)/h
                
                # Phone-like aspect ratio
                if 0.4 < aspect_ratio < 0.8:
                    suspicious_regions.append({
                        'type': 'possible_phone',
                        'bbox': (x, y, w, h),
                        'confidence': 'low'
                    })
        
        self.suspicious_objects_history.append(len(suspicious_regions))
        
        # Alert if consistently detecting objects
        is_suspicious = sum(self.suspicious_objects_history) > len(self.suspicious_objects_history) * 0.5
        
        return {
            'regions': suspicious_regions,
            'count': len(suspicious_regions),
            'alert': is_suspicious and len(suspicious_regions) > 0
        }


class KeystrokeAnalyzer:
    """Analyze keystroke patterns for cheating detection"""
    
    def __init__(self):
        self.keystroke_times = deque(maxlen=100)
        self.last_keystroke_time = time.time()
        self.copy_paste_count = 0
        
    def record_keystroke(self, key):
        """Record a keystroke for pattern analysis"""
        current_time = time.time()
        interval = current_time - self.last_keystroke_time
        self.keystroke_times.append({
            'time': current_time,
            'interval': interval,
            'key': key
        })
        self.last_keystroke_time = current_time
        
    def detect_copy_paste(self, is_copy_or_paste):
        """Detect copy-paste operations"""
        if is_copy_or_paste:
            self.copy_paste_count += 1
            return True
        return False
    
    def analyze_typing_pattern(self):
        """Analyze typing patterns for anomalies"""
        if len(self.keystroke_times) < 20:
            return {'suspicious': False}
        
        recent = list(self.keystroke_times)[-20:]
        intervals = [k['interval'] for k in recent]
        
        avg_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        
        # Detect unusually fast typing (possible auto-typing/pasting)
        if avg_interval < 0.02:  # Less than 20ms between keystrokes
            return {
                'suspicious': True,
                'reason': 'Unusually fast typing detected',
                'speed': 'high'
            }
        
        # Detect very consistent intervals (possible bot)
        if std_interval < 0.01 and avg_interval < 0.1:
            return {
                'suspicious': True,
                'reason': 'Mechanical typing pattern detected',
                'speed': 'bot-like'
            }
        
        return {
            'suspicious': False,
            'copy_paste_count': self.copy_paste_count
        }


class BehaviorAnalyzer:
    """Overall behavior analysis combining all signals"""
    
    def __init__(self):
        self.violation_history = deque(maxlen=100)
        self.risk_score = 0
        self.last_assessment_time = time.time()
        
    def add_violation(self, violation_type, severity='medium'):
        """Add a violation to history"""
        severity_scores = {'low': 1, 'medium': 3, 'high': 5}
        
        self.violation_history.append({
            'type': violation_type,
            'severity': severity,
            'time': time.time(),
            'score': severity_scores.get(severity, 3)
        })
        
        self.update_risk_score()
    
    def update_risk_score(self):
        """Calculate current risk score based on violations"""
        current_time = time.time()
        
        # Decay old violations
        active_score = 0
        for v in self.violation_history:
            age_minutes = (current_time - v['time']) / 60
            decay = max(0, 1 - (age_minutes / 30))  # Decay over 30 minutes
            active_score += v['score'] * decay
        
        self.risk_score = min(100, active_score)
    
    def get_risk_assessment(self):
        """Get current risk assessment"""
        self.update_risk_score()
        
        level = 'low'
        if self.risk_score > 75:
            level = 'critical'
        elif self.risk_score > 50:
            level = 'high'
        elif self.risk_score > 25:
            level = 'medium'
        
        return {
            'score': self.risk_score,
            'level': level,
            'total_violations': len(self.violation_history),
            'recommendation': self._get_recommendation(level)
        }
    
    def _get_recommendation(self, level):
        """Get recommendation based on risk level"""
        recommendations = {
            'low': 'Continue monitoring',
            'medium': 'Increased vigilance recommended',
            'high': 'Consider warning the candidate',
            'critical': 'Review session immediately - high cheating probability'
        }
        return recommendations.get(level, 'Continue monitoring')


def test_modules():
    """Test the proctoring modules"""
    print("Testing Proctoring Modules...")
    
    # Test eye tracker
    eye_tracker = EyeTracker()
    print("✓ Eye Tracker initialized")
    
    # Test behavior analyzer
    behavior = BehaviorAnalyzer()
    behavior.add_violation('TAB_SWITCH', 'medium')
    print("✓ Behavior Analyzer working")
    
    # Test keystroke analyzer
    keystroke = KeystrokeAnalyzer()
    for i in range(10):
        keystroke.record_keystroke('a')
    print("✓ Keystroke Analyzer working")
    
    print("All modules initialized successfully!")


if __name__ == '__main__':
    test_modules()
