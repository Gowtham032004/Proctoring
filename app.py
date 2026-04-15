from flask import Flask, render_template, jsonify, request, session
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import cv2
import mediapipe as mp
import numpy as np
import base64
import json
import time
import threading
from datetime import datetime
from collections import defaultdict, deque

app = Flask(__name__)
app.config['SECRET_KEY'] = 'proctoring-secret-key-2024'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# MediaPipe setup with robust imports
try:
    import mediapipe.python.solutions.face_detection as mp_face_detection
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    import mediapipe.python.solutions.drawing_utils as mp_drawing
    print("[DEBUG] MediaPipe solutions imported successfully")
except ImportError:
    try:
        from mediapipe.solutions import face_detection as mp_face_detection
        from mediapipe.solutions import face_mesh as mp_face_mesh
        from mediapipe.solutions import drawing_utils as mp_drawing
        print("[DEBUG] MediaPipe solutions imported via fallback")
    except ImportError:
        print("[ERROR] Could not find MediaPipe solutions. Using dummy classes to prevent crash.")
        # Dummy classes to avoid AttributeError on startup
        class Dummy:
            def __getattr__(self, name): return lambda *args, **kwargs: None
        mp_face_detection = Dummy()
        mp_face_mesh = Dummy()
        mp_drawing = Dummy()

# Global tracking storage
active_sessions = {}
violation_logs = defaultdict(list)
proctor_clients = set()

class ProctoringSession:
    def __init__(self, session_id):
        self.session_id = session_id
        self.start_time = time.time()
        self.tab_switch_count = 0
        self.violations = []
        self.head_pose_data = []
        self.eye_tracking_data = []
        self.face_detection_failures = 0
        self.multiple_face_detections = 0
        self.looking_away_count = 0
        self.is_active = True
        self.last_frame_time = time.time()
        self.last_frame_data = None
        self.blink_count = 0
        self.last_blink_time = time.time()
        
        # Sustained detection tracking
        self.attention_zone = 'green'  # green, yellow, red
        self.zone_entry_time = None
        self.current_zone_duration = 0
        self.last_warning_time = 0
        self.warning_cooldown = 5  # seconds between warnings
        self.violation_cooldown = 10  # seconds between violations
        self.last_violation_time = 0
        
        # Pattern tracking for suspicious behavior
        self.direction_history = deque(maxlen=50)  # ~10 seconds of history
        self.zone_history = deque(maxlen=100)  # Track zone transitions
        
    def add_violation(self, violation_type, message, severity='medium'):
        violation = {
            'timestamp': datetime.now().isoformat(),
            'type': violation_type,
            'message': message,
            'severity': severity,
            'elapsed_time': time.time() - self.start_time,
            'session_id': self.session_id
        }
        self.violations.append(violation)
        violation_logs[self.session_id].append(violation)
        return violation

    def get_summary(self):
        return {
            'session_id': self.session_id,
            'duration': time.time() - self.start_time,
            'tab_switches': self.tab_switch_count,
            'total_violations': len(self.violations),
            'face_detection_failures': self.face_detection_failures,
            'multiple_face_detections': self.multiple_face_detections,
            'looking_away_count': self.looking_away_count,
            'blink_count': self.blink_count,
            'violations': self.violations[-10:] if self.violations else [],  # Last 10
            'is_active': self.is_active
        }

# Enhanced Head & Eye Tracking Class with Attention Zones
class HeadEyeTracker:
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.LEFT_IRIS = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS = [473, 474, 475, 476, 477]
        self.pose_history = deque(maxlen=25)  # Increased for even better smoothing
        
        # Zone thresholds (degrees) - MORE LENIENT
        self.GREEN_ZONE_YAW = 25    # Increased from 15
        self.YELLOW_ZONE_YAW = 40   # Increased from 30
        self.RED_ZONE_YAW = 55      # Increased from 45
        
        self.GREEN_ZONE_PITCH = 20   # Increased from 12
        self.YELLOW_ZONE_PITCH = 35  # Increased from 25
        self.RED_ZONE_PITCH = 50     # Increased from 40
        
        # Required duration in zone before triggering (seconds)
        self.YELLOW_DURATION_THRESHOLD = 3.0   # Warning after 3 seconds
        self.RED_DURATION_THRESHOLD = 5.0     # Violation after 5 seconds
    
    def calculate_eye_aspect_ratio(self, landmarks, eye_indices):
        points = []
        for idx in eye_indices:
            x, y = landmarks.landmark[idx].x, landmarks.landmark[idx].y
            points.append([x, y])
        points = np.array(points)
        v1, v2 = np.linalg.norm(points[1] - points[5]), np.linalg.norm(points[2] - points[4])
        h = np.linalg.norm(points[0] - points[3])
        return (v1 + v2) / (2.0 * h) if h > 0 else 0
    
    def estimate_gaze(self, landmarks, img_w, img_h):
        left_iris = np.mean([[landmarks.landmark[i].x * img_w, landmarks.landmark[i].y * img_h] for i in self.LEFT_IRIS], axis=0)
        right_iris = np.mean([[landmarks.landmark[i].x * img_w, landmarks.landmark[i].y * img_h] for i in self.RIGHT_IRIS], axis=0)
        left_eye_center = np.array([(landmarks.landmark[33].x + landmarks.landmark[133].x) / 2 * img_w,
                                     (landmarks.landmark[33].y + landmarks.landmark[133].y) / 2 * img_h])
        right_eye_center = np.array([(landmarks.landmark[362].x + landmarks.landmark[263].x) / 2 * img_w,
                                      (landmarks.landmark[362].y + landmarks.landmark[263].y) / 2 * img_h])
        left_offset = (left_iris - left_eye_center) / (img_w / 20)
        right_offset = (right_iris - right_eye_center) / (img_w / 20)
        avg_offset = (left_offset + right_offset) / 2
        
        h_dir, v_dir = "center", "center"
        if avg_offset[0] < -0.12: h_dir = "left"
        elif avg_offset[0] > 0.12: h_dir = "right"
        if avg_offset[1] < -0.12: v_dir = "up"
        elif avg_offset[1] > 0.12: v_dir = "down"
        
        # More lenient gaze threshold
        looking_away = bool(abs(avg_offset[0]) > 0.25 or abs(avg_offset[1]) > 0.25)
        
        return {'horizontal': h_dir, 'vertical': v_dir, 'offset_x': float(avg_offset[0]), 
                'offset_y': float(avg_offset[1]), 'looking_away': looking_away}
    
    def analyze_head_pose(self, landmarks, img_w, img_h):
        try:
            face_3d = np.array([[0.0, 0.0, 0.0], [0.0, -330.0, -65.0], [-225.0, 170.0, -135.0],
                                [225.0, 170.0, -135.0], [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], dtype=np.float64)
            face_2d = np.array([[landmarks.landmark[i].x * img_w, landmarks.landmark[i].y * img_h] 
                                for i in [1, 152, 33, 263, 61, 291]], dtype=np.float64)
            cam_matrix = np.array([[img_w, 0, img_w / 2], [0, img_w, img_h / 2], [0, 0, 1]], dtype=np.float64)
            success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
            
            if success:
                rmat, _ = cv2.Rodrigues(rot_vec)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                current_pose = {'pitch': angles[0] * 360, 'yaw': angles[1] * 360, 'roll': angles[2] * 360}
                self.pose_history.append(current_pose)
                
                # Stronger smoothing
                if len(self.pose_history) >= 5:
                    avg_pose = {k: np.median([p[k] for p in list(self.pose_history)[-5:]]) for k in current_pose}
                else:
                    avg_pose = current_pose
                
                # Determine attention zone based on thresholds
                abs_yaw, abs_pitch = abs(avg_pose['yaw']), abs(avg_pose['pitch'])
                
                if abs_yaw <= self.GREEN_ZONE_YAW and abs_pitch <= self.GREEN_ZONE_PITCH:
                    zone = 'green'
                    direction = "center"
                elif abs_yaw <= self.YELLOW_ZONE_YAW and abs_pitch <= self.YELLOW_ZONE_PITCH:
                    zone = 'yellow'
                    direction = self._get_direction(avg_pose['yaw'], avg_pose['pitch'])
                else:
                    zone = 'red'
                    direction = self._get_direction(avg_pose['yaw'], avg_pose['pitch'])
                
                # Calculate looking_away based on zone
                looking_away = bool(zone in ['yellow', 'red'])
                
                return {
                    'pitch': float(avg_pose['pitch']),
                    'yaw': float(avg_pose['yaw']),
                    'roll': float(avg_pose['roll']),
                    'direction': direction,
                    'zone': zone,
                    'looking_away': looking_away,
                    'abs_yaw': float(abs_yaw),
                    'abs_pitch': float(abs_pitch)
                }
        except Exception as e:
            print(f"Head pose error: {e}")
        return None
    
    def _get_direction(self, yaw, pitch):
        """Get human-readable direction with higher thresholds for accuracy"""
        directions = []
        if yaw > 20: directions.append("right")
        elif yaw < -20: directions.append("left")
        if pitch > 15: directions.append("down")
        elif pitch < -15: directions.append("up")
        return " & ".join(directions) if directions else "center"
    
    def process_frame(self, frame, session):
        print(f"[DEBUG] HeadEyeTracker.process_frame called")
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        print(f"[DEBUG] FaceMesh results: multi_face_landmarks={'yes' if results.multi_face_landmarks else 'None'}")
        
        if not results.multi_face_landmarks:
            print(f"[DEBUG] No face landmarks detected by FaceMesh")
            return None
        
        landmarks = results.multi_face_landmarks[0]
        height, width = frame.shape[:2]
        head_pose = self.analyze_head_pose(landmarks, width, height)
        
        left_ear = float(self.calculate_eye_aspect_ratio(landmarks, self.LEFT_EYE))
        right_ear = float(self.calculate_eye_aspect_ratio(landmarks, self.RIGHT_EYE))
        avg_ear = (left_ear + right_ear) / 2
        is_blinking = bool(avg_ear < 0.18)  # Slightly more lenient
        
        if is_blinking and (time.time() - session.last_blink_time) > 0.3:
            session.blink_count += 1
            session.last_blink_time = time.time()
        
        gaze = self.estimate_gaze(landmarks, width, height)
        
        # Update attention zone tracking
        current_time = time.time()
        zone_changed = False
        
        if head_pose:
            new_zone = head_pose.get('zone', 'green')
            
            # Track zone transitions
            if new_zone != session.attention_zone:
                # Zone changed - reset timer
                session.zone_entry_time = current_time
                session.attention_zone = new_zone
                zone_changed = True
            else:
                # Still in same zone - calculate duration
                if session.zone_entry_time:
                    session.current_zone_duration = current_time - session.zone_entry_time
                else:
                    session.zone_entry_time = current_time
                    session.current_zone_duration = 0
            
            # Track direction history for pattern analysis
            session.direction_history.append({
                'direction': head_pose['direction'],
                'zone': new_zone,
                'time': current_time
            })
        
        return {
            'head_pose': head_pose,
            'eye_data': {
                'left_ear': float(left_ear),
                'right_ear': float(right_ear),
                'is_blinking': bool(is_blinking),
                'blink_count': int(session.blink_count)
            },
            'gaze': gaze,
            'zone_info': {
                'current_zone': session.attention_zone,
                'duration_in_zone': float(session.current_zone_duration),
                'zone_changed': bool(zone_changed)
            }
        }
    
    def check_sustained_violation(self, session):
        """Check if sustained violation should be triggered"""
        current_time = time.time()
        alerts = []
        
        # Check yellow zone (warning)
        if session.attention_zone == 'yellow':
            if session.current_zone_duration >= self.YELLOW_DURATION_THRESHOLD:
                # Check cooldown
                if current_time - session.last_warning_time >= session.warning_cooldown:
                    session.last_warning_time = current_time
                    alerts.append({
                        'type': 'ATTENTION_WARNING',
                        'message': f"Attention wandering - {session.current_zone_duration:.1f}s in warning zone",
                        'severity': 'low',
                        'duration': session.current_zone_duration
                    })
        
        # Check red zone (violation)
        elif session.attention_zone == 'red':
            if session.current_zone_duration >= self.RED_DURATION_THRESHOLD:
                # Check cooldown
                if current_time - session.last_violation_time >= session.violation_cooldown:
                    session.last_violation_time = current_time
                    
                    # Analyze pattern for better message
                    pattern = self._analyze_pattern(session)
                    
                    alerts.append({
                        'type': 'SUSTAINED_LOOKING_AWAY',
                        'message': f"Looking away for {session.current_zone_duration:.1f}s - {pattern}",
                        'severity': 'medium',
                        'duration': session.current_zone_duration
                    })
        
        return alerts
    
    def _analyze_pattern(self, session):
        """Analyze head movement pattern"""
        if len(session.direction_history) < 10:
            return "sustained off-screen gaze"
        
        recent = list(session.direction_history)[-20:]
        unique_dirs = set(d['direction'] for d in recent)
        
        # Check for rapid switching (scanning behavior)
        if len(unique_dirs) > 3:
            return "scanning behavior detected"
        
        # Check for consistent direction
        most_common = max(set(d['direction'] for d in recent), key=lambda x: sum(1 for d in recent if d['direction'] == x))
        return f"consistently looking {most_common}"

# Initialize tracker
head_eye_tracker = HeadEyeTracker()

# Legacy function for compatibility
def analyze_head_pose(face_landmarks, image_width, image_height):
    return head_eye_tracker.analyze_head_pose(face_landmarks, image_width, image_height)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/exam')
def exam():
    return render_template('exam.html')

@app.route('/proctor')
def proctor():
    return render_template('proctor.html')

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'active_sessions': len(active_sessions),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/start-session', methods=['POST'])
def start_session():
    session_id = request.json.get('session_id') or f"session_{int(time.time())}"
    proctor_session = ProctoringSession(session_id)
    active_sessions[session_id] = proctor_session
    return jsonify({
        'success': True,
        'session_id': session_id,
        'message': 'Proctoring session started'
    })

@app.route('/api/end-session', methods=['POST'])
def end_session():
    session_id = request.json.get('session_id')
    if session_id in active_sessions:
        session = active_sessions[session_id]
        session.is_active = False
        summary = session.get_summary()
        del active_sessions[session_id]
        return jsonify({
            'success': True,
            'summary': summary
        })
    return jsonify({'success': False, 'message': 'Session not found'})

@app.route('/api/active-sessions')
def get_active_sessions():
    """Get all active sessions for proctor dashboard"""
    sessions = []
    for sid, session in active_sessions.items():
        sessions.append(session.get_summary())
    return jsonify(sessions)

@socketio.on('connect')
def handle_connect():
    print(f"Client connected: {request.sid}")
    emit('connected', {'message': 'Connected to proctoring server'})

@socketio.on('disconnect')
def handle_disconnect():
    print(f"Client disconnected: {request.sid}")
    if request.sid in proctor_clients:
        proctor_clients.remove(request.sid)

@socketio.on('register_proctor')
def handle_register_proctor():
    """Register client as proctor for receiving all updates"""
    proctor_clients.add(request.sid)
    emit('proctor_registered', {'message': 'Registered as proctor'})

@socketio.on('tab_switch')
def handle_tab_switch(data):
    session_id = data.get('session_id')
    if session_id in active_sessions:
        session = active_sessions[session_id]
        session.tab_switch_count += 1
        violation = session.add_violation(
            'TAB_SWITCH',
            f'Tab/window switched. Count: {session.tab_switch_count}',
            'medium' if session.tab_switch_count <= 3 else 'high'
        )
        socketio.emit('violation_alert', violation)
        socketio.emit('tab_switch_update', {
            'session_id': session_id,
            'count': session.tab_switch_count,
            'message': 'Warning: Tab switching detected!'
        })

@socketio.on('visibility_change')
def handle_visibility_change(data):
    session_id = data.get('session_id')
    is_visible = data.get('is_visible')
    
    if session_id in active_sessions and not is_visible:
        session = active_sessions[session_id]
        violation = session.add_violation(
            'WINDOW_BLUR',
            'Exam window lost focus - possible tab switch',
            'medium'
        )
        socketio.emit('violation_alert', violation)

@socketio.on('video_frame')
def handle_video_frame(data):
    """Process video frame for proctoring analysis with enhanced tracking"""
    session_id = data.get('session_id')
    frame_data = data.get('frame')
    
    print(f"[DEBUG] Received video frame from {session_id}, frame_data length: {len(frame_data) if frame_data else 0}")
    
    if session_id not in active_sessions:
        print(f"[DEBUG] Session {session_id} not found in active_sessions")
        return
    
    session = active_sessions[session_id]
    
    try:
        # Decode base64 frame
        try:
            if ',' in frame_data:
                frame_bytes = base64.b64decode(frame_data.split(',')[1])
            else:
                frame_bytes = base64.b64decode(frame_data)
        except Exception as e:
            print(f"[ERROR] Failed to decode base64 frame for {session_id}: {e}")
            return

        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            print(f"[DEBUG] Failed to decode frame image for {session_id}")
            return
        
        height, width = frame.shape[:2]
        
        violations_detected = []
        tracking_data = None
        face_count = 0
        
        # Store frame for proctor view (resized for performance)
        small_frame = cv2.resize(frame, (320, 240))
        _, buffer = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
        session.last_frame_data = base64.b64encode(buffer).decode('utf-8')
        
        # Face Detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            face_count = len(results.detections)
            print(f"[DEBUG] Session {session_id}: {face_count} faces detected")
            
            # Check for multiple faces
            if face_count > 1:
                session.multiple_face_detections += 1
                violation = session.add_violation(
                    'MULTIPLE_FACES',
                    f'Multiple faces detected: {face_count}',
                    'high'
                )
                violations_detected.append(violation)
            
            # Process head and eye tracking for single face
            if face_count == 1:
                tracking_data = head_eye_tracker.process_frame(frame, session)
                
                if tracking_data:
                    session.head_pose_data.append(tracking_data['head_pose'])
                    
                    # Check for sustained violations (new system)
                    sustained_alerts = head_eye_tracker.check_sustained_violation(session)
                    for alert in sustained_alerts:
                        violation = session.add_violation(
                            alert['type'],
                            alert['message'],
                            alert['severity']
                        )
                        violations_detected.append(violation)
                        
                        # Update looking_away_count for red zone violations
                        if alert['type'] == 'SUSTAINED_LOOKING_AWAY':
                            session.looking_away_count += 1
                    
                    # Only check gaze if head is also suspicious (combined detection)
                    if tracking_data.get('gaze') and tracking_data['gaze'].get('looking_away'):
                        # Only trigger if already in warning/red zone
                        if session.attention_zone in ['yellow', 'red'] and session.current_zone_duration > 2:
                            if session.looking_away_count % 20 == 0:  # Very infrequent
                                violation = session.add_violation(
                                    'GAZE_MISMATCH',
                                    f"Head and eyes not aligned with screen",
                                    'low'
                                )
                                violations_detected.append(violation)
        else:
            # No face detected
            session.face_detection_failures += 1
            if session.face_detection_failures % 30 == 0:
                violation = session.add_violation(
                    'NO_FACE',
                    'No face detected in camera frame',
                    'high'
                )
                violations_detected.append(violation)
        
        # Broadcast to proctors with tracking data
        update_packet = {
            'session_id': session_id,
            'face_count': face_count,
            'tab_switches': session.tab_switch_count,
            'total_violations': len(session.violations),
            'blink_count': session.blink_count,
            'tracking_data': tracking_data,
            'violations': violations_detected,
            'frame_data': session.last_frame_data,
            'timestamp': datetime.now().isoformat()
        }
        
        # Emit violations separately if any
        for violation in violations_detected:
            socketio.emit('violation_alert', violation)
        
        # Broadcast main update
        socketio.emit('proctor_frame_update', update_packet)
        
        # Send analysis results back to student
        emit('frame_analysis', {
            'face_detected': face_count > 0,
            'face_count': face_count,
            'tracking_data': tracking_data,
            'violations': violations_detected
        })
        
    except Exception as e:
        print(f"Error processing frame: {e}")

@socketio.on('keyboard_activity')
def handle_keyboard_activity(data):
    """Monitor suspicious keyboard patterns"""
    session_id = data.get('session_id')
    key_count = data.get('key_count', 0)
    
    if session_id in active_sessions:
        session = active_sessions[session_id]
        # Detect suspicious patterns (e.g., too many copy-paste commands)
        if key_count > 100:  # Unusual typing speed
            violation = session.add_violation(
                'SUSPICIOUS_KEYBOARD',
                'Unusual keyboard activity detected',
                'low'
            )
            socketio.emit('violation_alert', violation)

if __name__ == '__main__':
    import os
    print("\n" + "="*50)
    print(f"AI PROCTORING SERVER STARTING (PID: {os.getpid()})")
    print("="*50)
    print("To access the dashboard:")
    print("1. PROCTOR DASHBOARD: http://localhost:5000/proctor")
    print("2. STUDENT VIEW:      http://localhost:5000/")
    print("3. HEALTH CHECK:      http://localhost:5000/health")
    print("\nNote: Ensure port 5000 is not blocked by firewall.")
    print("Note: If 'localhost' doesn't work, try '127.0.0.1'.")
    print("="*50 + "\n")
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
