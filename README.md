# AI Proctoring System for Online Exams

A comprehensive, AI-driven online exam proctoring system built with Python, Flask, OpenCV, and MediaPipe. This system provides real-time monitoring of candidates during online assessments to prevent cheating.

## Features

### Core Monitoring Features

1. **Real-time Head Tracking**
   - Face detection using MediaPipe
   - Head pose estimation (pitch, yaw, roll)
   - Looking-away detection
   - Attention monitoring

2. **Tab Switch Detection**
   - Browser visibility monitoring
   - Window blur/focus tracking
   - Tab switch counter with alerts
   - Fullscreen enforcement

3. **Popup Alerts**
   - Real-time violation notifications
   - Severity-based alerting (low, medium, high)
   - Slide-in alert notifications
   - Violation log with timestamps

4. **Face Detection & Analysis**
   - Multiple face detection
   - No-face alerts
   - Face tracking continuity

5. **Eye Tracking** (Advanced Module)
   - Blink detection
   - Gaze direction estimation
   - Suspicious eye movement patterns
   - Looking-away-from-screen detection

6. **Additional Security Features**
   - Keyboard activity monitoring
   - Copy-paste detection
   - Right-click context menu blocking
   - Developer tools blocking (F12, Ctrl+Shift+I)
   - Fullscreen requirement
   - Session duration tracking

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam/camera access
- Modern web browser (Chrome, Firefox, Edge recommended)

### Setup

1. **Clone or download the project:**
```bash
cd procter
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Note:** `dlib` installation may require additional steps:
- **Windows:** Install CMake and Visual Studio Build Tools first
- **Ubuntu/Debian:** `sudo apt-get install cmake libopenblas-dev liblapack-dev`
- **macOS:** `brew install cmake`

## Usage

### Starting the Server

Run the Flask application:

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Taking an Exam

1. Open your browser and navigate to `http://localhost:5000`
2. Click "Start Proctored Exam"
3. Allow camera access when prompted
4. The system will enter fullscreen mode automatically
5. Follow the on-screen instructions

### During the Exam

The system monitors for:
- **Tab switches** - Counter displayed in real-time
- **Face presence** - Shows "✓ Detected" or "✗ No Face"
- **Looking away** - Alerts if you look away from screen
- **Multiple faces** - High-severity alert if another person appears
- **Exam duration** - Timer showing elapsed time

### Ending the Exam

Click "End Exam" to finish. A summary will show:
- Total exam duration
- Number of tab switches
- Total violations detected

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Landing page |
| `/exam` | GET | Exam interface |
| `/api/start-session` | POST | Start proctoring session |
| `/api/end-session` | POST | End session and get summary |
| `/api/session-status/<id>` | GET | Get session status |

## WebSocket Events

### Client → Server
- `video_frame` - Send video frame for analysis
- `tab_switch` - Report tab switch
- `visibility_change` - Report visibility change
- `keyboard_activity` - Report keyboard usage

### Server → Client
- `violation_alert` - Violation notification
- `frame_analysis` - Frame analysis results
- `tab_switch_update` - Tab switch count update

## Project Structure

```
procter/
├── app.py                      # Main Flask application
├── proctoring_modules.py       # Advanced proctoring features
├── requirements.txt            # Python dependencies
├── templates/
│   ├── index.html             # Landing page
│   └── exam.html              # Exam interface
└── README.md                  # This file
```

## Configuration

### Adjusting Sensitivity

Edit `app.py` to modify detection thresholds:

```python
# Head pose sensitivity (degrees)
LOOKING_AWAY_THRESHOLD_Y = 25  # Left/Right
LOOKING_AWAY_THRESHOLD_X = 20  # Up/Down

# Face detection confidence
MIN_DETECTION_CONFIDENCE = 0.5
```

### Alert Thresholds

Modify in `proctoring_modules.py`:

```python
# Eye aspect ratio for blink detection
EAR_THRESHOLD = 0.2

# Gaze direction thresholds
GAZE_OFFSET_THRESHOLD = 0.15
```

## Advanced Features

### Eye Tracking Module

The `EyeTracker` class provides:
- Blink rate monitoring
- Gaze direction estimation
- Suspicious pattern detection

### Behavior Analysis

The `BehaviorAnalyzer` class calculates:
- Risk scores (0-100)
- Violation decay over time
- Overall cheating probability

### Audio Monitoring

The `AudioMonitor` class (extendable) can detect:
- Voice activity
- Audio spikes
- Suspicious noise patterns

## Browser Compatibility

| Feature | Chrome | Firefox | Edge | Safari |
|---------|--------|---------|------|--------|
| Camera Access | ✓ | ✓ | ✓ | ✓ |
| Fullscreen API | ✓ | ✓ | ✓ | ✓ |
| Visibility API | ✓ | ✓ | ✓ | ✓ |
| WebSockets | ✓ | ✓ | ✓ | ✓ |

## Security Considerations

1. **HTTPS Required for Production**
   - Camera access requires secure context in production
   - Use proper SSL certificates

2. **Privacy Compliance**
   - Inform users about data collection
   - Store video data securely (if saving)
   - Implement data retention policies

3. **Anti-Cheating Measures**
   - Current implementation blocks common cheating methods
   - Consider additional measures for high-stakes exams
   - Regular updates to counter new cheating techniques

## Troubleshooting

### Camera Not Working
1. Check browser permissions
2. Ensure no other app is using the camera
3. Try refreshing the page

### MediaPipe Installation Issues
```bash
# Upgrade pip first
pip install --upgrade pip

# Install MediaPipe
pip install mediapipe
```

### dlib Installation Fails
**Windows:**
1. Install Visual C++ Build Tools
2. Install CMake and add to PATH
3. Retry: `pip install dlib`

**Linux:**
```bash
sudo apt-get install build-essential cmake
pip install dlib
```

## Future Enhancements

- [ ] Machine learning-based suspicious activity detection
- [ ] Audio processing for voice detection
- [ ] Screen recording capabilities
- [ ] Mobile device detection
- [ ] Integration with LMS platforms
- [ ] Multi-language support
- [ ] Admin dashboard for proctors

## License

This project is for educational purposes. Ensure compliance with your institution's policies and local privacy laws when deploying.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review browser console for errors
3. Verify all dependencies are installed

---

**Built with:** Python, Flask, OpenCV, MediaPipe, Socket.IO
