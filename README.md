# Eye Tracking Auto-Scroll Reader

A fluid, human-like reading assistant that uses eye tracking to automatically scroll content as you read. The system anticipates and adapts to your natural reading patterns.

## Features

### Core Eye Tracking
- **Dual-eye tracking** with weighted averaging for stability
- **Blink detection** that pauses scrolling naturally during blinks
- **Dual-buffer smoothing** with EMA for responsive yet stable tracking

### Intelligent Reading Detection
- **Saccade detection** to identify active reading patterns
- **Reading line progression** tracking to verify downward reading movement
- **Reading rhythm analysis** that learns your personal reading speed

### Natural Scrolling
- **Progressive scroll zones**:
  - Comfort (0-70%): No scroll
  - Anticipation (70-85%): Very slow preparatory scroll
  - Active (85-95%): Normal reading scroll
  - Urgent (95-100%): Fast catch-up scroll
- **Momentum-based scrolling** with acceleration/deceleration
- **Micro-variations** for human-like motion
- **Intelligent pause detection** when you stop to think

### Adaptive Calibration
- **Auto-adjusting calibration** that adapts to posture changes
- **Fatigue detection** with break reminders
- **Content-aware modes** (Book, Feed, Code)

### User Experience
- **Visual feedback sidebar** with zone indicators
- **Debug overlay** for troubleshooting
- **Preset configurations** (Conservative, Balanced, Aggressive)
- **Profile persistence** across sessions

## Installation

```bash
pip install opencv-python mediapipe numpy pyautogui
```

## Usage

```bash
python main.py
```

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` | Advance through calibration / Start |
| `Q` | Quit |
| `D` | Toggle debug overlay |
| `R` | Recalibrate |
| `1` | Conservative preset (slow, careful) |
| `2` | Balanced preset (default) |
| `3` | Aggressive preset (fast, responsive) |
| `B` | Book mode (dense text) |
| `F` | Feed mode (fast scanning) |
| `C` | Code mode (irregular patterns) |

### Calibration

1. Press `Space` to start calibration
2. Look at the **top circle** and press `Space`
3. Look at the **bottom circle** and press `Space`
4. You're ready to read!

## Configuration

Settings are automatically saved to `eye_tracker_profile.json` and restored on next launch.

### Presets

- **Conservative**: Higher activation delay, smaller scroll zone, slower speed
- **Balanced**: Default settings for most users
- **Aggressive**: Lower delay, larger zone, faster response

## How It Works

1. **Eye Detection**: MediaPipe Face Mesh tracks 468+ facial landmarks including iris positions
2. **Position Calculation**: Both eyes are averaged for stability, with smoothing to reduce jitter
3. **Pattern Recognition**: Saccades (rapid eye movements) are detected to identify active reading
4. **Zone Mapping**: Your gaze position is mapped to scroll zones based on calibration
5. **Smart Scrolling**: Scroll speed adapts based on zone, reading patterns, and fatigue level

## Troubleshooting

- **Jittery tracking**: Try the Conservative preset (`1`)
- **Slow response**: Try the Aggressive preset (`3`)
- **Not working after posture change**: Press `R` to recalibrate
- **Debug issues**: Press `D` to see raw tracking data

## Requirements

- Python 3.8+
- Webcam
- macOS/Windows/Linux
