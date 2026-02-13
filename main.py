"""
Eye Tracking Auto-Scroll Reader
A fluid, human-like reading assistant that anticipates and adapts to natural reading patterns.
"""

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from enum import Enum, auto
from pathlib import Path

# Disable pyautogui delay
pyautogui.PAUSE = 0


# =============================================================================
# ENUMS & DATA CLASSES
# =============================================================================

class AppState(Enum):
    INTRO = auto()
    CALIB_TOP = auto()
    CALIB_BOTTOM = auto()
    RUNNING = auto()
    SETTINGS = auto()


class BlinkState(Enum):
    OPEN = auto()
    CLOSING = auto()
    CLOSED = auto()
    OPENING = auto()


class ScrollZone(Enum):
    COMFORT = auto()      # 0-70%: No scroll
    ANTICIPATION = auto() # 70-85%: Very slow scroll
    ACTIVE = auto()       # 85-95%: Normal scroll
    URGENT = auto()       # 95-100%: Fast scroll


class ContentType(Enum):
    BOOK = auto()         # Dense text, slow reading
    ARTICLE = auto()      # Medium density
    FEED = auto()         # Fast scanning
    CODE = auto()         # Irregular patterns


class ReadingState(Enum):
    IDLE = auto()
    READING = auto()
    PAUSED = auto()
    THINKING = auto()


@dataclass
class EyeData:
    """Data from a single eye"""
    iris_pos: np.ndarray = None
    top_pos: np.ndarray = None
    bottom_pos: np.ndarray = None
    left_corner: np.ndarray = None
    right_corner: np.ndarray = None
    vertical_ratio: float = 0.0
    horizontal_ratio: float = 0.0
    ear: float = 0.0  # Eye Aspect Ratio
    confidence: float = 0.0
    is_valid: bool = False


@dataclass
class SaccadeEvent:
    """Detected saccade (rapid eye movement)"""
    start_pos: Tuple[float, float]
    end_pos: Tuple[float, float]
    velocity: float  # degrees/second
    direction: str   # 'left', 'right', 'up', 'down'
    timestamp: float
    is_reading_saccade: bool = False


@dataclass
class ReadingProfile:
    """User's reading characteristics"""
    lines_per_minute: float = 30.0
    avg_line_duration: float = 2.0
    preferred_scroll_point: float = 0.75
    scroll_speed_multiplier: float = 1.0
    blink_rate: float = 15.0
    fatigue_level: float = 0.0
    content_type: ContentType = ContentType.ARTICLE

    def to_dict(self) -> dict:
        return {
            'lines_per_minute': self.lines_per_minute,
            'avg_line_duration': self.avg_line_duration,
            'preferred_scroll_point': self.preferred_scroll_point,
            'scroll_speed_multiplier': self.scroll_speed_multiplier,
            'blink_rate': self.blink_rate,
            'content_type': self.content_type.name
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'ReadingProfile':
        profile = cls()
        profile.lines_per_minute = data.get('lines_per_minute', 30.0)
        profile.avg_line_duration = data.get('avg_line_duration', 2.0)
        profile.preferred_scroll_point = data.get('preferred_scroll_point', 0.75)
        profile.scroll_speed_multiplier = data.get('scroll_speed_multiplier', 1.0)
        profile.blink_rate = data.get('blink_rate', 15.0)
        profile.content_type = ContentType[data.get('content_type', 'ARTICLE')]
        return profile


@dataclass
class Config:
    """All configurable parameters"""
    # Zone thresholds (Phase 3.1)
    zone_comfort_end: float = 0.70
    zone_anticipation_end: float = 0.85
    zone_active_end: float = 0.95

    # Scroll speeds per zone
    scroll_speed_anticipation: float = 0.3
    scroll_speed_active: float = 1.0
    scroll_speed_urgent: float = 2.0

    # Timing
    activation_delay: float = 1.5
    tick_interval_slow: float = 0.6
    tick_interval_fast: float = 0.1

    # Blink detection
    ear_threshold: float = 0.2
    blink_recovery_ms: float = 100

    # Smoothing
    fast_buffer_size: int = 3
    trend_buffer_size: int = 15
    ema_alpha: float = 0.3

    # Saccade detection
    saccade_velocity_threshold: float = 300  # degrees/second
    saccade_min_amplitude: float = 5
    saccade_max_amplitude: float = 15
    fixation_min_duration: float = 0.15
    fixation_max_duration: float = 0.3

    # Pause detection
    pause_no_saccade_duration: float = 2.0
    pause_cooldown: float = 1.0
    manual_override_duration: float = 10.0

    # Fatigue thresholds
    fatigue_blink_rate_high: float = 25
    fatigue_session_break_minutes: float = 45

    # Calibration
    auto_calibration_interval: float = 30.0
    auto_calibration_drift: float = 0.05
    posture_change_threshold: float = 0.20

    # Visual
    ui_fade_delay: float = 5.0
    sidebar_width: int = 50
    sidebar_height: int = 400

    # Presets
    preset: str = "balanced"  # conservative, balanced, aggressive

    def apply_preset(self, preset_name: str):
        """Apply a preset configuration"""
        if preset_name == "conservative":
            self.activation_delay = 2.0
            self.zone_anticipation_end = 0.90
            self.scroll_speed_active = 0.7
            self.ema_alpha = 0.15
        elif preset_name == "aggressive":
            self.activation_delay = 0.8
            self.zone_anticipation_end = 0.75
            self.scroll_speed_active = 1.5
            self.ema_alpha = 0.4
        else:  # balanced
            self.activation_delay = 1.5
            self.zone_anticipation_end = 0.85
            self.scroll_speed_active = 1.0
            self.ema_alpha = 0.3
        self.preset = preset_name

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, data: dict) -> 'Config':
        config = cls()
        for k, v in data.items():
            if hasattr(config, k):
                setattr(config, k, v)
        return config


@dataclass
class SessionStats:
    """Statistics for current session"""
    start_time: float = field(default_factory=time.time)
    total_scroll_events: int = 0
    manual_scroll_interventions: int = 0
    total_reading_time: float = 0.0
    lines_read_estimate: int = 0
    blinks_detected: int = 0
    pauses_detected: int = 0
    recalibrations: int = 0
    avg_reading_speed: float = 0.0

    def get_accuracy(self) -> float:
        """Calculate accuracy (lower manual interventions = higher accuracy)"""
        total = self.total_scroll_events + self.manual_scroll_interventions
        if total == 0:
            return 1.0
        return self.total_scroll_events / total


# =============================================================================
# EYE LANDMARK CONSTANTS
# =============================================================================

# Right eye landmarks
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
RIGHT_IRIS = 473
RIGHT_EYE_LEFT_CORNER = 33
RIGHT_EYE_RIGHT_CORNER = 133
RIGHT_EYE_UPPER_1 = 160
RIGHT_EYE_UPPER_2 = 158
RIGHT_EYE_LOWER_1 = 144
RIGHT_EYE_LOWER_2 = 153

# Left eye landmarks
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
LEFT_IRIS = 468
LEFT_EYE_LEFT_CORNER = 362
LEFT_EYE_RIGHT_CORNER = 263
LEFT_EYE_UPPER_1 = 387
LEFT_EYE_UPPER_2 = 385
LEFT_EYE_LOWER_1 = 373
LEFT_EYE_LOWER_2 = 380


# =============================================================================
# EYE TRACKER CLASS
# =============================================================================

class EyeTracker:
    """Handles all eye tracking and analysis"""

    def __init__(self, config: Config):
        self.config = config

        # MediaPipe setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Calibration
        self.calib_top_val: Optional[float] = None
        self.calib_bottom_val: Optional[float] = None
        self.calib_history: deque = deque(maxlen=100)  # For auto-adjustment

        # Dual buffer smoothing (Phase 1.3)
        self.fast_buffer: deque = deque(maxlen=config.fast_buffer_size)
        self.trend_buffer: deque = deque(maxlen=config.trend_buffer_size)
        self.ema_value: float = 0.5

        # Position history for saccade detection
        self.position_history: deque = deque(maxlen=60)  # ~2 seconds at 30fps

        # Blink state (Phase 1.2)
        self.blink_state = BlinkState.OPEN
        self.blink_start_time: float = 0
        self.blink_recovery_end: float = 0
        self.blink_history: deque = deque(maxlen=300)  # Track blinks over 5 minutes

        # Saccade detection (Phase 2.1)
        self.recent_saccades: deque = deque(maxlen=30)  # Last 3 seconds
        self.reading_saccade_count: int = 0

        # Reading line tracking (Phase 2.2)
        self.reading_line_history: deque = deque(maxlen=10)
        self.current_reading_line: float = 0.5

        # Current eye data
        self.left_eye = EyeData()
        self.right_eye = EyeData()
        self.averaged_position: float = 0.5
        self.horizontal_position: float = 0.5
        self.confidence: float = 0.0

    def process_frame(self, rgb_image: np.ndarray, w: int, h: int) -> bool:
        """Process a frame and extract eye data"""
        results = self.face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            self.confidence = 0.0
            return False

        landmarks = results.multi_face_landmarks[0].landmark

        # Extract both eyes (Phase 1.1)
        self.right_eye = self._extract_eye_data(landmarks, w, h, 'right')
        self.left_eye = self._extract_eye_data(landmarks, w, h, 'left')

        # Average both eyes
        self._compute_averaged_position()

        # Update blink state (Phase 1.2)
        self._update_blink_state()

        # Update position history
        current_time = time.time()
        self.position_history.append({
            'x': self.horizontal_position,
            'y': self.averaged_position,
            'timestamp': current_time
        })

        # Detect saccades (Phase 2.1)
        self._detect_saccades()

        return True

    def _extract_eye_data(self, landmarks, w: int, h: int, eye: str) -> EyeData:
        """Extract data for a single eye"""
        data = EyeData()

        try:
            if eye == 'right':
                top_idx, bottom_idx, iris_idx = RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS
                left_corner_idx, right_corner_idx = RIGHT_EYE_LEFT_CORNER, RIGHT_EYE_RIGHT_CORNER
                upper1, upper2 = RIGHT_EYE_UPPER_1, RIGHT_EYE_UPPER_2
                lower1, lower2 = RIGHT_EYE_LOWER_1, RIGHT_EYE_LOWER_2
            else:
                top_idx, bottom_idx, iris_idx = LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS
                left_corner_idx, right_corner_idx = LEFT_EYE_LEFT_CORNER, LEFT_EYE_RIGHT_CORNER
                upper1, upper2 = LEFT_EYE_UPPER_1, LEFT_EYE_UPPER_2
                lower1, lower2 = LEFT_EYE_LOWER_1, LEFT_EYE_LOWER_2

            # Get positions
            data.top_pos = np.array([landmarks[top_idx].x * w, landmarks[top_idx].y * h])
            data.bottom_pos = np.array([landmarks[bottom_idx].x * w, landmarks[bottom_idx].y * h])
            data.iris_pos = np.array([landmarks[iris_idx].x * w, landmarks[iris_idx].y * h])
            data.left_corner = np.array([landmarks[left_corner_idx].x * w, landmarks[left_corner_idx].y * h])
            data.right_corner = np.array([landmarks[right_corner_idx].x * w, landmarks[right_corner_idx].y * h])

            # Calculate vertical ratio (how far down the iris is)
            eye_height = np.linalg.norm(data.top_pos - data.bottom_pos)
            if eye_height > 0:
                dist_to_top = np.linalg.norm(data.iris_pos - data.top_pos)
                data.vertical_ratio = dist_to_top / eye_height
                data.is_valid = True

            # Calculate horizontal ratio (for saccade detection)
            eye_width = np.linalg.norm(data.left_corner - data.right_corner)
            if eye_width > 0:
                dist_to_left = np.linalg.norm(data.iris_pos - data.left_corner)
                data.horizontal_ratio = dist_to_left / eye_width

            # Calculate Eye Aspect Ratio (EAR) for blink detection
            # EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
            p1 = data.left_corner
            p4 = data.right_corner
            p2 = np.array([landmarks[upper1].x * w, landmarks[upper1].y * h])
            p3 = np.array([landmarks[upper2].x * w, landmarks[upper2].y * h])
            p5 = np.array([landmarks[lower2].x * w, landmarks[lower2].y * h])
            p6 = np.array([landmarks[lower1].x * w, landmarks[lower1].y * h])

            ear_num = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
            ear_den = 2 * np.linalg.norm(p1 - p4)
            if ear_den > 0:
                data.ear = ear_num / ear_den

            # Confidence based on landmark visibility
            data.confidence = min(landmarks[iris_idx].visibility if hasattr(landmarks[iris_idx], 'visibility') else 1.0, 1.0)

        except (IndexError, AttributeError):
            data.is_valid = False

        return data

    def _compute_averaged_position(self):
        """Compute averaged position from both eyes (Phase 1.1)"""
        valid_eyes = []
        weights = []

        if self.right_eye.is_valid:
            valid_eyes.append(self.right_eye)
            weights.append(self.right_eye.confidence if self.right_eye.confidence > 0 else 0.5)

        if self.left_eye.is_valid:
            valid_eyes.append(self.left_eye)
            weights.append(self.left_eye.confidence if self.left_eye.confidence > 0 else 0.5)

        if not valid_eyes:
            self.confidence = 0.0
            return

        # Weighted average
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]

        # Vertical position (for scrolling)
        vertical = sum(eye.vertical_ratio * w for eye, w in zip(valid_eyes, weights))

        # Horizontal position (for saccade detection)
        horizontal = sum(eye.horizontal_ratio * w for eye, w in zip(valid_eyes, weights))

        # Apply dual-buffer smoothing (Phase 1.3)
        self.fast_buffer.append(vertical)
        self.trend_buffer.append(vertical)

        # Fast buffer for display (responsive)
        fast_avg = sum(self.fast_buffer) / len(self.fast_buffer)

        # Trend buffer for decisions (stable)
        trend_avg = sum(self.trend_buffer) / len(self.trend_buffer)

        # EMA for additional smoothing
        self.ema_value = self.config.ema_alpha * vertical + (1 - self.config.ema_alpha) * self.ema_value

        # Use trend average for scroll decisions
        self.averaged_position = trend_avg
        self.horizontal_position = horizontal

        # Combined confidence
        avg_ear = sum(eye.ear for eye in valid_eyes) / len(valid_eyes)
        self.confidence = min(len(valid_eyes) / 2.0, 1.0) * (0.5 + 0.5 * min(avg_ear / 0.3, 1.0))

    def _update_blink_state(self):
        """Update blink detection state machine (Phase 1.2)"""
        # Get average EAR from both eyes
        ears = []
        if self.right_eye.is_valid:
            ears.append(self.right_eye.ear)
        if self.left_eye.is_valid:
            ears.append(self.left_eye.ear)

        if not ears:
            return

        avg_ear = sum(ears) / len(ears)
        current_time = time.time()

        is_closed = avg_ear < self.config.ear_threshold

        # State machine transitions
        if self.blink_state == BlinkState.OPEN:
            if is_closed:
                self.blink_state = BlinkState.CLOSING
                self.blink_start_time = current_time

        elif self.blink_state == BlinkState.CLOSING:
            if is_closed:
                self.blink_state = BlinkState.CLOSED
            else:
                self.blink_state = BlinkState.OPEN

        elif self.blink_state == BlinkState.CLOSED:
            if not is_closed:
                self.blink_state = BlinkState.OPENING
                self.blink_recovery_end = current_time + (self.config.blink_recovery_ms / 1000)
                # Record blink
                self.blink_history.append(current_time)

        elif self.blink_state == BlinkState.OPENING:
            if current_time >= self.blink_recovery_end:
                self.blink_state = BlinkState.OPEN

    def _detect_saccades(self):
        """Detect eye saccades for reading pattern analysis (Phase 2.1)"""
        if len(self.position_history) < 3:
            return

        # Get recent positions
        recent = list(self.position_history)[-3:]

        # Calculate velocity
        dt = recent[-1]['timestamp'] - recent[0]['timestamp']
        if dt <= 0:
            return

        dx = recent[-1]['x'] - recent[0]['x']
        dy = recent[-1]['y'] - recent[0]['y']

        # Convert to approximate degrees (rough estimate)
        # Assuming typical viewing distance and screen size
        velocity_x = abs(dx * 60) / dt  # Rough degrees/second
        velocity_y = abs(dy * 60) / dt
        velocity = np.sqrt(velocity_x**2 + velocity_y**2)

        # Check if it's a saccade
        if velocity > self.config.saccade_velocity_threshold:
            # Determine direction
            if abs(dx) > abs(dy):
                direction = 'right' if dx > 0 else 'left'
            else:
                direction = 'down' if dy > 0 else 'up'

            # Check if it's a reading saccade (left-to-right, appropriate amplitude)
            amplitude = abs(dx) * 30  # Rough degree estimate
            is_reading = (
                direction == 'right' and
                self.config.saccade_min_amplitude <= amplitude <= self.config.saccade_max_amplitude
            )

            saccade = SaccadeEvent(
                start_pos=(recent[0]['x'], recent[0]['y']),
                end_pos=(recent[-1]['x'], recent[-1]['y']),
                velocity=velocity,
                direction=direction,
                timestamp=recent[-1]['timestamp'],
                is_reading_saccade=is_reading
            )

            self.recent_saccades.append(saccade)

            # Update reading line (Phase 2.2)
            if is_reading:
                self.reading_line_history.append(recent[-1]['y'])

    def get_normalized_position(self) -> Optional[float]:
        """Get normalized vertical position (0=top, 1=bottom)"""
        if self.calib_top_val is None or self.calib_bottom_val is None:
            return None

        full_range = self.calib_bottom_val - self.calib_top_val
        if abs(full_range) < 0.001:
            full_range = 0.001

        norm_pos = (self.averaged_position - self.calib_top_val) / full_range
        return np.clip(norm_pos, 0, 1)

    def is_blinking(self) -> bool:
        """Check if currently blinking or recovering from blink"""
        return self.blink_state in (BlinkState.CLOSING, BlinkState.CLOSED, BlinkState.OPENING)

    def get_blink_rate(self) -> float:
        """Get blinks per minute over last 5 minutes"""
        current_time = time.time()
        cutoff = current_time - 300  # 5 minutes
        recent_blinks = [t for t in self.blink_history if t > cutoff]

        # Calculate rate
        if len(recent_blinks) < 2:
            return 15.0  # Default normal rate

        duration_minutes = (current_time - recent_blinks[0]) / 60
        if duration_minutes > 0:
            return len(recent_blinks) / duration_minutes
        return 15.0

    def get_reading_saccade_rate(self) -> float:
        """Get reading saccades per second over last 3 seconds"""
        current_time = time.time()
        cutoff = current_time - 3.0
        reading_saccades = [s for s in self.recent_saccades
                          if s.timestamp > cutoff and s.is_reading_saccade]
        return len(reading_saccades) / 3.0

    def get_reading_progression(self) -> float:
        """Get slope of reading progression (positive = reading down)"""
        if len(self.reading_line_history) < 3:
            return 0.0

        y_values = list(self.reading_line_history)
        x_values = list(range(len(y_values)))

        # Simple linear regression
        n = len(y_values)
        sum_x = sum(x_values)
        sum_y = sum(y_values)
        sum_xy = sum(x * y for x, y in zip(x_values, y_values))
        sum_xx = sum(x * x for x in x_values)

        denom = n * sum_xx - sum_x * sum_x
        if denom == 0:
            return 0.0

        slope = (n * sum_xy - sum_x * sum_y) / denom
        return slope

    def calibrate(self, position: str) -> bool:
        """Record calibration value"""
        if len(self.fast_buffer) == 0:
            return False

        value = sum(self.fast_buffer) / len(self.fast_buffer)

        if position == 'top':
            self.calib_top_val = value
        elif position == 'bottom':
            self.calib_bottom_val = value

        return True

    def auto_adjust_calibration(self):
        """Gradually adjust calibration based on observed range (Phase 4.1)"""
        if len(self.calib_history) < 10:
            return

        values = list(self.calib_history)

        # Get 5th and 95th percentiles
        sorted_vals = sorted(values)
        p5 = sorted_vals[int(len(sorted_vals) * 0.05)]
        p95 = sorted_vals[int(len(sorted_vals) * 0.95)]

        # Gradual drift toward observed range
        if self.calib_top_val is not None:
            diff = p5 - self.calib_top_val
            if abs(diff) > self.config.posture_change_threshold:
                # Significant change - might need recalibration
                pass
            else:
                self.calib_top_val += diff * self.config.auto_calibration_drift

        if self.calib_bottom_val is not None:
            diff = p95 - self.calib_bottom_val
            if abs(diff) > self.config.posture_change_threshold:
                pass
            else:
                self.calib_bottom_val += diff * self.config.auto_calibration_drift

    def clear_buffers(self):
        """Clear all history buffers"""
        self.fast_buffer.clear()
        self.trend_buffer.clear()
        self.position_history.clear()
        self.recent_saccades.clear()
        self.reading_line_history.clear()


# =============================================================================
# SCROLL CONTROLLER CLASS
# =============================================================================

class ScrollController:
    """Handles intelligent scrolling with natural motion"""

    def __init__(self, config: Config, profile: ReadingProfile):
        self.config = config
        self.profile = profile

        # State
        self.reading_state = ReadingState.IDLE
        self.current_zone = ScrollZone.COMFORT

        # Timing
        self.time_entered_zone: float = 0
        self.last_scroll_time: float = 0
        self.last_manual_scroll_time: float = 0
        self.pause_cooldown_end: float = 0

        # Momentum system (Phase 3.2)
        self.scroll_velocity: float = 0
        self.target_velocity: float = 0
        self.last_frame_time: float = time.time()

        # Accumulated scroll for sub-pixel precision
        self.scroll_accumulator: float = 0

        # Statistics
        self.scroll_events: int = 0

    def update(self, eye_tracker: EyeTracker, dt: float) -> Tuple[int, str, Tuple[int, int, int]]:
        """
        Update scroll state and return (scroll_amount, status_text, status_color)
        """
        scroll_amount = 0
        status_text = "Steady"
        color = (0, 255, 0)  # Green

        norm_pos = eye_tracker.get_normalized_position()
        if norm_pos is None:
            return 0, "No tracking", (128, 128, 128)

        # Check for blink - pause during blinks (Phase 1.2)
        if eye_tracker.is_blinking():
            status_text = "Blink detected"
            color = (255, 255, 0)  # Yellow
            self._decelerate(dt)
            return 0, status_text, color

        # Check for manual scroll override
        if time.time() < self.last_manual_scroll_time + self.config.manual_override_duration:
            remaining = self.last_manual_scroll_time + self.config.manual_override_duration - time.time()
            status_text = f"Manual override ({remaining:.1f}s)"
            color = (255, 165, 0)  # Orange
            self._decelerate(dt)
            return 0, status_text, color

        # Check for pause cooldown
        if time.time() < self.pause_cooldown_end:
            status_text = "Cooldown"
            color = (255, 255, 0)
            self._decelerate(dt)
            return 0, status_text, color

        # Determine zone (Phase 3.1)
        zone = self._get_zone(norm_pos)

        # Check for reading patterns (Phase 2)
        saccade_rate = eye_tracker.get_reading_saccade_rate()
        is_reading = saccade_rate > 1.0  # At least 1 saccade/sec
        reading_progression = eye_tracker.get_reading_progression()

        # Zone handling
        if zone == ScrollZone.COMFORT:
            self.time_entered_zone = 0
            self.reading_state = ReadingState.IDLE
            self._decelerate(dt)
            status_text = "Comfort zone"
            color = (0, 255, 0)

        elif zone == ScrollZone.ANTICIPATION:
            # Very slow anticipatory scroll
            if self.time_entered_zone == 0:
                self.time_entered_zone = time.time()

            elapsed = time.time() - self.time_entered_zone

            if elapsed > self.config.activation_delay:
                if is_reading or reading_progression > 0:
                    self.reading_state = ReadingState.READING
                    self.target_velocity = self.config.scroll_speed_anticipation
                    scroll_amount = self._update_scroll(dt)
                    status_text = "Anticipating..."
                    color = (144, 238, 144)  # Light green
                else:
                    status_text = "Waiting for reading..."
                    color = (255, 255, 0)
            else:
                status_text = f"Activating ({elapsed:.1f}s)"
                color = (255, 255, 0)

        elif zone == ScrollZone.ACTIVE:
            if self.time_entered_zone == 0:
                self.time_entered_zone = time.time()

            elapsed = time.time() - self.time_entered_zone

            if elapsed > self.config.activation_delay:
                self.reading_state = ReadingState.READING

                # Calculate intensity within zone
                zone_start = self.config.zone_anticipation_end
                zone_end = self.config.zone_active_end
                intensity = (norm_pos - zone_start) / (zone_end - zone_start)
                intensity = np.clip(intensity, 0, 1)

                self.target_velocity = self.config.scroll_speed_active * (0.5 + 0.5 * intensity)
                scroll_amount = self._update_scroll(dt)

                status_text = f"Reading ({int(intensity * 100)}%)"
                color = (0, 200, 255)  # Cyan
            else:
                status_text = f"Activating ({elapsed:.1f}s)"
                color = (255, 255, 0)

        elif zone == ScrollZone.URGENT:
            if self.time_entered_zone == 0:
                self.time_entered_zone = time.time()

            elapsed = time.time() - self.time_entered_zone

            if elapsed > self.config.activation_delay * 0.5:  # Faster activation in urgent zone
                self.reading_state = ReadingState.READING
                self.target_velocity = self.config.scroll_speed_urgent
                scroll_amount = self._update_scroll(dt)

                status_text = "Urgent scroll"
                color = (0, 0, 255)  # Red
            else:
                status_text = f"Urgent ({elapsed:.1f}s)"
                color = (255, 100, 100)

        # Check for pause conditions (Phase 3.3)
        if self.reading_state == ReadingState.READING:
            if self._should_pause(eye_tracker, norm_pos):
                self.reading_state = ReadingState.PAUSED
                self.pause_cooldown_end = time.time() + self.config.pause_cooldown
                scroll_amount = 0
                status_text = "Paused"
                color = (255, 200, 0)

        return scroll_amount, status_text, color

    def _get_zone(self, norm_pos: float) -> ScrollZone:
        """Determine which scroll zone the eye position is in"""
        if norm_pos < self.config.zone_comfort_end:
            zone = ScrollZone.COMFORT
        elif norm_pos < self.config.zone_anticipation_end:
            zone = ScrollZone.ANTICIPATION
        elif norm_pos < self.config.zone_active_end:
            zone = ScrollZone.ACTIVE
        else:
            zone = ScrollZone.URGENT

        # Reset timer on zone change
        if zone != self.current_zone:
            self.time_entered_zone = 0

        self.current_zone = zone
        return zone

    def _update_scroll(self, dt: float) -> int:
        """Update scroll with momentum and natural motion (Phase 3.2)"""
        # Accelerate toward target velocity
        accel_rate = 2.0  # units per second^2

        if self.scroll_velocity < self.target_velocity:
            self.scroll_velocity = min(
                self.scroll_velocity + accel_rate * dt,
                self.target_velocity
            )
        else:
            self.scroll_velocity = max(
                self.scroll_velocity - accel_rate * dt,
                self.target_velocity
            )

        # Apply profile multiplier
        adjusted_velocity = self.scroll_velocity * self.profile.scroll_speed_multiplier

        # Add micro-variation for natural feel
        variation = random.uniform(0.85, 1.15)
        adjusted_velocity *= variation

        # Accumulate scroll
        self.scroll_accumulator += adjusted_velocity * dt * 60  # Normalize to ~60fps

        # Extract integer scroll amount
        scroll_amount = int(self.scroll_accumulator)
        self.scroll_accumulator -= scroll_amount

        if scroll_amount != 0:
            self.scroll_events += 1

        return -scroll_amount  # Negative for scroll down

    def _decelerate(self, dt: float):
        """Smoothly decelerate scroll"""
        decel_rate = 5.0
        if self.scroll_velocity > 0:
            self.scroll_velocity = max(0, self.scroll_velocity - decel_rate * dt)
        self.target_velocity = 0

    def _should_pause(self, eye_tracker: EyeTracker, norm_pos: float) -> bool:
        """Determine if scrolling should pause (Phase 3.3)"""
        # Check for lack of reading saccades
        saccade_rate = eye_tracker.get_reading_saccade_rate()
        if saccade_rate < 0.3:  # Very few reading saccades
            # Check if eyes are fixated in middle of screen
            if 0.3 < norm_pos < 0.7:
                return True

        # Check for increased blink rate (cognitive load)
        blink_rate = eye_tracker.get_blink_rate()
        if blink_rate > self.config.fatigue_blink_rate_high * 1.5:  # Very high blink rate
            return True

        return False

    def notify_manual_scroll(self):
        """Called when user manually scrolls"""
        self.last_manual_scroll_time = time.time()
        self.scroll_velocity = 0
        self.target_velocity = 0
        self.scroll_accumulator = 0


# =============================================================================
# READING ANALYZER CLASS
# =============================================================================

class ReadingAnalyzer:
    """Analyzes reading patterns and adapts behavior (Phase 2.3)"""

    def __init__(self, config: Config, profile: ReadingProfile):
        self.config = config
        self.profile = profile

        # Line timing
        self.line_timestamps: deque = deque(maxlen=50)
        self.current_line_start: float = time.time()

        # Speed tracking
        self.reading_speeds: deque = deque(maxlen=100)

    def update(self, eye_tracker: EyeTracker):
        """Update reading analysis"""
        progression = eye_tracker.get_reading_progression()

        # Detect line completion
        if progression > 0.1:  # Significant downward movement
            line_duration = time.time() - self.current_line_start
            if 0.5 < line_duration < 10:  # Reasonable line reading time
                self.line_timestamps.append(time.time())
                self.reading_speeds.append(line_duration)
                self.current_line_start = time.time()

        # Update profile
        if len(self.reading_speeds) >= 5:
            self.profile.avg_line_duration = sum(self.reading_speeds) / len(self.reading_speeds)
            self.profile.lines_per_minute = 60.0 / self.profile.avg_line_duration if self.profile.avg_line_duration > 0 else 30.0

        # Update blink rate
        self.profile.blink_rate = eye_tracker.get_blink_rate()

    def get_fatigue_level(self) -> float:
        """Calculate fatigue level from 0 (fresh) to 1 (tired)"""
        fatigue = 0.0

        # Blink rate factor
        if self.profile.blink_rate > self.config.fatigue_blink_rate_high:
            fatigue += 0.3 * min((self.profile.blink_rate - self.config.fatigue_blink_rate_high) / 10, 1.0)

        # Reading speed slowdown
        if len(self.reading_speeds) >= 10:
            recent = list(self.reading_speeds)[-5:]
            earlier = list(self.reading_speeds)[-10:-5]
            recent_avg = sum(recent) / len(recent)
            earlier_avg = sum(earlier) / len(earlier)

            if recent_avg > earlier_avg * 1.3:  # 30% slower
                fatigue += 0.3

        self.profile.fatigue_level = np.clip(fatigue, 0, 1)
        return self.profile.fatigue_level


# =============================================================================
# UI RENDERER CLASS
# =============================================================================

class UIRenderer:
    """Handles all visual feedback (Phase 5.1)"""

    def __init__(self, config: Config):
        self.config = config
        self.last_activity_time: float = time.time()
        self.ui_visible: bool = True
        self.debug_mode: bool = False

    def draw_intro(self, image: np.ndarray, w: int, h: int):
        """Draw intro screen"""
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)

        self._draw_centered(image, "EYE TRACKING READER", h//2 - 100, (255, 255, 255), 1.8)
        self._draw_centered(image, "Adaptive Auto-Scroll System", h//2 - 50, (200, 200, 200), 0.8)
        self._draw_centered(image, "Press [SPACE] to Calibrate", h//2 + 50, (0, 255, 0), 1.0)
        self._draw_centered(image, "[Q] Quit  [D] Debug  [1-3] Presets", h//2 + 100, (150, 150, 150), 0.6)

    def draw_calibration(self, image: np.ndarray, w: int, h: int, position: str):
        """Draw calibration screen"""
        if position == 'top':
            cv2.circle(image, (w//2, 50), 35, (0, 255, 255), -1)
            cv2.circle(image, (w//2, 50), 30, (255, 255, 0), -1)
            self._draw_centered(image, "LOOK AT THE TOP CIRCLE", h//2, (255, 255, 255), 1.0)
        else:
            cv2.circle(image, (w//2, h-50), 35, (0, 255, 255), -1)
            cv2.circle(image, (w//2, h-50), 30, (255, 255, 0), -1)
            self._draw_centered(image, "LOOK AT THE BOTTOM CIRCLE", h//2, (255, 255, 255), 1.0)

        self._draw_centered(image, "Press [SPACE] when ready", h//2 + 50, (0, 255, 0), 0.8)

    def draw_running(self, image: np.ndarray, w: int, h: int,
                     norm_pos: float, status_text: str, color: Tuple[int, int, int],
                     eye_tracker: EyeTracker, profile: ReadingProfile, stats: SessionStats):
        """Draw running state UI"""
        self.last_activity_time = time.time()

        # Sidebar
        self._draw_sidebar(image, w, h, norm_pos, color)

        # Status text
        cv2.putText(image, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # Confidence indicator
        conf_text = f"Confidence: {int(eye_tracker.confidence * 100)}%"
        cv2.putText(image, conf_text, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Reading stats
        lpm = f"Lines/min: {profile.lines_per_minute:.1f}"
        cv2.putText(image, lpm, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Blink rate
        blink_text = f"Blinks/min: {profile.blink_rate:.1f}"
        blink_color = (0, 255, 0) if profile.blink_rate < 25 else (0, 255, 255) if profile.blink_rate < 35 else (0, 0, 255)
        cv2.putText(image, blink_text, (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, blink_color, 1)

        # Debug overlay
        if self.debug_mode:
            self._draw_debug(image, w, h, eye_tracker, profile, stats)

    def _draw_sidebar(self, image: np.ndarray, w: int, h: int,
                      norm_pos: float, indicator_color: Tuple[int, int, int]):
        """Draw the scroll zone sidebar"""
        bar_x = w - self.config.sidebar_width - 20
        bar_h = self.config.sidebar_height
        bar_w = self.config.sidebar_width - 20
        y_start = (h - bar_h) // 2

        # Background
        cv2.rectangle(image, (bar_x, y_start), (bar_x + bar_w, y_start + bar_h), (30, 30, 30), -1)

        # Zone colors (gradient effect)
        zones = [
            (0, self.config.zone_comfort_end, (50, 100, 50)),      # Comfort - dark green
            (self.config.zone_comfort_end, self.config.zone_anticipation_end, (50, 100, 100)),  # Anticipation - teal
            (self.config.zone_anticipation_end, self.config.zone_active_end, (50, 50, 150)),    # Active - blue
            (self.config.zone_active_end, 1.0, (100, 50, 50))      # Urgent - red
        ]

        for start, end, color in zones:
            y1 = y_start + int(start * bar_h)
            y2 = y_start + int(end * bar_h)
            cv2.rectangle(image, (bar_x, y1), (bar_x + bar_w, y2), color, -1)

        # Border
        cv2.rectangle(image, (bar_x, y_start), (bar_x + bar_w, y_start + bar_h), (100, 100, 100), 2)

        # Eye position indicator
        ind_y = int(norm_pos * bar_h)
        ind_y = np.clip(ind_y, 5, bar_h - 5)

        # Glow effect
        cv2.circle(image, (bar_x + bar_w//2, y_start + ind_y), 15, indicator_color, -1)
        cv2.circle(image, (bar_x + bar_w//2, y_start + ind_y), 12, (255, 255, 255), -1)
        cv2.circle(image, (bar_x + bar_w//2, y_start + ind_y), 8, indicator_color, -1)

        # Zone labels
        cv2.putText(image, "Comfort", (bar_x - 70, y_start + int(bar_h * 0.35)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        cv2.putText(image, "Active", (bar_x - 55, y_start + int(bar_h * 0.90)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    def _draw_debug(self, image: np.ndarray, w: int, h: int,
                    eye_tracker: EyeTracker, profile: ReadingProfile, stats: SessionStats):
        """Draw debug overlay (Phase 5.3)"""
        # Semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 150), (350, 450), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)

        y = 175
        line_height = 20

        debug_info = [
            f"=== DEBUG MODE ===",
            f"Raw position: {eye_tracker.averaged_position:.4f}",
            f"Horizontal: {eye_tracker.horizontal_position:.4f}",
            f"Calib top: {eye_tracker.calib_top_val:.4f}" if eye_tracker.calib_top_val else "Calib top: None",
            f"Calib bottom: {eye_tracker.calib_bottom_val:.4f}" if eye_tracker.calib_bottom_val else "Calib bottom: None",
            f"",
            f"Left eye EAR: {eye_tracker.left_eye.ear:.3f}",
            f"Right eye EAR: {eye_tracker.right_eye.ear:.3f}",
            f"Blink state: {eye_tracker.blink_state.name}",
            f"",
            f"Saccade rate: {eye_tracker.get_reading_saccade_rate():.2f}/s",
            f"Reading progress: {eye_tracker.get_reading_progression():.4f}",
            f"",
            f"Session time: {(time.time() - stats.start_time)/60:.1f} min",
            f"Scroll events: {stats.total_scroll_events}",
            f"Accuracy: {stats.get_accuracy()*100:.1f}%",
        ]

        for line in debug_info:
            cv2.putText(image, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            y += line_height

    def _draw_centered(self, image: np.ndarray, text: str, y: int,
                       color: Tuple[int, int, int], scale: float):
        """Draw centered text"""
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
        x = (image.shape[1] - text_size[0]) // 2
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

    def toggle_debug(self):
        """Toggle debug mode"""
        self.debug_mode = not self.debug_mode


# =============================================================================
# PROFILE MANAGER
# =============================================================================

class ProfileManager:
    """Manages saving/loading profiles and config"""

    def __init__(self, profile_path: str = "eye_tracker_profile.json"):
        self.profile_path = Path(profile_path)

    def save(self, config: Config, profile: ReadingProfile, calibration: dict):
        """Save configuration and profile"""
        data = {
            'config': config.to_dict(),
            'profile': profile.to_dict(),
            'calibration': calibration,
            'saved_at': time.time()
        }

        with open(self.profile_path, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self) -> Tuple[Optional[Config], Optional[ReadingProfile], Optional[dict]]:
        """Load configuration and profile"""
        if not self.profile_path.exists():
            return None, None, None

        try:
            with open(self.profile_path, 'r') as f:
                data = json.load(f)

            config = Config.from_dict(data.get('config', {}))
            profile = ReadingProfile.from_dict(data.get('profile', {}))
            calibration = data.get('calibration', {})

            return config, profile, calibration
        except (json.JSONDecodeError, KeyError):
            return None, None, None


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class EyeTrackerApp:
    """Main application class"""

    def __init__(self):
        # Load or create config/profile
        self.profile_manager = ProfileManager()
        saved_config, saved_profile, saved_calibration = self.profile_manager.load()

        self.config = saved_config or Config()
        self.profile = saved_profile or ReadingProfile()

        # Initialize components
        self.eye_tracker = EyeTracker(self.config)
        self.scroll_controller = ScrollController(self.config, self.profile)
        self.reading_analyzer = ReadingAnalyzer(self.config, self.profile)
        self.ui_renderer = UIRenderer(self.config)

        # Apply saved calibration
        if saved_calibration:
            self.eye_tracker.calib_top_val = saved_calibration.get('top')
            self.eye_tracker.calib_bottom_val = saved_calibration.get('bottom')

        # Session stats
        self.stats = SessionStats()

        # State
        self.current_state = AppState.INTRO
        self.last_frame_time = time.time()
        self.last_auto_calibration = time.time()

        # Video capture
        self.cap = cv2.VideoCapture(0)
        self.window_name = "Eye Tracker Reader"

    def run(self):
        """Main application loop"""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            success, image = self.cap.read()
            if not success:
                break

            # Timing
            current_time = time.time()
            dt = current_time - self.last_frame_time
            self.last_frame_time = current_time

            # Process frame
            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, _ = image.shape

            # Track eyes
            tracking_success = self.eye_tracker.process_frame(rgb_image, w, h)

            # State machine
            if self.current_state == AppState.INTRO:
                self._handle_intro(image, w, h)
            elif self.current_state == AppState.CALIB_TOP:
                self._handle_calib_top(image, w, h)
            elif self.current_state == AppState.CALIB_BOTTOM:
                self._handle_calib_bottom(image, w, h)
            elif self.current_state == AppState.RUNNING:
                self._handle_running(image, w, h, dt, tracking_success)

            # Display
            cv2.imshow(self.window_name, image)

            # Handle input
            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key):
                break

        self._cleanup()

    def _handle_intro(self, image: np.ndarray, w: int, h: int):
        """Handle intro state"""
        self.ui_renderer.draw_intro(image, w, h)

    def _handle_calib_top(self, image: np.ndarray, w: int, h: int):
        """Handle top calibration"""
        self.ui_renderer.draw_calibration(image, w, h, 'top')

    def _handle_calib_bottom(self, image: np.ndarray, w: int, h: int):
        """Handle bottom calibration"""
        self.ui_renderer.draw_calibration(image, w, h, 'bottom')

    def _handle_running(self, image: np.ndarray, w: int, h: int, dt: float, tracking_success: bool):
        """Handle running state"""
        if not tracking_success:
            self.ui_renderer.draw_running(image, w, h, 0.5, "No face detected", (128, 128, 128),
                                         self.eye_tracker, self.profile, self.stats)
            return

        # Update reading analyzer
        self.reading_analyzer.update(self.eye_tracker)

        # Update scroll controller
        scroll_amount, status_text, color = self.scroll_controller.update(self.eye_tracker, dt)

        # Execute scroll
        if scroll_amount != 0:
            pyautogui.scroll(scroll_amount)
            self.stats.total_scroll_events += 1

        # Auto-calibration (Phase 4.1)
        if time.time() - self.last_auto_calibration > self.config.auto_calibration_interval:
            self.eye_tracker.auto_adjust_calibration()
            self.last_auto_calibration = time.time()

        # Get normalized position for display
        norm_pos = self.eye_tracker.get_normalized_position()
        if norm_pos is None:
            norm_pos = 0.5

        # Draw UI
        self.ui_renderer.draw_running(image, w, h, norm_pos, status_text, color,
                                     self.eye_tracker, self.profile, self.stats)

        # Fatigue check (Phase 4.2)
        fatigue = self.reading_analyzer.get_fatigue_level()
        if fatigue > 0.7:
            session_minutes = (time.time() - self.stats.start_time) / 60
            if session_minutes > self.config.fatigue_session_break_minutes:
                cv2.putText(image, "Consider taking a break!", (w//2 - 150, h - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    def _handle_key(self, key: int) -> bool:
        """Handle keyboard input. Returns False to quit."""
        if key == ord('q'):
            return False

        elif key == ord(' '):
            if self.current_state == AppState.INTRO:
                self.current_state = AppState.CALIB_TOP
                self.eye_tracker.clear_buffers()
                time.sleep(0.3)
            elif self.current_state == AppState.CALIB_TOP:
                if self.eye_tracker.calibrate('top'):
                    self.current_state = AppState.CALIB_BOTTOM
                    self.eye_tracker.clear_buffers()
                    time.sleep(0.3)
            elif self.current_state == AppState.CALIB_BOTTOM:
                if self.eye_tracker.calibrate('bottom'):
                    self.current_state = AppState.RUNNING
                    self.stats.recalibrations += 1
                    self._save_profile()
                    time.sleep(0.3)

        elif key == ord('d'):
            self.ui_renderer.toggle_debug()

        elif key == ord('r'):
            # Recalibrate
            self.current_state = AppState.CALIB_TOP
            self.eye_tracker.clear_buffers()

        elif key == ord('1'):
            self.config.apply_preset('conservative')
            print("Applied conservative preset")
        elif key == ord('2'):
            self.config.apply_preset('balanced')
            print("Applied balanced preset")
        elif key == ord('3'):
            self.config.apply_preset('aggressive')
            print("Applied aggressive preset")

        elif key == ord('b'):
            self.profile.content_type = ContentType.BOOK
            print("Content type: BOOK")
        elif key == ord('f'):
            self.profile.content_type = ContentType.FEED
            print("Content type: FEED")
        elif key == ord('c'):
            self.profile.content_type = ContentType.CODE
            print("Content type: CODE")

        return True

    def _save_profile(self):
        """Save current profile and calibration"""
        calibration = {
            'top': self.eye_tracker.calib_top_val,
            'bottom': self.eye_tracker.calib_bottom_val
        }
        self.profile_manager.save(self.config, self.profile, calibration)

    def _cleanup(self):
        """Clean up resources"""
        self._save_profile()
        self.cap.release()
        cv2.destroyAllWindows()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    app = EyeTrackerApp()
    app.run()
