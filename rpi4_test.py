# ===========================
# Hand Tracking (MediaPipe Hands)
# Raspberry Pi 4B + IMX219 (V2 Camera)
# ===========================

from picamera2 import Picamera2
from libcamera import Transform
import cv2
import mediapipe as mp
import time

# -------------------------
# 1. Camera Configuration
# -------------------------
picam2 = Picamera2()  # Create Picamera2 object

config = picam2.create_preview_configuration(
    main={"size": (320, 240), "format": "XRGB8888"},  # Resolution: 320x240, 4-channel input
    transform=Transform(vflip=True)  # Vertical flip
)
picam2.configure(config)
picam2.start()

# -------------------------
# 2. MediaPipe Hands Setup
# -------------------------
mp_hands = mp.solutions.hands  # Load hand detection module
hands = mp_hands.Hands(
    max_num_hands=2,               # Maximum number of hands
    min_detection_confidence=0.6,  # Minimum detection confidence
    min_tracking_confidence=0.6    # Minimum tracking confidence
)
mp_draw = mp.solutions.drawing_utils  # Drawing utility for landmarks

# -------------------------
# 3. FPS Limit Setting
# -------------------------
fps_limit = 15  # Frame rate limit (recommended: 12–15)
frame_interval = 1.0 / fps_limit
last_time = time.time()

# -------------------------
# 4. Real-Time Hand Tracking Loop
# -------------------------
try:
    while True:
        now = time.time()
        if now - last_time < frame_interval:  # Maintain FPS limit
            continue
        last_time = now

        # Capture frame from camera
        frame = picam2.capture_array()

        # Ensure proper color format (convert to 3-channel BGR)
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        # Convert to RGB for MediaPipe input
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Hand detection
        frame_rgb.flags.writeable = False  # Slight performance boost
        results = hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        # Display frame
        cv2.imshow("Hands Preview", frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Cleanup on exit
    picam2.stop()
    cv2.destroyAllWindows()
    hands.close()
