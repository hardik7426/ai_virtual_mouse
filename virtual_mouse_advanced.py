# virtual_mouse_advanced.py
"""
Advanced Virtual Mouse (OpenCV + MediaPipe + PyAutoGUI)
Features:
 - Move mouse with index finger (smoothened)
 - Left click: pinch (index tip + thumb tip) -> short pinch = click
 - Drag: pinch and HOLD -> mouseDown until release (unpinch)
 - Right click: pinch (thumb + middle finger tip)
 - Scroll: index+middle extended and move vertically to scroll
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
import math

# ---------------------------
# Config / tuning parameters
# ---------------------------
SMOOTHING = 6.0            # higher -> smoother but more lag (recommended 5-8)
FRAME_REDUCTION = 100      # Pixels margin from camera edges to ignore (avoid extremes)
CLICK_DIST_THRESHOLD = 40  # pixels - thumb-index pinch threshold for click/drag
RIGHT_CLICK_DIST = 40      # pixels - thumb-middle pinch threshold for right-click
DRAG_HOLD_TIME = 0.55      # seconds - hold pinch this long to start dragging
CLICK_COOLDOWN = 0.25      # seconds - prevent multiple quick clicks
SCROLL_SPEED = 3           # multiplier for scroll amount
SCROLL_THROTTLE = 0.03     # seconds - minimum time between scroll events
MAX_HANDS = 1

# Optional safety: If PyAutoGUI moves mouse to top-left corner, you can abort (default True)
pyautogui.FAILSAFE = True

# ---------------------------
# Initialize
# ---------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera index or permissions.")

# (Optional) set camera resolution (depends on your webcam)
CAM_W = 640
CAM_H = 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

screen_w, screen_h = pyautogui.size()
print(f"Screen size: {screen_w}x{screen_h}")

prev_x, prev_y = 0, 0
prev_index_y_for_scroll = None

pinched = False
pinch_start_time = 0
dragging = False
last_click_time = 0
last_scroll_time = 0
prev_right_pinched = False
prev_pinched = False

def landmark_to_pixel(landmark, frame_w, frame_h):
    return int(landmark.x * frame_w), int(landmark.y * frame_h)

def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

try:
    while True:
        success, img = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        img = cv2.flip(img, 1)  # mirror image for natural control
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frame_h, frame_w, _ = img.shape

        results = hands.process(rgb)

        # Draw UI bounding box for the active area
        cv2.rectangle(img, (FRAME_REDUCTION, FRAME_REDUCTION),
                      (frame_w - FRAME_REDUCTION, frame_h - FRAME_REDUCTION),
                      (255, 0, 255), 2)

        gesture_text = "No Hand"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]  # single hand
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get key landmarks
            lm = hand_landmarks.landmark
            # Tips and PIP indices
            index_tip = landmark_to_pixel(lm[8], frame_w, frame_h)
            index_pip = landmark_to_pixel(lm[6], frame_w, frame_h)
            thumb_tip = landmark_to_pixel(lm[4], frame_w, frame_h)
            middle_tip = landmark_to_pixel(lm[12], frame_w, frame_h)
            middle_pip = landmark_to_pixel(lm[10], frame_w, frame_h)

            # ---------- Cursor movement (index finger)
            # clamp index within the frame reduction box
            ix = np.clip(index_tip[0], FRAME_REDUCTION, frame_w - FRAME_REDUCTION)
            iy = np.clip(index_tip[1], FRAME_REDUCTION, frame_h - FRAME_REDUCTION)

            # Map to screen coordinates
            target_x = np.interp(ix, (FRAME_REDUCTION, frame_w - FRAME_REDUCTION), (0, screen_w))
            target_y = np.interp(iy, (FRAME_REDUCTION, frame_h - FRAME_REDUCTION), (0, screen_h))

            # Smooth the movement (simple exponential smoothing)
            curr_x = prev_x + (target_x - prev_x) / SMOOTHING
            curr_y = prev_y + (target_y - prev_y) / SMOOTHING

            # Move the real mouse
            pyautogui.moveTo(int(curr_x), int(curr_y), _pause=False)

            prev_x, prev_y = curr_x, curr_y

            # ---------- Pinch (left click / drag) detection (thumb + index)
            dist_thumb_index = distance(thumb_tip, index_tip)
            is_pinched = dist_thumb_index < CLICK_DIST_THRESHOLD

            # Detect pinch start / end
            now = time.time()
            if is_pinched and not prev_pinched:
                pinch_start_time = now

            # If pinch maintained long enough, start drag
            if is_pinched and not dragging:
                hold_time = now - pinch_start_time
                if hold_time >= DRAG_HOLD_TIME:
                    # start drag
                    try:
                        pyautogui.mouseDown()
                        dragging = True
                        gesture_text = "Dragging (left)"
                    except Exception as e:
                        print("mouseDown error:", e)

            # Pinch released -> either click (short) or stop dragging
            if (not is_pinched) and prev_pinched:
                pinch_duration = now - pinch_start_time
                if dragging:
                    try:
                        pyautogui.mouseUp()
                    except Exception as e:
                        print("mouseUp error:", e)
                    dragging = False
                    gesture_text = "Drag released"
                else:
                    # short pinch -> left click (with cooldown)
                    if now - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = now
                        gesture_text = "Left Click"

            prev_pinched = is_pinched

            # ---------- Right click: thumb + middle finger pinch
            dist_thumb_middle = distance(thumb_tip, middle_tip)
            is_right_pinched = dist_thumb_middle < RIGHT_CLICK_DIST
            if is_right_pinched and not prev_right_pinched:
                # trigger right click (single shot)
                if time.time() - last_click_time > CLICK_COOLDOWN:
                    pyautogui.click(button='right')
                    last_click_time = time.time()
                    gesture_text = "Right Click"

            prev_right_pinched = is_right_pinched

            # ---------- Scroll: index + middle fingers both up & not pinched
            index_up = index_tip[1] < index_pip[1]   # tip is above pip -> finger up
            middle_up = middle_tip[1] < middle_pip[1]

            if index_up and middle_up and (not is_pinched) and (not is_right_pinched):
                # Use vertical movement of index to scroll
                if prev_index_y_for_scroll is None:
                    prev_index_y_for_scroll = index_tip[1]
                dy = prev_index_y_for_scroll - index_tip[1]  # positive if moved up
                # small movement threshold
                if abs(dy) > 2:
                    if time.time() - last_scroll_time > SCROLL_THROTTLE:
                        scroll_amount = int(dy * SCROLL_SPEED)
                        if scroll_amount != 0:
                            pyautogui.scroll(scroll_amount)
                            gesture_text = "Scrolling"
                            last_scroll_time = time.time()
                    prev_index_y_for_scroll = index_tip[1]
            else:
                prev_index_y_for_scroll = None

            # Draw small circles for important tips
            cv2.circle(img, index_tip, 8, (0, 255, 0), cv2.FILLED)
            cv2.circle(img, thumb_tip, 6, (0, 255, 255), cv2.FILLED)
            cv2.circle(img, middle_tip, 6, (255, 0, 0), cv2.FILLED)

            # If no specific gesture set it to move
            if gesture_text == "No Hand":
                gesture_text = "Move / Ready"

        # Show overlay text and FPS
        cv2.putText(img, f"Mode: {gesture_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(img, "Esc to quit", (10, frame_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("AI Virtual Mouse", img)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break

finally:
    # ensure we release resources and release any held mouse buttons
    try:
        if dragging:
            pyautogui.mouseUp()
    except Exception:
        pass
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
