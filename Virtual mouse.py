import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Screen size
screen_w, screen_h = pyautogui.size()

# Disable PyAutoGUI fail-safe (optional)
pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Smoothing parameters
prev_x, prev_y = 0, 0
alpha = 0.2  # lower = smoother (0.1–0.3 recommended)

# Click control
click_cooldown = 0.35
last_click_time = 0

# Dead zone (to reduce jitter)
dead_zone = 5

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark

        # Index finger tip
        ix, iy = int(lm[8].x * w), int(lm[8].y * h)

        # Thumb tip
        tx, ty = int(lm[4].x * w), int(lm[4].y * h)

        # Map to screen
        target_x = np.interp(ix, (0, w), (0, screen_w))
        target_y = np.interp(iy, (0, h), (0, screen_h))

        # Dead-zone check
        if abs(target_x - prev_x) > dead_zone or abs(target_y - prev_y) > dead_zone:
            curr_x = prev_x + alpha * (target_x - prev_x)
            curr_y = prev_y + alpha * (target_y - prev_y)
        else:
            curr_x, curr_y = prev_x, prev_y

        pyautogui.moveTo(curr_x, curr_y)
        prev_x, prev_y = curr_x, curr_y

        # Distance for click
        distance = np.hypot(tx - ix, ty - iy)

        # Click with cooldown
        if distance < 30:
            current_time = time.time()
            if current_time - last_click_time > click_cooldown:
                pyautogui.click()
                last_click_time = current_time
                cv2.putText(frame, "CLICK", (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Visuals (minimal)
        cv2.circle(frame, (ix, iy), 8, (0, 255, 0), -1)
        cv2.circle(frame, (tx, ty), 8, (0, 0, 255), -1)
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Optimized Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('e'):
        break

cap.release()
cv2.destroyAllWindows()
