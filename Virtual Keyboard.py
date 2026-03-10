import cv2
import mediapipe as mp
import numpy as np
import time

# ---------- MediaPipe ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

# ---------- Camera ----------
cap = cv2.VideoCapture(0)

# ---------- Keyboard layout ----------
keys = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M","<"]
]

KEY_W, KEY_H = 60, 60
START_X, START_Y = 40, 40

typed_text = ""

# ---------- Timing ----------
last_press_time = 0
PRESS_DELAY = 0.35

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ---------- Draw keyboard ----------
    key_positions = []   # store once per frame
    for row_i, row in enumerate(keys):
        for col_i, key in enumerate(row):
            x = START_X + col_i * KEY_W
            y = START_Y + row_i * KEY_H
            key_positions.append((x, y, key))
            cv2.rectangle(frame, (x, y), (x+KEY_W, y+KEY_H), (255,255,255), 2)
            cv2.putText(frame, key, (x+18, y+40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # ---------- Hand detection ----------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark

        ix, iy = int(lm[8].x * w), int(lm[8].y * h)
        tx, ty = int(lm[12].x * w), int(lm[12].y * h)

        cv2.circle(frame, (ix, iy), 8, (0,255,0), -1)

        pinch_dist = np.hypot(ix - tx, iy - ty)
        current_time = time.time()

        # ---------- Check key hover ----------
        for x, y, key in key_positions:
            if x < ix < x+KEY_W and y < iy < y+KEY_H:
                cv2.rectangle(frame, (x, y), (x+KEY_W, y+KEY_H), (0,255,0), 3)

                # ---------- Press logic ----------
                if pinch_dist < 30 and current_time - last_press_time > PRESS_DELAY:
                    if key == "<":
                        typed_text = typed_text[:-1]
                    else:
                        typed_text += key
                    last_press_time = current_time
                break  # 🔥 stop checking once key is found

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ---------- Text display ----------
    cv2.rectangle(frame, (40, 260), (760, 330), (40,40,40), -1)
    cv2.putText(frame, typed_text, (50, 315),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Optimized Virtual Keyboard", frame)

    if cv2.waitKey(1) & 0xFF == ord('e'):
        break

cap.release()
cv2.destroyAllWindows()
