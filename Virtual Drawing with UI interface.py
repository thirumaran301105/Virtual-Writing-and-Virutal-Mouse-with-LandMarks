import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# 🔹 INCREASE CAMERA RESOLUTION
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Canvas
canvas = None
prev_x, prev_y = None, None

# Brush
brush_color = (0, 255, 0)
brush_thickness = 14
alpha = 0.6

# UI
toolbar_height = 80

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    # ----- UI BAR -----
    cv2.rectangle(frame, (0, 0), (w, toolbar_height), (50, 50, 50), -1)

    buttons = [
        ((20, 10), (100, 70), (0, 0, 255), "RED"),
        ((120, 10), (200, 70), (0, 255, 0), "GREEN"),
        ((220, 10), (300, 70), (255, 0, 0), "BLUE"),
        ((320, 10), (420, 70), (255, 255, 255), "CLEAR")
    ]

    for (x1, y1), (x2, y2), color, text in buttons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.putText(frame, text, (x1 + 5, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark

        ix, iy = int(lm[8].x * w), int(lm[8].y * h)

        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y
        ring_up = lm[16].y < lm[14].y
        pinky_up = lm[20].y < lm[18].y

        # ----- UI TOUCH -----
        if iy < toolbar_height:
            if 20 < ix < 100:
                brush_color = (0, 0, 255)
            elif 120 < ix < 200:
                brush_color = (0, 255, 0)
            elif 220 < ix < 300:
                brush_color = (255, 0, 0)
            elif 320 < ix < 420:
                canvas = np.zeros_like(frame)

            prev_x, prev_y = None, None

        # ----- DRAW (INDEX ONLY) -----
        elif index_up and not middle_up and not ring_up and not pinky_up:
            if prev_x is None:
                prev_x, prev_y = ix, iy
            else:
                ix = int(prev_x + alpha * (ix - prev_x))
                iy = int(prev_y + alpha * (iy - prev_y))

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (ix, iy),
                    brush_color,
                    brush_thickness
                )
                prev_x, prev_y = ix, iy

        else:
            prev_x, prev_y = None, None

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # Merge canvas
    frame = cv2.addWeighted(frame, 1, canvas, 1, 0)

    cv2.imshow("UI Based AR Painting (HD Camera)", frame)

    if cv2.waitKey(1) & 0xFF == ord('e'):
        break

cap.release()
cv2.destroyAllWindows()
