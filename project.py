
# HAND GESTURE VOLUME AND BRIGHTNESS CONTROL

# ---------- STEP 1: IMPORT LIBRARIES ----------
import cv2
import mediapipe as mp
import numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# ---------- STEP 2: MEDIAPIPE SETUP ----------
Hands = mp.solutions.hands

hands = Hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

draw = mp.solutions.drawing_utils

TH = Hands.HandLandmark.THUMB_TIP
IX = Hands.HandLandmark.INDEX_FINGER_TIP

# ---------- STEP 3: AUDIO SETUP ----------
try:
    dev = AudioUtilities.GetDefaultOutputDevice() if hasattr(AudioUtilities, "GetDefaultOutputDevice") else AudioUtilities.GetSpeakers()

    volctl = dev.EndpointVolume.QueryInterface(
        IAudioEndpointVolume
    )

    minv, maxv = volctl.GetVolumeRange()[:2]

except Exception as e:
    print(f"Pycaw error: {e}")
    raise SystemExit

# ---------- STEP 4: WEBCAM SETUP ----------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not accessible.")
    hands.close()
    raise SystemExit

WIN = "Hand Gesture Control"

cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

FAR = 150

# ---------- STEP 5: MAIN LOOP ----------
while True:

    ok, img = cap.read()

    if not ok:
        break

    img = cv2.flip(img, 1)

    h, w = img.shape[:2]

    # ---------- STEP 6: HELP TEXT ----------
    cv2.putText(
        img,
        "Right hand: Volume   Left hand: Brightness   q: quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    res = hands.process(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    )

    # ---------- STEP 7: HAND DETECTION ----------
    if res.multi_hand_landmarks and res.multi_handedness:

        for i, hand in enumerate(res.multi_hand_landmarks):

            label = res.multi_handedness[i].classification[0].label

            draw.draw_landmarks(
                img,
                hand,
                Hands.HAND_CONNECTIONS
            )

            lm = hand.landmark

            tp = (
                int(lm[TH].x * w),
                int(lm[TH].y * h)
            )

            ip = (
                int(lm[IX].x * w),
                int(lm[IX].y * h)
            )

            # Draw thumb and index finger
            cv2.circle(img, tp, 10, (255, 0, 0), cv2.FILLED)

            cv2.circle(img, ip, 10, (255, 0, 0), cv2.FILLED)

            cv2.line(img, tp, ip, (0, 255, 0), 3)

            # ---------- STEP 8: CALCULATE DISTANCE ----------
            dist = np.hypot(
                ip[0] - tp[0],
                ip[1] - tp[1]
            )

            # ---------- STEP 9: VOLUME CONTROL ----------
            if label == "Left":

                v = np.interp(
                    dist,
                    [30, FAR],
                    [minv, maxv]
                )

                try:
                    volctl.SetMasterVolumeLevel(v, None)

                except Exception as e:
                    print(f"Volume error: {e}")

                # Volume bar
                bar = int(
                    np.interp(
                        dist,
                        [30, FAR],
                        [400, 150]
                    )
                )

                pct = int(
                    np.interp(
                        dist,
                        [30, FAR],
                        [0, 100]
                    )
                )

                cv2.rectangle(
                    img,
                    (50, 150),
                    (85, 400),
                    (255, 0, 0),
                    2
                )

                cv2.rectangle(
                    img,
                    (50, bar),
                    (85, 400),
                    (255, 0, 0),
                    cv2.FILLED
                )

                cv2.putText(
                    img,
                    f"{pct}%",
                    (40, 450),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    3
                )

                # Distance text
                cv2.putText(
                    img,
                    "Distance: " + str(int(dist)),
                    (40, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

                # ---------- STEP 10: VOLUME LEVEL ----------
                if pct < 33:
                    level = "Low"

                elif pct < 66:
                    level = "Medium"

                else:
                    level = "High"

                cv2.putText(
                    img,
                    level,
                    (40, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    3
                )

            # ---------- STEP 11: BRIGHTNESS CONTROL ----------
            elif label == "Right":

                b = int(
                    np.interp(
                        dist,
                        [30, FAR],
                        [0, 100]
                    )
                )

                try:
                    sbc.set_brightness(b)

                except Exception as e:
                    print(f"Brightness error: {e}")

                # Brightness bar
                bar = int(
                    np.interp(
                        dist,
                        [30, FAR],
                        [400, 150]
                    )
                )

                x1, x2 = w - 85, w - 50

                cv2.rectangle(
                    img,
                    (x1, 150),
                    (x2, 400),
                    (0, 255, 0),
                    2
                )

                cv2.rectangle(
                    img,
                    (x1, bar),
                    (x2, 400),
                    (0, 255, 0),
                    cv2.FILLED
                )

                cv2.putText(
                    img,
                    f"{b}%",
                    (w - 110, 450),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3
                )

                # Distance text
                cv2.putText(
                    img,
                    "Distance: " + str(int(dist)),
                    (w - 170, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    # ---------- STEP 12: DISPLAY VIDEO ----------
    cv2.imshow(WIN, img)

    k = cv2.waitKey(1) & 0xFF

    if k in (27, ord("q")):
        break

    try:
        if cv2.getWindowProperty(
            WIN,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    except cv2.error:
        break

# ---------- STEP 13: CLEANUP ----------
cap.release()

cv2.destroyAllWindows()

hands.close()

print("Hand Gesture Control stopped.")
