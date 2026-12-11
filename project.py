"""
Hand Gesture Control (Windows)
  - One hand pinches (thumb <-> index) to control VOLUME
  - The other hand pinches to control BRIGHTNESS

Install:  pip install opencv-python mediapipe numpy pycaw comtypes screen-brightness-control
Quit:     press 'q' or ESC, or close the window
"""

import threading
import time

import cv2
import numpy as np
import mediapipe as mp
from comtypes import CLSCTX_ALL
from ctypes import POINTER, cast
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# ---------------- Settings ----------------
# MediaPipe's handedness label assumes a mirrored image, and we flip the frame.
# If the wrong hand controls the wrong thing, just swap these two values.
VOLUME_LABEL = "Left"
BRIGHTNESS_LABEL = "Right"

PINCH_RANGE = (0.20, 1.40)   # pinch distance / hand size  ->  maps to 0..100 %
SMOOTH_ALPHA = 0.25          # 0..1, lower = smoother but slower
MIN_BRIGHTNESS = 5           # never go fully black
BRIGHTNESS_STEP = 2          # only update brightness if it changed by this much
BRIGHTNESS_INTERVAL = 0.10   # seconds between brightness updates

# ---------------- MediaPipe ----------------
Hands = mp.solutions.hands
hands = Hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
draw = mp.solutions.drawing_utils
HL = Hands.HandLandmark
TH, IX = HL.THUMB_TIP, HL.INDEX_FINGER_TIP
WRIST, MID_MCP = HL.WRIST, HL.MIDDLE_FINGER_MCP


# ---------------- Volume (pycaw) ----------------
def get_volume_control():
    dev = (
        AudioUtilities.GetDefaultOutputDevice()
        if hasattr(AudioUtilities, "GetDefaultOutputDevice")
        else AudioUtilities.GetSpeakers()
    )
    if hasattr(dev, "EndpointVolume"):  # newer pycaw
        return dev.EndpointVolume.QueryInterface(IAudioEndpointVolume)
    # older pycaw
    interface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


try:
    volctl = get_volume_control()
except Exception as e:
    print(f"Pycaw error: {e}")
    raise SystemExit(1)


# ---------------- Brightness (background thread) ----------------
class BrightnessWorker(threading.Thread):
    """Sets brightness off the main thread so the video never stutters."""

    def __init__(self):
        super().__init__(daemon=True)
        self.target = None
        self.last = None
        self.running = True

    def run(self):
        while self.running:
            t = self.target
            if t is not None and (self.last is None or abs(t - self.last) >= BRIGHTNESS_STEP):
                try:
                    sbc.set_brightness(t)
                    self.last = t
                except Exception as e:
                    print(f"Brightness error: {e}")
            time.sleep(BRIGHTNESS_INTERVAL)


brightness_worker = BrightnessWorker()
brightness_worker.start()


# ---------------- Helpers ----------------
class Smoother:
    """Exponential moving average."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, x):
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value


def pinch_percent(lm, w, h):
    """Pinch distance normalized by hand size, so it doesn't change with distance to the camera."""
    tp = (lm[TH].x * w, lm[TH].y * h)
    ip = (lm[IX].x * w, lm[IX].y * h)
    hand_size = np.hypot((lm[WRIST].x - lm[MID_MCP].x) * w, (lm[WRIST].y - lm[MID_MCP].y) * h)
    ratio = np.hypot(ip[0] - tp[0], ip[1] - tp[1]) / max(hand_size, 1e-6)
    pct = float(np.interp(ratio, PINCH_RANGE, [0, 100]))
    return pct, (int(tp[0]), int(tp[1])), (int(ip[0]), int(ip[1]))


def draw_bar(img, x1, x2, pct, color, title):
    bar = int(np.interp(pct, [0, 100], [400, 150]))
    cv2.rectangle(img, (x1, 150), (x2, 400), color, 2)
    cv2.rectangle(img, (x1, bar), (x2, 400), color, cv2.FILLED)
    cv2.putText(img, f"{int(pct)}%", (x1 - 15, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(img, title, (x1 - 15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ---------------- Main ----------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam not accessible.")
        return

    WIN = "Hand Gesture Control"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    vol_smooth = Smoother(SMOOTH_ALPHA)
    bri_smooth = Smoother(SMOOTH_ALPHA)
    last_vol = -1
    vol_pct = bri_pct = None  # keep showing last value even if the hand leaves

    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            if res.multi_hand_landmarks and res.multi_handedness:
                for i, hand in enumerate(res.multi_hand_landmarks):
                    label = res.multi_handedness[i].classification[0].label
                    if label not in (VOLUME_LABEL, BRIGHTNESS_LABEL):
                        continue

                    draw.draw_landmarks(img, hand, Hands.HAND_CONNECTIONS)
                    pct, tp, ip = pinch_percent(hand.landmark, w, h)

                    is_volume = label == VOLUME_LABEL
                    color = (255, 0, 0) if is_volume else (0, 255, 0)
                    cv2.circle(img, tp, 10, color, cv2.FILLED)
                    cv2.circle(img, ip, 10, color, cv2.FILLED)
                    cv2.line(img, tp, ip, color, 3)
                    cv2.putText(img, "VOLUME" if is_volume else "BRIGHTNESS",
                                (ip[0] + 15, ip[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if is_volume:
                        vol_pct = vol_smooth.update(pct)
                        v = int(round(vol_pct))
                        if v != last_vol:  # only touch the audio API when it changes
                            try:
                                volctl.SetMasterVolumeLevelScalar(v / 100.0, None)
                                last_vol = v
                            except Exception as e:
                                print(f"Volume error: {e}")
                    else:
                        bri_pct = bri_smooth.update(pct)
                        brightness_worker.target = int(max(MIN_BRIGHTNESS, round(bri_pct)))

            # Bars
            if vol_pct is not None:
                draw_bar(img, 50, 85, vol_pct, (255, 0, 0), "Volume")
            if bri_pct is not None:
                shown = max(MIN_BRIGHTNESS, bri_pct)
                draw_bar(img, w - 85, w - 50, shown, (0, 255, 0), "Brightness")

            cv2.imshow(WIN, img)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        brightness_worker.running = False
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()