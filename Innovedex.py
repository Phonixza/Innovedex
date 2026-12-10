"""
Servo Real-Time Tester
แสดงองศาปัจจุบันแบบ real-time + ปรับได้ด้วย Slider หรือ Keyboard
"""

import time
import cv2
import numpy as np
from telemetrix import telemetrix

# ─── CONFIG ────────────────────────────────────────────────────────────────
PORT = "COM7"

# กำหนด servo ที่ต้องการทดสอบ {ชื่อ: pin}
SERVOS = {
    "Gripper":        5,
    "UP":        8,
    "ARM":      11,
    "BASE":      4,
}

INIT_ANGLES = {
    "Gripper":        5,
    "GRIPPERR": 90,
    "UP":       30,
    "ARM":      85,
    "BASE":     85,
}

# ─── ARDUINO ──────────────────────────────────────────────────────────────
def _safe_stepper(self, data):
    try:
        cb = self.stepper_info[data[2]].get("current_position_callback")
        if callable(cb): cb(data)
    except Exception: pass

telemetrix.Telemetrix._stepper_current_position_report = _safe_stepper

print("[INFO] Connecting Arduino...")
board = telemetrix.Telemetrix(com_port=PORT, arduino_wait=6)
time.sleep(2)

angles = {}
for name, pin in SERVOS.items():
    board.set_pin_mode_servo(pin); time.sleep(0.1)
    val = INIT_ANGLES.get(name, 90)
    board.servo_write(pin, val)
    angles[name] = val
time.sleep(1)
print("[INFO] Ready!")

# ─── UI ────────────────────────────────────────────────────────────────────
W, H = 700, 500
selected = list(SERVOS.keys())[0]   # servo ที่เลือกอยู่
servo_list = list(SERVOS.keys())

def draw(frame):
    frame[:] = (25, 25, 25)

    # หัวข้อ
    cv2.putText(frame, "SERVO REAL-TIME TESTER", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    cv2.putText(frame, "Tab=เลือก  +/-=+1/-1  [/]=+10/-10  0=ตั้งศูนย์  Q=ออก",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1)

    # วาด servo แต่ละตัว
    for i, name in enumerate(servo_list):
        pin  = SERVOS[name]
        ang  = angles[name]
        y    = 110 + i * 70
        is_sel = (name == selected)

        # กล่อง
        box_clr = (50, 120, 200) if is_sel else (50, 50, 50)
        cv2.rectangle(frame, (20, y-30), (680, y+30), box_clr, -1)
        cv2.rectangle(frame, (20, y-30), (680, y+30), (80,80,80), 1)

        # ชื่อ + pin
        cv2.putText(frame, f"{name} (pin {pin})", (30, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255,255,255) if is_sel else (180,180,180), 1)

        # องศา
        ang_clr = (0,255,100) if is_sel else (200,200,200)
        cv2.putText(frame, f"{ang:3d}", (30, y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, ang_clr, 2)

        # Bar แสดงองศา 0-180
        bar_x = 120
        bar_w = 530
        bar_h = 12
        cv2.rectangle(frame, (bar_x, y+8), (bar_x+bar_w, y+8+bar_h), (40,40,40), -1)
        fill = int(ang / 180 * bar_w)
        cv2.rectangle(frame, (bar_x, y+8), (bar_x+fill, y+8+bar_h), ang_clr, -1)

        # ขีด 0, 90, 180
        for mark, label in [(0,"0"),(90,"90"),(180,"180")]:
            mx = bar_x + int(mark/180*bar_w)
            cv2.line(frame, (mx, y+8), (mx, y+8+bar_h+4), (120,120,120), 1)
            cv2.putText(frame, label, (mx-8, y+36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120,120,120), 1)

        # ลูกศรบอกว่า selected
        if is_sel:
            cv2.putText(frame, "◀", (665, y+8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,180), 2)

    # Footer
    cv2.putText(frame,
                f"Selected: {selected}  |  Angle: {angles[selected]}°  |  Pin: {SERVOS[selected]}",
                (20, H-15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,255), 1)


def write(name, val):
    val = int(np.clip(val, 0, 180))
    angles[name] = val
    board.servo_write(SERVOS[name], val)
    print(f"[SERVO] {name} (pin {SERVOS[name]}) = {val}°")


# ─── MAIN LOOP ────────────────────────────────────────────────────────────
cv2.namedWindow("Servo Tester")
frame = np.zeros((H, W, 3), dtype=np.uint8)

# Trackbar callback
def on_trackbar(val):
    write(selected, val)

cv2.createTrackbar("Angle", "Servo Tester", angles[selected], 180, on_trackbar)

while True:
    draw(frame)
    cv2.imshow("Servo Tester", frame)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q"):
        break

    elif key == 9:   # Tab → เปลี่ยน servo
        idx = (servo_list.index(selected) + 1) % len(servo_list)
        selected = servo_list[idx]
        cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

    elif key in (ord("+"), ord("=")):   # +1
        write(selected, angles[selected] + 1)
        cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

    elif key == ord("-"):               # -1
        write(selected, angles[selected] - 1)
        cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

    elif key == ord("]"):               # +10
        write(selected, angles[selected] + 10)
        cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

    elif key == ord("["):               # -10
        write(selected, angles[selected] - 10)
        cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

    elif key == ord("0"):               # reset ตัวที่เลือก → 90
        write(selected, 90)
        cv2.setTrackbarPos("Angle", "Servo Tester", 90)

    elif key == ord("p"):
        print("\n[CURRENT ANGLES]")
        for name in servo_list:
            print(f"  {name} (pin {SERVOS[name]}): {angles[name]}°")
        print()

    # กด 1-5 เลือก servo ตรงๆ
    elif key in [ord(str(i)) for i in range(1, len(servo_list)+1)]:
        idx = int(chr(key)) - 1
        if idx < len(servo_list):
            selected = servo_list[idx]
            cv2.setTrackbarPos("Angle", "Servo Tester", angles[selected])

cv2.destroyAllWindows()
board.shutdown()
print("\n[FINAL ANGLES]")
for name in servo_list:
    print(f'  "{name}": {angles[name]}')
