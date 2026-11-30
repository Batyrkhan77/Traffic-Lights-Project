import json
import socket
import sys
import threading
import time
import serial

import cv2
import numpy as np
from ultralytics import YOLO

CAMERA_INDEX = 0
MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.4
VEHICLE_CLASSES = [2, 3, 5, 7]
CLASS_NAMES = {2:"car", 3:"motorcycle", 5:"bus", 7:"truck"}


SIDE = sys.argv[1] if len(sys.argv) > 1 else "B"
SERVER_HOST = sys.argv[2] if len(sys.argv) > 2 else "localhost"
SERVER_PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
TOKEN = "change-me"
HEARTBEAT_SEC = 0.6

ARDUINO_PORT = "COM3"
ARDUINO_BAUD = 9600
GREEN_STATE = {"A": "1",
               "B": "0"}
if SIDE not in GREEN_STATE:
    sys.exit("Сторона должна быть A или B")


def open_arduino():
    if not ARDUINO_PORT:
        return None
    try:
        port = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=1)
        time.sleep(2)
        print(f"[{SIDE}] Arduino подключена: {ARDUINO_PORT}")
        return port
    except (serial.SerialException, OSError) as e:
        print(f"[{SIDE}] Arduino не подключена ({e}). Работаю без светодиодов.")
        return None


def set_traffic_light(on, arduino):
    print(f"[{SIDE}] Светофор: {'ВКЛЮЧЁН' if on else 'выключен'}")
    if arduino is None:
        return
    other = "B" if SIDE == "A" else "B"
    if on:
        data = GREEN_STATE[other] + GREEN_STATE[SIDE]
    else:
        data = GREEN_STATE[SIDE] + GREEN_STATE[other]
    try:
        arduino.write(data.encode())
    except (serial.SerialException, OSError) as e:
        print(f"[{SIDE}] Не удалось отправить на Arduino: {e}")



class ServerLink:
  
    def __init__(self, host, port, on_command):
        self.host = host
        self.port = port
        self.on_command = on_command
        self.sock = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        notified = False
        while not self.stopped.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5)
                sock.settimeout(None)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self.lock:
                    self.sock = sock
                notified = False
                print(f"[{SIDE}] Подключено к серверу {self.host}:{self.port}")
                for line in sock.makefile("r", encoding="utf-8"):
                    try:
                        cmd = json.loads(line).get("cmd")
                    except (ValueError, AttributeError):
                        continue
                    if cmd in ("ON", "OFF"):
                        self.on_command(cmd == "ON")
            except OSError:
                pass
            self._drop()
            if not notified and not self.stopped.is_set():
                print(f"[{SIDE}] Нет связи с сервером {self.host}:{self.port}, "
                      f"пробую подключиться снова...")
                notified = True
            if self.stopped.wait(2.0):
                break

    def _drop(self):
        with self.lock:
            sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def send(self, data):
        with self.lock:
            sock = self.sock
        if sock is None:
            return
        try:
            sock.sendall((json.dumps(data) + "\n").encode("utf-8"))
        except OSError:
            self._drop()

    def close(self):
        self.stopped.set()
        self._drop()


def select_zone(frame):
    points = []
    window = "Select zone"

    def on_mouse(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        canvas = frame.copy()
        for p in points:
            cv2.circle(canvas, p, 5, (0, 255, 255), -1)
        if len(points) > 1:
            cv2.polylines(canvas, [np.array(points)], len(points) > 2, (0, 255, 255), 2)
        cv2.putText(canvas, "LMB: add point | R: reset | ENTER: done", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == 13 and len(points) >= 3:  # Enter
            break
        elif key == 27:  # Esc
            cv2.destroyWindow(window)
            return None

    cv2.destroyWindow(window)
    return np.array(points, dtype=np.int32)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть камеру/видео")

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Не удалось получить кадр")

    zone = select_zone(frame)
    if zone is None:
        return

    model = YOLO(MODEL_PATH)
    seen_ids = set()


    state = {"light": None}

    def on_command(light_on):
        if state["light"] != light_on:
            state["light"] = light_on
            set_traffic_light(light_on, open_arduino())

    link = ServerLink(SERVER_HOST, SERVER_PORT, on_command)
    last_sent_value = None
    last_sent_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.track(
            frame,
            persist=True,
            classes=VEHICLE_CLASSES,
            conf=CONFIDENCE,
            tracker="bytetrack.yaml",
            imgsz=960,
            verbose=False,
        )[0]

        in_zone_now = 0

        if results.boxes is not None:
            ids = results.boxes.id
            classes = results.boxes.cls.cpu().numpy().astype(int)
            for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)

                anchor = (int((x1 + x2) / 2), y2)
                inside = cv2.pointPolygonTest(zone, anchor, False) >= 0

                if inside:
                    in_zone_now += 1
                    if ids is not None:
                        seen_ids.add(int(ids[i]))

                color = (0, 255, 0) if inside else (200, 200, 200)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, anchor, 4, (0, 0, 255), -1)
                label = CLASS_NAMES[int(classes[i])]
                cv2.putText(frame, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        t = time.monotonic()
        if in_zone_now != last_sent_value or t - last_sent_time >= HEARTBEAT_SEC:
            link.send({"token": TOKEN, "side": SIDE,
                       "now": in_zone_now, "total": len(seen_ids)})
            last_sent_value = in_zone_now
            last_sent_time = t

        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone], (0, 0, 255) if in_zone_now else (0, 180, 0))
        frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
        cv2.polylines(frame, [zone], True, (255, 255, 255), 2)

        cv2.putText(frame, f"In zone now: {in_zone_now}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


        light = state["light"]
        light_text = "?" if light is None else ("ON" if light else "OFF")
        light_color = (200, 200, 200) if light is None else ((0, 255, 0) if light else (0, 0, 255))
        cv2.putText(frame, f"Side {SIDE} | Light: {light_text}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, light_color, 2)

        cv2.imshow("Car counter", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("z"):
            new_zone = select_zone(frame)
            if new_zone is not None:
                zone = new_zone
                seen_ids.clear()

    link.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
