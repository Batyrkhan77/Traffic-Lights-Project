import json
import logging
import socket
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

HOST = "0.0.0.0"
PORT = 5000
TOKEN = "change-me"

SIDES = ["A", "B"]
GREEN_FOR = "fewer"
INITIAL_SIDE = "A"
STALE_AFTER = 5.0
MIN_SWITCH_INTERVAL = 10.0
MIN_DIFF = 1

LOG_FILE = "server.log"
LOG_TO_CONSOLE = True
SHOW_EVERY_MESSAGE = False
STATUS_EVERY = 5.0

log = logging.getLogger("traffic_server")

lock = threading.Lock()
counts = {s: 0 for s in SIDES}
last_seen = {s: None for s in SIDES}
conns = {s: None for s in SIDES}
state = {"current": None, "last_switch": 0.0}

def setup_logging():
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    
    if LOG_TO_CONSOLE:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.DEBUG if SHOW_EVERY_MESSAGE else logging.INFO)
        console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        log.addHandler(console)

    if LOG_FILE:
        try:
            file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"))
            log.addHandler(file_handler)
        except OSError as e:
            print(f"Не удалось открыть файл журнала {LOG_FILE}: {e}. Пишу только в терминал.")

    if not log.handlers:
        log.addHandler(logging.NullHandler())

def pick_side(counts):
    a, b = SIDES
    if counts[a] == counts[b]:
        return None
    fewer = a if counts[a] < counts[b] else b
    more = b if fewer == a else a
    return fewer if GREEN_FOR == "fewer" else more


def decide(counts, current, last_switch, now):
    want = pick_side(counts)
    if want is None:
        return current if current is not None else INITIAL_SIDE
    if want == current:
        return current
    if current is None:
        return want
    if abs(counts[SIDES[0]] - counts[SIDES[1]]) < MIN_DIFF:
        return current
    if now - last_switch < MIN_SWITCH_INTERVAL:
        return current
    return want

def send_line(conn, obj):
    try:
        conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False

def handle_client(conn, addr):
    side = None
    try:
        for line in conn.makefile("r", encoding="utf-8"):
            try:
                data = json.loads(line)
                s = data["side"]
                n = int(data["now"])
                token = data.get("token")
            except (ValueError, KeyError, TypeError):
                log.warning(f"Непонятное сообщение от {addr[0]}: {line.strip()[:100]!r}")
                continue

            if token != TOKEN:
                log.warning(f"Неверный токен от {addr[0]} - подключение закрыто")
                return
            if s not in SIDES:
                log.warning(f"Неизвестная сторона {s!r} от {addr[0]} - сообщение пропущено")
                continue

            first = False
            with lock:
                previous = counts[s]
                if side != s:
                    side = s
                    old = conns[s]
                    conns[s] = conn
                    first = True
                counts[s] = n
                last_seen[s] = time.monotonic()
                current = state["current"]

            if first:
                log.info(f"Сторона {s} подключена ({addr[0]})")
                if old is not None and old is not conn:
                    log.info(f"Сторона {s}: старое соединение заменено новым")
                    try:
                        old.close()
                    except OSError:
                        pass
                if current is not None:
                    cmd = "ON" if current == s else "OFF"
                    send_line(conn, {"cmd": cmd})
                    log.info(f"Сторона {s}: отправлена текущая команда {cmd}")

            message = f"Сторона {s}: машин в зоне сейчас = {n}"
            if first or n != previous:
                log.debug(message)
            else:
                log.debug(message + "(без изменений)")
    except (OSError, ValueError) as e:
        log.debug(f"Соединение с {addr[0]} прервано: {e}")
    finally:
        with lock:
            if side is not None and conns[side] is conn:
                conns[side] = None
                last_seen[side] = None
                log.info(f"Сторона {side} отключилась ({addr[0]})")
        try:
            conn.close()
        except OSError:
            pass


def decision_loop():
    was_ok = True
    last_status = 0.0

    while True:
        time.sleep(0.5)
        try:
            now = time.monotonic()
            with lock:
                fresh = {s: last_seen[s] is not None and now - last_seen[s] <= STALE_AFTER
                         for s in SIDES}
                snapshot = dict(counts)
                current = state["current"]
                last_switch = state["last_switch"]

            if now - last_status >= STATUS_EVERY:
                last_status = now
                shown = " | ".join(f"{s}={snapshot[s]}" if fresh[s] else f"{s}=нет данных"
                                   for s in SIDES)
                light = f"ON на стороне {current}" if current else "ещё не выбран"
                log.info(f"Машин в зоне: {shown} | светофор: {light}")

            if not all(fresh.values()):
                if was_ok:
                    offline = [s for s in SIDES if not fresh[s]]
                    log.warning(f"Нет свежих данных от стороны: {offline}. Команды не меняются.")
                was_ok = False
                continue
            if not was_ok:
                log.info("Данные от обеих сторон снова поступают.")
            was_ok = True

            new = decide(snapshot, current, last_switch, now)
            if new != current:
                with lock:
                    state["current"] = new
                    state["last_switch"] = now
                    targets = dict(conns)
                compared = ", ".join(f"{s}={snapshot[s]}" for s in SIDES)
                log.info(f"КОМАНДА: светофор ON на стороне {new}, на остальных OFF "
                         f"(сравнение: {compared})")
                for s, conn in targets.items():
                    if conn is not None and not send_line(conn, {"cmd": "ON" if s == new else "OFF"}):
                        log.warning(f"Не удалось отправить команду стороне {s}")
        except Exception:
            log.exception("Ошибка в потоке принятия решений (цикл продолжает работу)")


def main():
    setup_logging()
    threading.Thread(target=decision_loop, daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen()
    srv.settimeout(1.0)
    where = f", журнал в файле {LOG_FILE}" if LOG_FILE else ""
    log.info(f"Сервер запущен на порту {PORT}{where}. Остановка - Ctrl+C.")
    log.info(f"Режим: светофор включается там, где машин {'БОЛЬШЕ' if GREEN_FOR == 'fewer' else 'МЕНЬШЕ'}")

    try:
        while True:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            conn.settimeout(None)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()
    except KeyboardInterrupt:
        log.info("Сервер остановлен.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
