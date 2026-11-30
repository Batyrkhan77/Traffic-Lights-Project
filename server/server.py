import json
import socket
import threading
import time

HOST = "0.0.0.0"
PORT = 5000
TOKEN = "change-me"

SIDES = ["A", "B"]
GREEN_FOR = "fewer"
INITIAL_SIDE = "A"
STALE_AFTER = 5.0
MIN_SWITCH_INTERVAL = 10.0
MIN_DIFF = 2
STATUS_EVERY = 5.0

lock = threading.Lock()
counts = {s: 0 for s in SIDES}
last_seen = {s: None for s in SIDES}
conns = {s: None for s in SIDES}
state = {"current": None, "last_switch": 0.0}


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
    """Отправляет одну JSON-строку клиенту. Возвращает False, если связь потеряна."""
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
                continue

            if token != TOKEN:
                print(f"Неверный токен от {addr[0]} - подключение закрыто")
                return
            if s not in SIDES:
                continue

            first = False
            with lock:
                if side != s:
                    side = s
                    old = conns[s]
                    conns[s] = conn
                    first = True
                counts[s] = n
                last_seen[s] = time.monotonic()
                current = state["current"]

            if first:
                print(f"Сторона {s} подключена ({addr[0]})")
                if old is not None and old is not conn:
                    try:
                        old.close()
                    except OSError:
                        pass
                if current is not None:
                    send_line(conn, {"cmd": "ON" if current == s else "OFF"})
    except (OSError, ValueError):
        pass
    finally:
        with lock:
            if side is not None and conns[side] is conn:
                conns[side] = None
                last_seen[side] = None
                print(f"Сторона {side} отключилась")
        try:
            conn.close()
        except OSError:
            pass


def decision_loop():
    was_ok = True
    last_status = 0.0

    while True:
        time.sleep(0.5)
        now = time.monotonic()
        with lock:
            fresh = {s: last_seen[s] is not None and now - last_seen[s] <= STALE_AFTER
                     for s in SIDES}
            snapshot = dict(counts)
            current = state["current"]
            last_switch = state["last_switch"]

        if now - last_status >= STATUS_EVERY:
            last_status = now
            shown = {s: (snapshot[s] if fresh[s] else "нет данных") for s in SIDES}
            print(f"Состояние: {shown} | светофор ON: {current}")

        if not all(fresh.values()):
            if was_ok:
                offline = [s for s in SIDES if not fresh[s]]
                print(f"Нет свежих данных от стороны: {offline}. Команды не меняются.")
            was_ok = False
            continue
        if not was_ok:
            print("Данные от обеих сторон снова поступают.")
        was_ok = True

        new = decide(snapshot, current, last_switch, now)
        if new != current:
            with lock:
                state["current"] = new
                state["last_switch"] = now
                targets = dict(conns)
            print(f"КОМАНДА: светофор ON на стороне {new} (машин: {snapshot})")
            for s, conn in targets.items():
                if conn is not None:
                    send_line(conn, {"cmd": "ON" if s == new else "OFF"})


def main():
    threading.Thread(target=decision_loop, daemon=True).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen()
    srv.settimeout(1.0)
    print(f"Сервер запущен на порту {PORT}. Остановка - Ctrl+C.")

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
        print("\nСервер остановлен.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
