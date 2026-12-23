"""One address keeps reopening silent connections for a while. Another address sends ordinary requests.

  python3 churn.py <port> <model> <silent connections> <seconds>
Exit 0 when the other address made at least 20 requests and at least nine in ten returned 200.
"""
import sys
import threading
import time

from common import HOLDER, OTHER, chat_request, connect, read_until_close, status_line, wait_for_port

port, model, count, seconds = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
if not wait_for_port(port):
    sys.exit("the server did not start listening")
stop = time.time() + seconds
stats = {"opened": 0, "evicted_503": 0, "refused_503": 0, "closed": 0}
codes = {}
codes_lock = threading.Lock()


def holder():
    held = []
    while time.time() < stop:
        while len(held) < count:
            try:
                held.append((connect(HOLDER, port), time.time()))
                stats["opened"] += 1
            except OSError:
                break
        keep = []
        for s, opened_at in held:
            s.setblocking(False)
            try:
                data = s.recv(4096)
                if data.startswith(b"HTTP/1.1 503"):
                    stats["refused_503" if time.time() - opened_at < 0.05 else "evicted_503"] += 1
                else:
                    stats["closed"] += 1
                s.close()
            except BlockingIOError:
                keep.append((s, opened_at))
            except OSError:
                stats["closed"] += 1
                s.close()
        held = keep
        time.sleep(0.02)
    for s, _ in held:
        s.close()


def asker():
    while time.time() < stop:
        s = None
        try:
            s = connect(OTHER, port)
            s.sendall(chat_request(port, model, keep_alive=False))
            code = status_line(read_until_close(s))
        except OSError as error:
            code = f"error {type(error).__name__}"
        with codes_lock:
            codes[code] = codes.get(code, 0) + 1
        if s is not None:
            s.close()
        time.sleep(0.01)


threads = [threading.Thread(target=holder)] + [threading.Thread(target=asker) for _ in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("other address:", codes)
print("silent holder:", stats)
total = sum(codes.values())
good = sum(n for code, n in codes.items() if code.startswith("HTTP/1.1 200"))
ok = total >= 20 and good * 10 >= total * 9
print("churn.py:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
