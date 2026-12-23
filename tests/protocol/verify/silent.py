"""One address fills every connection slot with silent connections. Another address must still be served.

  python3 silent.py <port> <model> [silent connections, default 32]
Exit 0 when all six requests from the other address return 200.
"""
import sys
import time
import socket

from common import HOLDER, OTHER, chat_request, connect, read_until_close, status_line, wait_for_port

port, model = int(sys.argv[1]), sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 32
if not wait_for_port(port):
    sys.exit("the server did not start listening")

silent = []
for index in range(count):
    try:
        silent.append(connect(HOLDER, port))
    except OSError as error:
        print("silent connect failed at", index, error)
        break
time.sleep(0.5)

results = []
for _ in range(6):
    s = connect(OTHER, port)
    s.sendall(chat_request(port, model, keep_alive=False))
    results.append(status_line(read_until_close(s)))
    s.close()
print("requests from the other address:", results)

got_503 = closed = still_open = 0
for s in silent:
    s.settimeout(0.2)
    try:
        data = s.recv(4096)
        if data.startswith(b"HTTP/1.1 503"):
            got_503 += 1
        elif data == b"":
            closed += 1
        else:
            still_open += 1
    except socket.timeout:
        still_open += 1
    except OSError:
        closed += 1
print(f"silent connections: {len(silent)} opened, {got_503} got 503, {closed} closed without a reply, "
      f"{still_open} still open")
for s in silent:
    s.close()
ok = len(silent) == count and all(line.startswith("HTTP/1.1 200") for line in results)
print("silent.py:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
