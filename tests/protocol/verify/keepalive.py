"""A keep-alive connection goes idle, every slot is then taken by silent connections from another
address, and the idle connection sends its next request.

On macOS an idle keep-alive connection is handed to the kqueue loop and gives its slot back. When it
becomes readable again it needs a slot while the server is full. That path does not exist on Linux,
where the worker keeps the slot while it waits.

  python3 keepalive.py <port> <model>
Exit 0 when every request on the one connection returns 200.
"""
import sys
import time

from common import HOLDER, OTHER, chat_request, connect, read_one_response, wait_for_port

port, model = int(sys.argv[1]), sys.argv[2]
if not wait_for_port(port):
    sys.exit("the server did not start listening")

results = []
kept = connect(OTHER, port, timeout=30.0)
kept.sendall(chat_request(port, model, keep_alive=True))
status, connection = read_one_response(kept)
results.append(status)
print("first request:", status, "| Connection:", connection or "(header absent)")
time.sleep(1.5)  # idle: parked on macOS

silent = []
for index in range(40):
    try:
        silent.append(connect(HOLDER, port))
    except OSError as error:
        print("silent connect failed at", index, error)
        break
time.sleep(0.5)

for label in ("second request, server full", "third request, after another idle period"):
    try:
        kept.sendall(chat_request(port, model, keep_alive=True))
        status, _ = read_one_response(kept)
    except OSError as error:
        status = f"error {type(error).__name__}"
    results.append(status)
    print(label + ":", status)
    time.sleep(1.5)

for s in silent:
    s.close()
kept.close()
ok = len(results) == 3 and all(line.startswith("HTTP/1.1 200") for line in results)
print("keepalive.py:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
