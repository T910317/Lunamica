"""Shared helpers for the loopback clients in this directory. Verification only."""
import json
import socket
import time

HOLDER = "127.0.0.2"   # the address that holds silent connections
OTHER = "127.0.0.3"    # the address that sends ordinary requests


def connect(src, port, timeout=10.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.bind((src, 0))
    s.connect(("127.0.0.1", port))
    return s


def wait_for_port(port, seconds=90.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
            return True
        except OSError:
            time.sleep(0.25)
    return False


def chat_request(port, model, keep_alive):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
    connection = "keep-alive" if keep_alive else "close"
    return (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            f"Connection: {connection}\r\n\r\n{body}").encode()


def read_until_close(s):
    data = b""
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    except OSError as error:
        data += f" <{type(error).__name__}>".encode()
    return data


def status_line(data):
    return data.split(b"\r\n", 1)[0].decode("utf-8", "replace") or "empty reply"


def read_one_response(s):
    """Reads one response framed by Content-Length. Returns (status line, connection header)."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = s.recv(65536)
        if not chunk:
            return (status_line(data) if data else "closed before a reply"), ""
        data += chunk
    head, _, rest = data.partition(b"\r\n\r\n")
    length, connection = 0, ""
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
        if name.strip().lower() == b"connection":
            connection = value.strip().decode().lower()
    while len(rest) < length:
        chunk = s.recv(65536)
        if not chunk:
            return status_line(head) + " (body cut short)", connection
        rest += chunk
    return status_line(head), connection
