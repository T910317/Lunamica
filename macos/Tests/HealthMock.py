#!/usr/bin/python3 -B
"""From the repo root, run python3 -B macos/Tests/HealthMock.py. No model or GPU."""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 5

    def do_POST(self):
        Path("unexpected-post").touch()
        self.send_error(500)

    def do_GET(self):
        if self.path == "/v1/models":
            code = 200
            data = {"data": [{"id": "lunamica-qwen4", "context_length": 196608}]}
        else:
            assert self.path == "/health"
            mode = sys.argv[sys.argv.index("--mode") + 1]
            scenario = Path("scenario").read_text()
            with Path("polls").open("a") as f:
                print(mode, scenario, file=f)
            if scenario == "disconnect":
                return
            if scenario == "exit":
                os._exit(125)
            code, data = 503, {"status": "reload_required", "model": "lunamica-qwen4"}
            if scenario == "busy":
                data = {"error": {"message": "too many active connections"}}
            if scenario == "wrong-schema":
                data = {"error": {"message": "reload_required: chat error"}}
            if scenario == "wrong-code":
                code = 200
            if scenario == "late":
                # Hold a terminal response until the app begins replacing this child.
                signal.signal(signal.SIGTERM, lambda *_: Path("stopping").touch())
                Path("in-flight").touch()
                end = time.monotonic() + 4
                while not Path("stopping").exists() and time.monotonic() < end:
                    time.sleep(0.01)
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def probe():
    build = Path("build").resolve()
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as name:
        root = Path(name)
        env = dict(os.environ, TMPDIR=name)
        subprocess.run(["xcrun", "swiftc", "-swift-version", "6", "-target", "arm64-apple-macosx15.0",
                        "-warnings-as-errors", "-module-cache-path", build / "modules",
                        "-parse-as-library", "macos/App/LocalAPI.swift", "macos/App/Runtime.swift",
                        "macos/Tests/HealthProbe.swift", "-o", root / "probe"], check=True, env=env)
        mock = root / "lunamica"
        shutil.copyfile(__file__, mock)
        mock.chmod(0o700)
        (root / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe", "quantization": {"bits": 6, "group_size": 64}}))
        (root / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "peft_type": "LORA",
            "target_modules": ["lm_head"], "r": 1, "lora_alpha": 1, "lora_dropout": 0,
            "inference_mode": True, "fan_in_fan_out": False, "bias": "none"}))
        (root / "tokenizer.json").write_text("{}")
        for name in ("model.safetensors", "adapter_model.safetensors"):
            (root / name).write_bytes(bytes(16))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        return subprocess.run([root / "probe", str(port)], cwd=root, env=env).returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["local"]:
        parent = int(os.environ["LUNAMICA_APP_PARENT"])
        assert os.getppid() == parent
        with HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler) as server:
            server.timeout = 1
            while os.getppid() == parent:
                server.handle_request()
                if sys.argv[sys.argv.index("--mode") + 1] == "ane" and Path("stopping").exists():
                    break
    else:
        sys.exit(probe())
