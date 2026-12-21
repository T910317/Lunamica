"""Use the actual packaged binaries with the app's Swift client and a sparse fixture."""
from pathlib import Path
import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "ht01"))
from local_launch import HOST, synthetic


def unused_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def closed(port, pid):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((HOST, port))
                print("PASS child gone and port released after abrupt GUI exit", flush=True)
                return
        time.sleep(.1)
    raise AssertionError("engine process lingered after parent exit")


def main(app, probe):
    assert __debug__
    engine = app / "Contents/MacOS/lunamica"
    assert engine.is_file()
    with tempfile.TemporaryDirectory(prefix="Lunamica 測試 app ") as path:
        root = Path(path).resolve()
        model, patch = synthetic(root)
        client = root / "ClientProbe"
        shutil.copy2(probe, client)
        (root / "lunamica").symlink_to(engine)
        env = dict(HOME=str(root), PATH=os.defpath, TMPDIR=path)
        for mode, flags in [("gpu", ["--cancel"]), ("ane", ["--documents", "--baseline"]),
                            ("gpu", ["--exit-ready"])]:
            port = unused_port()
            args = [client, mode, model, patch, str(port), "64", "--synthetic", *flags]
            result = subprocess.run(args, cwd=root, env=env, text=True, capture_output=True,
                                    stdin=subprocess.DEVNULL, timeout=480)
            print(result.stdout, end="", flush=True)
            if result.stderr:
                print(result.stderr[-1800:], file=sys.stderr)
            if "--exit-ready" in flags:
                match = re.search(r"^CHILD_PID=(\d+)$", result.stdout, flags=re.MULTILINE)
                assert result.returncode == 70 and match and int(match[1]) > 1
                closed(port, int(match[1]))
            else:
                result.check_returncode()
                assert "PASS engine stopped and port released" in result.stdout
        assert len(list((root / "Library/Caches/Lunamica").glob("*/*.mlmodelc"))) == 6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    parser.add_argument("probe", type=Path)
    options = parser.parse_args()
    main(options.app.resolve(strict=True), options.probe.resolve(strict=True))
