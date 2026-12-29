"""Runs the jsdom browser-simulation against a live server process. Needs: node + `npm install` in tests/ui."""
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time

import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
UI = ROOT / "tests" / "ui"
pytestmark = pytest.mark.skipif(not shutil.which("node") or not (UI / "node_modules" / "jsdom").exists(),
                                reason="needs node and `npm install` in tests/ui")


def test_browser_flow_against_live_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PORT": str(port), "PYTHONPATH": str(ROOT), "WF_OFFLINE": "1"}
    srv = subprocess.Popen([sys.executable, "-m", "wayfinder.cli", "demo"], env=env, cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/healthz").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        out = subprocess.run(["node", str(UI / "ui_e2e.mjs"), f"http://127.0.0.1:{port}"], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0 and "UI E2E:" in out.stdout, out.stdout[-1500:] + out.stderr[-1500:]
    finally:
        srv.terminate()
        srv.wait(timeout=10)
