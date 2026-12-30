"""Collect real browser screenshots via a private temporary Chrome profile."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from websockets.sync.client import connect

import os

root = Path(os.environ["ATOG_ROOT"])
out = root / "screens"
out.mkdir(exist_ok=True)
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8089
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    proc = subprocess.Popen(
        [
            "google-chrome",
            "--headless=new",
            "--no-first-run",
            "--disable-background-networking",
            "--no-default-browser-check",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--window-size=1600,1000",
            "--remote-debugging-port=0",
            f"--user-data-dir={tmp}",
            f"http://127.0.0.1:{port}",
        ],
        stderr=(root / "chrome.log").open("w"),
    )
    try:
        for _ in range(120):
            file = Path(tmp) / "DevToolsActivePort"
            if file.exists():
                break
            time.sleep(0.1)
        debug = file.read_text().splitlines()[0]
        page = next(a for a in json.load(urlopen(f"http://127.0.0.1:{debug}/json/list")) if a["type"] == "page")
        with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:

            def call(method: str, **params: object) -> dict:
                ws.send(json.dumps(dict(id=1, method=method, params=params)))
                while True:
                    res = json.loads(ws.recv(timeout=35))
                    if res.get("id") == 1:
                        return res["result"]

            def js(expression: str) -> object:
                return call("Runtime.evaluate", expression=expression, returnByValue=True)["result"].get("value")

            def shot(name: str) -> None:
                time.sleep(1.8)
                print(name, js("document.body.innerText")[:1000], flush=True)
                (out / f"{name}.png").write_bytes(
                    base64.b64decode(call("Page.captureScreenshot", format="png")["data"])
                )

            for _ in range(120):
                if js("!!document.querySelector('#atog')"):
                    break
                time.sleep(0.2)
            js("document.querySelector('.mantine-Notification-closeButton')?.click()")
            time.sleep(5)
            shot("E600")
            if len(sys.argv) > 2:
                from wire import verify

                verify(port, shot)
    finally:
        proc.terminate()
        proc.wait(timeout=12)
