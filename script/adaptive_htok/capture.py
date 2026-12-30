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

root = Path(os.environ["HTOK_ROOT"])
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
            "--window-size=1920,1080",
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
            shot("IK800")

            def until(expr, timeout=25):
                start = time.monotonic()
                while not js(expr):
                    if time.monotonic() - start > timeout:
                        raise RuntimeError((expr, js("document.body.innerText")[:900]))
                    time.sleep(0.1)

            def button(name):
                assert js(
                    f"""(()=>{{const b=[...document.querySelectorAll('button')]
.find(x=>x.textContent==={json.dumps(name)});
if(!b)return false;b.click();return true}})()"""
                ), name
                time.sleep(0.3)

            def select(old, new):
                test = (
                    "Array.from(document.querySelectorAll('input')).find(a=>a.type=='text'&&a.value==="
                    + json.dumps(old)
                    + ")"
                )
                until("!!" + test)
                js(test + ".click()")
                opt = (
                    "[...document.querySelectorAll('[role=option]')].find(x=>x.textContent.trim()==="
                    + json.dumps(new)
                    + ")"
                )
                until("!!" + opt)
                js(opt + ".click()")
                time.sleep(0.5)

            def check(pair, pose="c0249", mass=800, pos=0):
                for group in pair:
                    until(f"""!!document.querySelector('[data-run$="/{pose}/{mass}/{group}"]')""")
                if pos is not None:
                    until(f"document.querySelector('#atog')?.dataset.relative=='{pos}'")
                data = js(
                    "Array.from(document.querySelectorAll('#atog section'))"
                    ".map(s=>[s.dataset.run,s.dataset.frame,s.innerText])"
                )
                print("checked", pair, pose, mass, pos, [(a, b) for a, b, c in data], flush=True)
                assert len(data) == len(pair)
                from frames import Run, folder

                for rid, frame, txt in data:
                    base = root if rid[-1] in "HIJK" else root.parents[1] / "adaptive_mpc_atog/20261221_125057"
                    run = Run(folder(base, pose, mass, rid[-1]))
                    t = run.tick(int(frame))
                    assert f"Actual {run.f['grip'][int(frame)]:.2f} N" in txt
                    if t and t["target"] is not None:
                        assert f"{t['target']:.2f} N" in txt
                    if rid[-1] == "I" and pose == "c0249" and mass == 800:
                        evidence.append([rid, int(frame), int(t["tick_id"]), txt])

            evidence = []
            check("IK")
            for label, rel in [
                ("+4 ms", 1),
                ("−4 ms", 0),
                ("+100 ms", 25),
                ("+100 ms", 50),
                ("−100 ms", 25),
                ("Home", 0),
            ]:
                button(label)
                check("IK", pos=rel)
            select("Squeeze", "Re-contact")
            button("Right event")
            check("IK", pos=350)
            shot("K_recontact")
            button("Play / Pause")
            until("Number(document.querySelector('#atog').dataset.relative)>351")
            button("Play / Pause")
            time.sleep(2.5)
            pos = js("document.querySelector('#atog').dataset.relative")
            time.sleep(0.5)
            assert pos == js("document.querySelector('#atog').dataset.relative")
            print("Playback paused", pos, flush=True)
            button("I/J")
            check("IJ")
            shot("IJ800")
            js("document.querySelectorAll('input[type=checkbox]')[9].click()")
            time.sleep(1)
            shot("IJ_curves")
            js("document.querySelectorAll('input[type=checkbox]')[9].click()")
            button("E/I")
            check("EI")
            button("+100 ms")
            check("EI", pos=25)
            shot("EI800")
            select("c0249", "c0263")
            select("800", "600")
            button("H/I")
            check("HI", "c0263", 600)
            shot("HI600")
            button("I/K")
            check("IK", "c0263", 600)
            button("Right event")
            check("IK", "c0263", 600, 25)
            shot("IK600")
            select("c0263", "c0249")
            select("600", "800")
            select("Re-contact", "Slip")
            button("Reload data")
            check("IK")
            (root / "browser_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1))
            print("PASS", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=12)
