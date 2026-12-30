"""Headless regression on the live local viewer with an isolated Chrome profile."""

import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen
from websockets.sync.client import connect
from .archive import GROUPS

out = Path(os.environ["FULL187"]) / "logs"
errors = []
with tempfile.TemporaryDirectory() as tmp:
    chrome = subprocess.Popen(
        [
            "google-chrome",
            "--headless",
            "--user-data-dir=" + tmp,
            "--no-first-run",
            "--disable-background-networking",
            "--no-proxy-server",
            "--disable-sync",
            "--disable-extensions",
            "--window-size=1500,960",
            "--enable-unsafe-swiftshader",
            "--remote-debugging-port=0",
            "about:blank",
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        path = Path(tmp) / "DevToolsActivePort"
        for _ in range(100):
            if path.exists():
                break
            time.sleep(0.1)
        port = path.read_text().splitlines()[0]
        tabs = json.load(urlopen(f"http://127.0.0.1:{port}/json"))
        with connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=None) as ws:

            def call(method: str, **params) -> dict:
                ws.send(json.dumps(dict(id=1, method=method, params=params)))
                while True:
                    r = json.loads(ws.recv(timeout=30))
                    if r.get("id") == 1:
                        return r["result"]
                    m = r["method"]
                    if (
                        m == "Runtime.exceptionThrown"
                        or (m == "Runtime.consoleAPICalled" and r["params"]["type"] == "error")
                        or (m == "Log.entryAdded" and r["params"]["entry"]["level"] == "error")
                    ):
                        errors.append(r)
                        print("ERROR", str(r)[:500])

            def js(expr: str):
                r = call("Runtime.evaluate", expression=expr, returnByValue=True)
                assert "exceptionDetails" not in r, r
                return r["result"].get("value")

            def wait(expr: str) -> None:
                for _ in range(150):
                    if js(expr):
                        return
                    time.sleep(0.2)
                raise AssertionError((expr, js("document.body.innerText")))

            def tap(expr: str, fraction: float = 0.5) -> None:
                x, y = js(
                    "(()=>{const r=("
                    + expr
                    + ").getBoundingClientRect();return [r.x+r.width*"
                    + str(fraction)
                    + ",r.y+r.height/2]})()"
                )
                for kind in ("mousePressed", "mouseReleased"):
                    call("Input.dispatchMouseEvent", type=kind, button="left", clickCount=1, x=x, y=y)
                time.sleep(0.55)

            def capture(label: str) -> None:
                print(label, js("document.body.innerText")[-620:])
                (out / (label + ".png")).write_bytes(base64.b64decode(call("Page.captureScreenshot")["data"]))

            def click(name: str) -> None:
                tap(
                    "Array.from(document.querySelectorAll('button')).find(b=>b.innerText.trim()==="
                    + json.dumps(name)
                    + ")"
                )

            visible = "Array.from(document.querySelectorAll('input')).filter(x=>x.offsetHeight && x.type==='text')"

            def values() -> list:
                return js(visible + ".map(e=>e.value)")

            def choose(old: str, new: str) -> None:
                tap(visible + ".find(e=>e.value===" + json.dumps(old) + ")")
                option = (
                    "Array.from(document.querySelectorAll('[role=option]')).find(e=>e.getBoundingClientRect().height>0&&e.innerText.trim()==="
                    + json.dumps(new)
                    + ")"
                )
                wait("!!" + option)
                tap(option)
                time.sleep(0.5)
                print("Selected", new, values())
                assert new in values()

            call("Runtime.enable")
            call("Log.enable")
            call("Page.navigate", url="http://127.0.0.1:8089/")
            wait("document.body?.innerText.includes('Grasp Force')")
            time.sleep(3)
            print(
                js(
                    "Array.from(document.querySelectorAll('input')).map(e=>[e.value,e.type,e.readOnly,e.getBoundingClientRect().height])"
                )
            )
            print("values", values())
            if values()[0] != "Position":
                choose(values()[0], "Position")
            if values()[1] != "book":
                choose(values()[1], "book")
            if values()[2] != "book_c0225":
                choose(values()[2], "book_c0225")
            if values()[3] != "100":
                choose(values()[3], "100")
            if values()[5] != "1×":
                choose(values()[5], "1×")
            click("Start")
            capture("initial")
            click("Lift")
            capture("lift")
            prev = "Position"
            for g in GROUPS.values():
                if prev != g:
                    choose(prev, g)
                assert all(v in values() for v in ["book", "book_c0225", "100"])
                click("End")
                wait("document.querySelector('#contact-force-overlay').innerText.includes('Hold')")
                body = js("document.body.innerText")
                if g.startswith("Position"):
                    assert "N/A" in body
                if "Fix Hold" in g:
                    assert "(Diagnostic)" in body
                print(body[-350:])
                prev = g
            click("Start")
            wait("document.body.innerText.includes('Default Position')")
            capture("default")
            choose("1×", "2×")
            click("Play / Pause")
            time.sleep(0.5)
            click("Play / Pause")
            capture("pause")
            time.sleep(0.5)
            print("Paused", js("document.body.innerText"))
            print(
                "slider",
                js(
                    "Array.from(document.querySelectorAll('[role=slider]')).map(e=>e.parentElement.outerHTML.slice(0,300))"
                ),
            )
            frozen = values()[4]
            assert float(frozen) > 0
            time.sleep(0.6)
            assert frozen == values()[4]
            tap("document.querySelector('[role=slider]').parentElement", 0.55)
            print("Seek", values())
            assert 4 < float(values()[4]) < 8
            click("Start")
            click("Play / Pause")
            wait("document.body.innerText.includes('11.172 / 11.172 s')")
            click("Hold")
            click("Focus")
            time.sleep(1)
            capture("hold")
            choose("book", "bowl")
            choose(next(v for v in values() if v.startswith("bowl_c")), "bowl_c0215")
            choose("100", "600")
            click("End")
            wait("document.body.innerText.includes('Object Dropped')")
            capture("failure")
            choose("600", "100")
            choose("bowl", "book")
            choose(prev, "Position")
            choose("2×", "1×")
            click("Start")
            print("Errors", len(errors))
            assert not errors
            print("PASS")
    finally:
        chrome.terminate()
        chrome.wait(timeout=15)
