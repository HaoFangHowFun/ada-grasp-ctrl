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

root = Path(os.environ["LMN_ROOT"])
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
            shot("IN800")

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
                    "[...document.querySelectorAll('[role=option]')].find(x=>x.getClientRects().length&&x.textContent.trim()==="
                    + json.dumps(new)
                    + ")"
                )
                until("!!" + opt)
                js(opt + ".click()")
                time.sleep(0.5)

            def check(pair, pose="c0263", mass=800, pos=0):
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
                    base = root if rid[-1] in "ILMN" else root.parents[1] / "adaptive_mpc_atog/20261221_125057"
                    run = Run(folder(base, pose, mass, rid[-1]))
                    t = run.tick(int(frame))
                    assert f"Actual {run.f['grip'][int(frame)]:.2f} N" in txt
                    if t and t["target"] is not None:
                        assert f"{t['target']:.2f} N" in txt
                    from signals import sample

                    v = sample(run, int(frame))
                    if v:
                        assert f"{v['speed_mm_s']} mm/s · {v['nominal_mm']:.2f} mm" in txt
                        assert f"Wrist − COM {v['gap_mm']:.2f} mm" in txt
                    evidence.append([rid, int(frame), txt])
                return [int(frame) for _, frame, _ in data]

            evidence = []
            home = check("IN")
            toggle = """(()=>{let e=[...document.querySelectorAll('body *')].find(
              e=>e.textContent.trim()==='Compare'&&e.getClientRects().length);
              while(e&&!e.querySelector('input[type=checkbox]'))e=e.parentElement;
              if(!e)return false;
              e.querySelector('input[type=checkbox]').click();return true})()"""
            assert js(toggle)
            until("document.querySelectorAll('#atog section').length===1")
            check("I")
            shot("single")
            assert js(toggle)
            check("IN")
            for label, rel in [("+4 ms", 1), ("−4 ms", 0), ("+100 ms", 25), ("−100 ms", 0)]:
                button(label)
                assert check("IN", pos=rel) == [v + rel for v in home]
            select("Squeeze", "Slip")
            button("Left event")
            check("IN", pos=70)
            select("Slip", "Add force")
            button("Right event")
            check("IN", pos=175)
            shot("first_add")
            select("Add force", "Clear event")
            button("Left event")
            until("document.querySelector('#atog').innerText.includes('NA · Clear')")
            select("Clear event", "Max force")
            button("Right event")
            check("IN", pos=None)
            until("document.querySelector('#atog').innerText.includes('STOP')")
            shot("short_stop")
            button("Home")
            for pair in ["IL", "IM", "LM", "LN", "MN", "IN"]:
                button("/".join(pair))
                check(pair)
            select("800", "600")
            check("IN", mass=600)
            shot("IN600")
            select("600", "800")
            check("IN")
            select("Lift", "Distance")
            for _ in range(19):
                button("+100 ms")
            assert check("IN", pos=475) == [home[0] + 238, home[1] + 475]
            shot("distance19")
            button("+100 ms")
            assert check("IN", pos=500) == [home[0] + 250, home[1] + 500]
            shot("distance20")
            button("+100 ms")
            assert check("IN", pos=525) == [home[0] + 275, home[1] + 525]
            shot("distance22")
            select("Distance", "Independent")
            check("IN")
            button("+100 ms")
            assert check("IN", pos=25) == [home[0] + 25, home[1]]
            select("Left side", "Right side")
            button("+4 ms")
            assert check("IN", pos=1) == [home[0] + 25, home[1] + 1]
            select("Independent", "Lift")
            check("IN")
            select("c0263", "c0249")
            select("Max force", "Clear event")
            button("Left event")
            check("IN", "c0249", pos=409)
            shot("clear")
            button("Play / Pause")
            until("Number(document.querySelector('#atog').dataset.relative)>420")
            button("Play / Pause")
            time.sleep(1)
            pos = js("document.querySelector('#atog').dataset.relative")
            time.sleep(0.5)
            assert pos == js("document.querySelector('#atog').dataset.relative")
            select("c0249", "c0263")
            select("Clear event", "Squeeze")
            button("Reload data")
            check("IN")
            (root / "browser_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1))
            print("PASS", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=12)
