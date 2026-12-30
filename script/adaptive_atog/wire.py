"""Exercise the real Viser protocol and compare the HUD with the selected run."""

import re
from pathlib import Path
import time
import sys
import msgspec
import viser
from websockets.sync.client import connect
from test_object_placement_web import receive
from frames import Run, folder, minimum


def verify(port: int, shot: object = None, full: bool = False) -> None:
    import os

    root = Path(os.environ["ATOG_ROOT"])
    ui = {}
    hud = ""
    with connect(f"ws://127.0.0.1:{port}", subprotocols=[f"viser-v{viser.__version__}"], max_size=None) as ws:
        ws.send(
            msgspec.msgpack.encode(
                dict(
                    type="ViewerCameraMessage",
                    wxyz=[1, 0, 0, 0],
                    position=[2, -2, 2],
                    fov=1.0,
                    near=0.01,
                    far=100.0,
                    image_height=600,
                    image_width=800,
                    look_at=[0, 0, 0],
                    up_direction=[0, 0, 1],
                )
            )
        )

        def until(fn: object) -> None:
            nonlocal hud
            start = time.monotonic()
            while not fn():
                assert time.monotonic() - start < 25, hud[:500]
                for a in receive(ws):
                    props = a.get("props", {})
                    if "label" in props and "uuid" in a:
                        ui[props["label"]] = dict(**props, uuid=a["uuid"])
                    content = a.get("updates", props).get("content", "")
                    if 'id="atog"' in content:
                        hud = content

        def send(k: str, v: object = True) -> None:
            ws.send(msgspec.msgpack.encode(dict(type="GuiUpdateMessage", uuid=ui[k]["uuid"], updates=dict(value=v))))

        def cursor():
            return int(re.search('data-relative="(-?[0-9]+)"', hud)[1])

        def check(p, m, pair, pos=None):
            runs = [Run(folder(root, p, m, g)) for g in pair]
            until(lambda: all(r.info["run_id"] in hud for r in runs) and (pos is None or cursor() == pos))
            anchor = "Lift" if all(r.lift is not None for r in runs) else "Squeeze"
            for r in runs:
                i = r.events[anchor] + cursor()
                chunk = hud.split(r.info["run_id"] + '"')[1].split("</section>")[0]
                assert f'data-frame="{i}"' in chunk, (i, hud[:400])
                if i < 0 or i > r.end:
                    assert "已結束" in chunk or "尚未開始" in chunk
                    continue
                t = r.tick(i)
                assert f"{r.f['grip'][i]:.2f} N" in chunk
                target = minimum(t)[0]
                if target is not None:
                    label = {">=": "≥", "<=": "≤", "=": "="}[t["mode"]]
                    assert f"{label} {target:.2f} N" in chunk
                print(r.info["run_id"], i, cursor(), r.ms[i], target, r.f["grip"][i], flush=True)

        until(lambda: bool(hud and "Reload data" in ui))
        print(sorted(ui), flush=True)
        check("c0263", "600", "EG", 0)
        for a, b, i in [
            ("Step", "+4 ms", 1),
            ("Step", "−4 ms", 0),
            ("Step", "−4 ms", -1),
            ("Step", "+4 ms", 0),
            ("Decision", "+100 ms", 25),
            ("Decision", "−100 ms", 0),
        ]:
            send(a, b)
            check("c0263", "600", "EG", i)
        send("Curves", True)
        send("Relative seconds", 0.7)
        check("c0263", "600", "EG", 175)
        if shot:
            shot("EG600")
        send("Curves", False)
        send("Mass (g)", "800")
        check("c0263", "800", "EG", 0)
        send("Pairs", "D/E")
        check("c0263", "800", "DE", 0)
        send("Pose", "c0249")
        check("c0249", "800", "DE", 0)
        send("Relative seconds", 2.2)
        check("c0249", "800", "DE", 550)
        if shot:
            shot("DE800")
        send("More pairs", "B/C")
        check("c0249", "800", "BC")
        send("Pose", "c0233")
        check("c0233", "800", "BC")
        assert "missing_grasp" in hud
        send("Event", "Rejection")
        time.sleep(0.25)
        send("Jump", "Left event")
        until(lambda: "Rejected · Hold current" in hud and cursor() == 0)
        check("c0233", "800", "BC", 0)
        if shot:
            shot("BC800")
        send("Compare", False)
        until(lambda: hud.count("data-run") == 1)
        send("Compare", True)
        until(lambda: hud.count("data-run") == 2)
        send("Pairs", "E/G")
        until(lambda: "/800/E" in hud and "/800/G" in hud)
        send("Pose", "c0263")
        until(lambda: "c0263/800/E" in hud)
        send("Mass (g)", "600")
        until(lambda: "c0263/600/E" in hud)
        send("Sync", "Lift")
        until(lambda: 'data-frame="1350"' in hud and cursor() == 0)
        check("c0263", "600", "EG", 0)
        send("Playback", "Play / Pause")
        until(lambda: "Playing" in hud and cursor() > 2)
        send("Playback", "Play / Pause")
        until(lambda: "Paused" in hud)
        send("Seek", "Home")
        check("c0263", "600", "EG", 0)
        print("PASS", flush=True)


if __name__ == "__main__":
    verify(int(sys.argv[1]))
