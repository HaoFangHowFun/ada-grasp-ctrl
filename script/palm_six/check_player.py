"""Run the real player against an in-memory Viser message queue, with no listener."""

import asyncio
import threading
from unittest.mock import patch
import numpy as np
from viser.infra._infra import AsyncMessageBuffer, WebsockServer
from . import viewer
from .archive import D, save


def offline(server: WebsockServer) -> None:
    loop = asyncio.new_event_loop()
    server._background_event_loop = loop
    server._broadcast_buffer = AsyncMessageBuffer(loop, persistent_messages=True)
    threading.Thread(target=loop.run_forever, daemon=True).start()


def main() -> None:
    with patch.object(viewer, "socket"), patch.object(WebsockServer, "start", offline):
        player = viewer.Player()
    passed = 0
    samples = 0
    for r in player.rows.values():
        if player.obj.value != r["object"]:
            player.obj.value = r["object"]
            player.load()
        player.controller.value = viewer.GROUPS[r["group"]]
        player.grasp.value = r["candidate"]
        player.mass.value = r["mass"]
        player.load()
        assert player.r == r
        z = player.z
        for ix in np.unique(
            [
                0,
                r["frames"] - 1,
                *np.flatnonzero(z["stage"][1:] != z["stage"][:-1]) + 1,
                min(r["switch"], r["frames"] - 1),
            ]
        ):
            player.seek(z["t"][ix])
            assert player.overlay.content == viewer.hud(r, z, ix)
            np.testing.assert_array_equal(player.sim.data.qpos, z["q"][ix])
            s = slice(*z["offsets"][ix : ix + 2])
            for n, arrow in enumerate(player.forces.arrows.values(), 1):
                mask = z["kind"][s] == n
                assert arrow.visible == bool(mask.any())
                if mask.any():
                    pts = z["pos"][s][mask]
                    np.testing.assert_allclose(arrow.points[:, 0], pts, atol=1e-7)
                    np.testing.assert_allclose(arrow.points[:, 1], pts + 0.01 * z["force"][s][mask], atol=1e-7)
            samples += 1
        passed += 1
    save(D / "player_check.json", dict(cases=passed, samples=samples))
    print("PASS", passed, samples)


if __name__ == "__main__":
    main()
