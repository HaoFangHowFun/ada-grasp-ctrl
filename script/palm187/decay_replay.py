"""Loopback-only viewer and replay checks for both experimental groups."""

import sys
import numpy as np
import measure
import viewer
from decay_batch import B, D, CFG

measure.B = B


def test(player: viewer.Player) -> None:
    """Validate navigation, target, measured force and compensation across both groups."""
    assert len(player.records) == len(player.finished) == 400
    for group in "AB":
        for clean in [True, False]:
            keys = [k for k, r in player.finished.items() if k[2].startswith(group) and r["clean"] == clean]
            if not keys:
                continue
            key = next((k for k in keys if k[:2] == ("can_c0251", 800)), keys[0])
            r = player.records[key]
            player.obj.value = r["key"]
            player.choice.options = player.options()
            player.choice.value = r["candidate"]
            player.mass.value = str(r["mass_g"])
            player.method.value = r["display"]
            player.load()
            assert not player.pending
            if group == "B" and clean:
                i = next(i for i, text in enumerate(player.extra) if "**decay**" in text)
                player.seek(player.t[i])
                assert "**decay**" in player.info.content
                print("Verified decay", player.info.content)
            for phase in ("lift", "hold"):
                idx = np.flatnonzero(player.data["phase"] == phase)
                if idx.size:
                    i = idx[len(idx) // 2]
                    player.seek(player.t[i])
                    assert np.isfinite(player.target[i]) and "S —" not in player.info.content
                    print(key, player.info.content.replace("\n", " "))
    player.server.stop()


if __name__ == "__main__":
    check = "--test" in sys.argv
    if check:
        viewer.Player.run = test
    viewer.serve(CFG, B, D, 18093 if check else 8089)
