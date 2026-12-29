"""Playback and GUI checks for the archived and new conditions."""

import sys
import numpy as np
import viewer
import measure
from penalty_batch import B, D, CFG, SMOKE

measure.B = B


def test(player: viewer.Player) -> None:
    """Exercise all five labels with the saved trajectories and accepted predictions."""
    assert len(player.records) == 1000 and len(player.finished) >= 412
    for g in "ABCDE":
        keys = [k for k in player.finished if k[2].startswith(g)]
        selection = [k for k in keys if k[:2] in SMOKE]
        if len(keys) == 200:
            selection += [next(k for k in keys if not player.finished[k]["clean"])]
        assert len(selection) >= 4
        for key in selection:
            r = player.records[key]
            player.obj.value = r["key"]
            player.choice.options = player.options()
            player.choice.value = r["candidate"]
            player.mass.value = str(r["mass_g"])
            player.method.value = r["display"]
            player.load()
            assert not player.pending and player.label == key
            for phase in ("lift", "hold"):
                idx = np.flatnonzero(player.data["phase"] == phase)
                if not len(idx):
                    continue
                i = idx[len(idx) // 2]
                player.seek(player.t[i])
                assert np.isfinite(player.target[i]) and "Predicted" in player.info.content
                print(key, player.info.content.replace("\n", " "))
    player.server.stop()


if __name__ == "__main__":
    testing = "--test" in sys.argv
    if testing:
        viewer.Player.run = test
    viewer.serve(CFG, B, D, 18103 if testing else 8089)
