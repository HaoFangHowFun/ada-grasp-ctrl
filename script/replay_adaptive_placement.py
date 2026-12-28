"""Preview one recorded Adaptive Placement run with synchronized force readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from replay_me231a import Replay
import viser
from viser._messages import RunJavascriptMessage


class PlacementReplay(Replay):
    """Keep the standard timeline, camera, playback controls and measured poses."""

    def load(self, label: str) -> None:
        folder, _ = self.cases[label]
        samples = [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]
        self.timestamps = np.array([s["time_s"] for s in samples])
        self.forces = [s["fingers"] for s in samples]
        with np.load(folder / "replay.npz") as frames:
            self.extra = {key: frames[key] for key in ("solver_status", "slip_n", "table_contacts")}
            if "control_phase" in frames:
                for key in ("control_phase", "extra_mm", "support_ms", "wrist_rad", "support"):
                    self.extra[key] = frames[key]
        if not hasattr(self, "axes"):
            self.axes = {
                name: self.server.scene.add_frame("/placement/" + name, axes_length=0.065, axes_radius=0.0025)
                for name in ("right_hand_flange", "object")
            }
        super().load(label)
        self.preopen_time = self.preopen_time or self.times[-1]
        self.preopen.disabled = False
        self.seek(self.times[0])

    def draw(self) -> None:
        super().draw()
        i, f = self.index, self.frames
        j = np.searchsorted(self.timestamps, self.times[i] + 1e-9, side="right") - 1
        goal = f["grip_target"][i]
        target = f"{goal:.2f} N" if np.isfinite(goal) else "—"
        for name, axis in self.axes.items():
            body = self.data.body(name)
            axis.position = body.xpos.copy()
            axis.wxyz = body.xquat.copy()
        phase = str(self.extra.get("control_phase", f["phase"])[i])
        phase = {
            "slow_descent": "Slow Descent",
            "release_2": "Release",
            "post_release_observation": "Observation",
            "alignment": "Alignment",
            "unloading": "Unloading",
        }.get(phase, phase)
        more = ""
        if "extra_mm" in self.extra:
            roll, pitch = np.rad2deg(self.extra["wrist_rad"][i, :2])
            support = (
                "Confirmed" if self.extra["support"][i] else "Confirming" if self.extra["support_ms"][i] > 0 else "No"
            )
            more = (
                f"Hand Fz           {f['hand_fz'][i]:.2f} N\n"
                f"Wrist ΔR / ΔP     {roll:+.2f}° / {pitch:+.2f}°\n"
                f"Extra descent     {self.extra['extra_mm'][i]:.2f} mm\n"
                f"Table support     {support}\n"
            )
        if phase == "place":
            phase = "Descent"
        status = self.extra["solver_status"][i]
        self.hud = (
            f"Adaptive Placement   /   {phase}\n"
            f"Simulation time   {self.times[i]:.3f} / {self.times[-1]:.3f} s\n"
            f"Target grip       {target}\nMeasured grip     {f['grip'][i]:.2f} N\n"
            f"Slip compensation +{self.extra['slip_n'][i]:.2f} N\n"
            f"Object tilt       {f['tilt_deg'][i]:.2f}°\n"
            f"Table Fz          {f['table_fz'][i]:.2f} N\n{more}Solver            {status}\n"
            f"\nNormal forces · N (50 Hz)\n"
        )
        if j >= 0:
            for name, force in self.forces[j].items():
                self.hud += f"{name.title():7} {force:6.2f}  " + "▰" * min(16, round(force)) + "\n"
        self.hud += f"Table   {f['table_fz'][i]:6.2f}  " + "▰" * min(16, round(max(0, f["table_fz"][i])))
        self.hud += f"\nTable contacts    {self.extra['table_contacts'][i]}"
        if i == len(self.times) - 1:
            self.hud += f"\n{self.meta['outcome']}"
        for client in self.server.get_clients().values():
            self.overlay(client)

    def overlay(self, client: viser.ClientHandle) -> None:
        """Send only current text to each connected client, without retaining prior frames."""
        script = (
            """(()=>{let h=document.getElementById('mugHUD');
        if(!h){h=document.createElement('div');h.id='mugHUD';
        h.style.cssText='position:fixed;top:12px;left:12px;z-index:90;pointer-events:none;background:#102339e8;'
        +'color:#ecffff;border-left:4px solid #44d8b8;padding:12px;border-radius:8px;'
        +'font:clamp(10px,1vw,14px)/1.4 monospace;white-space:pre-wrap;max-width:44vw';
        document.body.append(h)}h.textContent="""
            + json.dumps(self.hud)
            + "})()"
        )
        client._websock_connection.queue_message(RunJavascriptMessage(script))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="Adaptive Placement")
    try:
        if server.get_port() != args.port:
            raise RuntimeError("Requested port unavailable")
        app = PlacementReplay(server, args.run)
        server.on_client_connect(app.overlay)
        app.seek(app.times[-1])
        print(app.hud, flush=True)
        app.seek(app.times[0])
        print(f"READY http://127.0.0.1:{args.port}", flush=True)
        app.run()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
