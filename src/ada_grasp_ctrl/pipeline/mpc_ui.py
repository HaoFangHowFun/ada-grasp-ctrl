"""Two existing-preview controls; values are frozen only at Execute."""

from .mpc_episode import settings, validate_execution


class MPCControls:
    """Use the isolated force default/validation without an extra confirmation."""

    def __init__(self, server: object, config: dict) -> None:
        self.config = config
        defaults = settings(config)
        self.enabled = server.gui.add_checkbox("Enable MPC", initial_value=defaults["enabled"])
        self.force = server.gui.add_number(
            "Grip Floor [N]" if defaults.get("mode") == "load_adaptive" else "Target Normal Force [N]",
            initial_value=defaults["target_normal_force"],
            step=0.1,
        )
        self.plan = None
        self.status = server.gui.add_markdown("")
        self.enabled.on_update(lambda _: self.preview(self.plan))
        self.force.on_update(lambda _: self.preview(self.plan))
        self.preview(None)

    def preview(self, plan: dict | None) -> None:
        """Display effective selection/settings without freezing the next execution."""
        self.plan = plan
        try:
            values = settings(
                self.config, dict(enabled=self.enabled.value, target_normal_force=self.force.value), plan=plan
            )
            info = validate_execution(plan, values) if plan is not None else None
            state = (
                ("active" if info["active"] else "inactive")
                if info
                else ("requested; awaiting selection" if values["enabled"] else "disabled")
            )
            reason = (
                (info["reason"] if info else "")
                + " "
                + values.get("mode", "")
                + " "
                + values.get("adaptive_profile", "")
            )
            self.status.content = (
                f"MPC {state} · {values['target_normal_force']:g} N · {reason}. "
                "Preview is nominal; executed grasp and held fingers may differ."
            )
        except (ValueError, TypeError) as error:
            self.status.content = f"MPC settings: {error}"

    def freeze(self, plan: dict) -> dict:
        """Validate and snapshot requested settings for this execution only."""
        values = settings(
            self.config, dict(enabled=self.enabled.value, target_normal_force=self.force.value), plan=plan
        )
        info = validate_execution(plan, values)
        self.enabled.disabled = self.force.disabled = True
        self.status.content = (
            f"MPC {'active' if info['active'] else 'inactive'} · {values['target_normal_force']:g} N · "
            f"{info['reason']}. Preview is nominal; executed grasp and held fingers may differ."
        )
        return values

    def reset(self) -> None:
        self.enabled.disabled = self.force.disabled = False
        self.preview(None)


def execution_settings(config: dict, values: dict, packet_path: object, output: object) -> str:
    """Bind frozen controller settings to reviewed geometry without rewriting the packet."""
    from pathlib import Path
    from ada_grasp_ctrl.paths import resolve_from_root
    from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
    from ada_grasp_ctrl.placement.session import write_json

    deployment = config.get("active_hardware", {})
    record = dict(
        settings=values,
        packet_sha256=file_hash(Path(packet_path)),
        python=str(resolve_from_root(config.get("mpc_python") or deployment["mpc_python"])),
        package_share=str(resolve_from_root(config.get("mpc_package_share") or deployment["mpc_package_share"])),
        robot_snapshot=str(resolve_from_root(config["robot_snapshot"])),
        table_plane=str(resolve_from_root(config["table_plane"])),
    )
    write_json(Path(output), record)
    return str(output)
