"""One publishing loop behind separate, explicitly scoped mock and hardware entries.

Legacy single-side senders/actions remain unchanged. This module's CLI remains
mock-only; shared_hardware owns the hardware packet/review entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import signal
import threading
import time

from ada_grasp_ctrl.experiments.right_ros_contract import check_kinematics, kinematic_contract, side_names
from ada_grasp_ctrl.paths import resolve_from_root
from .settings import validate_domain
from .shared_packet import SIDES, load_shared_packet, receiver_config, validate_shared_packet
from .shared_stream import SharedStageStream


def execute_shared(packet: dict, log: object, canceled: threading.Event) -> dict:
    """Reuse existing model/preflight/watchdog/abort ownership for one combined stage stream.

    Args:
        packet: Validated explicit mock-only transport packet.
        log: Existing RunLog instance.
        canceled: Process cancellation flag, checked before every publication.

    Returns:
        Execution report; object grasp/lift success is not inferred from command completion.

    Raises:
        Exception: Any preflight, feedback, routing or combined-stage failure after bounded abort.
    """
    return _execute_shared(validate_shared_packet(packet), log, canceled, environment="mock")


def execute_hardware(
    packet: dict, log: object, canceled: threading.Event, *, reviewed_sha256: str, mpc_config: dict | None = None
) -> dict:
    """Require the exact operator-reviewed hardware packet before real-driver preflight."""
    import json
    from .shared_hardware import validate_hardware_packet

    checked = validate_hardware_packet(packet)
    digest = hashlib.sha256(json.dumps(checked, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != reviewed_sha256:
        raise ValueError("Operator-reviewed hardware packet identity differs")
    return _execute_shared(checked, log, canceled, environment="hardware", mpc_config=mpc_config)


def _execute_shared(
    packet: dict, log: object, canceled: threading.Event, *, environment: str, mpc_config: dict | None = None
) -> dict:
    """One transport owner after explicit scope validation; retain both runtime preflights."""
    validate_domain(environment, os.environ.get("ROS_DOMAIN_ID"))
    if environment == "mock" and os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST":
        raise ValueError("Shared mock execution requires localhost discovery")
    from .runtime import Runtime, ARM_COMMAND
    from .model import Model
    from dual_sharpa_wave.qos import hand_qos

    arms = packet["plan_identity"]["active_arms"]
    geometry_worker = None
    runtimes, models, stream = {}, {}, None
    mpc = None
    published = 0
    log.result.update(
        active_arms=arms,
        operation=f"shared_{environment}_stage_schedule",
        packet=packet,
        kinematic_authority=dict(
            geometry="project_snapshot" if environment == "hardware" else "matching_ros_and_snapshot",
            ros_geometry_compared=environment != "hardware",
            joint_limits="project_and_observed_models",
        ),
        joint_names={s: list(sum(side_names(s), ())) for s in SIDES},
    )

    def spin() -> None:
        if canceled.is_set():
            raise RuntimeError("Shared execution canceled")
        for rt in runtimes.values():
            rt.spin(0.0)

    def feedback() -> dict:
        result = {}
        for side, rt in runtimes.items():
            if not rt.fresh() or rt.fault:
                raise RuntimeError(f"{side}: stale/invalid feedback: {rt.fault}")
            a, h = rt.feedback["arm"], rt.feedback["hand"]
            result[side] = dict(
                joint_names=list(sum(side_names(side), ())),
                positions_rad=a.q.tolist() + h.q.tolist(),
                source_timestamp=min(a.received, h.received),
                receive_timestamp=max(a.received, h.received),
            )
        return result

    try:
        # Load collision geometry before ROS subscriptions start accumulating callbacks.
        start_validator = None
        if environment == "hardware" and packet.get("nominal_plan") is not None:
            from importlib.util import find_spec
            from .start_alignment import isolated_validator, placement_start_validator

            if find_spec("mujoco") is None or find_spec("pinocchio") is None:
                python = (mpc_config or {}).get("python") or str(resolve_from_root(".conda/bin/python"))
                geometry_worker, start_validator = isolated_validator(
                    packet, python, log.path / "start_alignment.log", canceled.is_set
                )
            else:
                start_validator = placement_start_validator(packet, canceled.is_set)
        for side in SIDES:
            config = receiver_config(packet, side)
            if environment == "hardware":
                config["operator_reviewed_joint_goal"] = True
            if len(arms) == 1 and side in arms:
                passive = "left" if side == "right" else "right"
                config["passive_positions_rad"] = packet["snapshot"][passive]["positions_rad"]
            runtimes[side] = Runtime(config, log)
        # No command publisher exists during either preflight. Even a passive side
        # must match the explicit environment before its stationary target is sent.
        log.result["driver_interfaces_by_side"] = {}
        for side, rt in runtimes.items():
            rt.preflight(side in arms)
            from copy import deepcopy

            log.result["driver_interfaces_by_side"][side] = deepcopy(log.result.get("driver_interfaces", {}))
            for branch in SIDES:
                observed = kinematic_contract(rt.description, branch)
                if environment != "hardware":
                    check_kinematics(packet["scene_kinematics"][branch], observed)
            models[side] = Model(rt.description, rt.c)
        limits = {
            side: dict(
                joint_names=list(sum(side_names(side), ())),
                **{
                    field: models[side].limits["arm"][i].tolist() + models[side].limits["hand"][i].tolist()
                    for i, field in enumerate(("lower", "upper", "velocity"))
                },
            )
            for side in SIDES
        }
        if mpc_config is not None:
            from .mpc_adapter import HardwareMPC

            mpc = HardwareMPC(packet, mpc_config, runtimes, log)
        stream = SharedStageStream(packet, limits, log.event, start_validator=start_validator, mpc=mpc)
        owner = runtimes[arms[0]]
        arm_pub = owner.node.create_publisher(owner.JointState, ARM_COMMAND, 1)
        hand_pubs = {
            s: owner.node.create_publisher(owner.JointState, runtimes[s].hand_command, hand_qos()) for s in arms
        }
        for side in arms:
            runtimes[side].pubs = dict(arm=arm_pub, hand=hand_pubs[side])
        log.result["command_publishers_created"] = True
        owner.wait(
            lambda: (
                arm_pub.get_subscription_count() >= 1
                and all(p.get_subscription_count() >= 1 for p in hand_pubs.values())
            ),
            "paired command discovery",
        )
        deadline = time.monotonic() + owner.c["startup_timeout"]
        while True:
            spin()
            stale_sides = [side for side, rt in runtimes.items() if not rt.fresh()]
            if not stale_sides:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Startup timeout waiting for fresh joint feedback: {', '.join(stale_sides)}")
            time.sleep(0.001)
        for side in arms:
            runtimes[side].watchdog()
        stream.start(feedback(), time.monotonic())
        next_tick = stream.last_tick + 0.01
        while not stream.done:
            spin()
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(0.001, next_tick - now))
                continue
            # Validate both sides and all publishers before preparing any command.
            for side in arms:
                runtimes[side].watchdog()
            frame = stream.tick(now, feedback())
            if frame is None:
                continue
            if canceled.is_set():
                raise RuntimeError("Shared execution canceled before publication")
            build_started = time.monotonic()
            stamp = owner.node.get_clock().now().to_msg()
            arm = owner.JointState(name=frame["arm"]["joint_names"], position=frame["arm"]["positions_rad"])
            arm.header.stamp = stamp
            hands = {}
            for side, data in frame["hands"].items():
                hands[side] = owner.JointState(name=data["joint_names"], position=data["positions_rad"])
                hands[side].header.stamp = stamp
            # DDS publication is not a transaction. A publish exception aborts the
            # complete stream; identical stamps expose any incomplete transport pair.
            arm_started = time.monotonic()
            arm_pub.publish(arm)
            arm_finished = time.monotonic()
            hand_publish_s = {}
            for side in arms:
                hand_started = time.monotonic()
                hand_pubs[side].publish(hands[side])
                hand_publish_s[side] = time.monotonic() - hand_started
            published += 1
            log.event(
                "paired_published",
                timing_s=dict(
                    checks_and_reference=build_started - now,
                    message_build=arm_started - build_started,
                    arm_publish=arm_finished - arm_started,
                    hand_publish=hand_publish_s,
                ),
                ros_stamp_ns=stamp.sec * 10**9 + stamp.nanosec,
                publisher_node=owner.node.get_fully_qualified_name(),
                **frame,
            )
            if hasattr(log, "path") and (published % 10 == 0 or stream.done):
                from .runtime import save

                temporary = log.path.parent / "execution_state.tmp"
                save(
                    temporary,
                    dict(
                        candidate_id=packet["plan_identity"]["candidate_id"],
                        source_schedule_sha256=packet["source_schedule_sha256"],
                        phase=frame["phase"],
                        index=frame["index"],
                        progress=frame["progress"],
                        monotonic_time=now,
                        feedback=frame["feedback"],
                        done=stream.done,
                    ),
                )
                temporary.replace(log.path.parent / "execution_state.json")
            next_tick = now + 0.01
        log.result.update(
            final_state="DONE",
            task_completed=True,
            published_frames=published,
            completed_stages=stream.index,
            hand_arrival_required=False,
        )
        return log.result
    except BaseException as error:
        if stream is not None:
            stream.abort(str(error))
        log.result.update(
            final_state="FAULT",
            task_completed=False,
            abort_reason=str(error),
            completed_stages=stream.index if stream is not None else 0,
            published_frames=published,
        )
        for side in arms:
            if side in runtimes:
                try:
                    runtimes[side].abort()
                except Exception as stop_error:
                    log.event("shared_stop_error", side=side, error=str(stop_error))
        raise
    finally:
        if geometry_worker is not None:
            geometry_worker.close()
        if mpc is not None:
            mpc.close()
        for rt in runtimes.values():
            rt.node.destroy_node()


def main(argv: list[str] | None = None) -> int:
    """Validate explicit isolated mock scope before ROS initialization; never use domain 87."""
    return executor_main(argv, environment="mock")


def executor_main(argv: list[str] | None = None, *, environment: str) -> int:
    """Run explicitly scoped transport; hardware additionally binds the operator-reviewed file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--ros-domain-id", required=True, type=int)
    if environment == "hardware":
        parser.add_argument("--reviewed-sha256", required=True)
        parser.add_argument("--mpc-settings", help="Frozen episode settings from the existing preview")
    args = parser.parse_args(argv)
    try:
        domain = validate_domain(environment, args.ros_domain_id)
        if os.environ.get("ROS_DOMAIN_ID") != str(domain):
            raise ValueError("ROS_DOMAIN_ID must explicitly match --ros-domain-id before startup")
        if environment == "mock" and os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST":
            raise ValueError("Shared mock execution requires ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST")
        path = resolve_from_root(args.targets)
        if environment == "hardware":
            from .shared_hardware import load_hardware_packet

            packet = load_hardware_packet(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != args.reviewed_sha256:
                raise ValueError("Operator-reviewed packet file changed")
        else:
            packet = load_shared_packet(path)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from .runtime import RunLog, save

    root = resolve_from_root(args.output_root, "output")
    root.mkdir(parents=True, exist_ok=False)
    canceled = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda signum, frame: canceled.set()) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    log = None
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    try:
        config = receiver_config(packet, packet["plan_identity"]["active_arms"][0])
        log = RunLog(str(root), config, args)
        save(
            root / "run_manifest.yaml",
            dict(
                schema_version=1,
                environment=environment,
                ros_domain_id=domain,
                packet_path=str(path),
                packet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
        )
        if environment == "hardware":
            import json

            digest = hashlib.sha256(json.dumps(packet, sort_keys=True, allow_nan=False).encode()).hexdigest()
            mpc_config = json.loads(resolve_from_root(args.mpc_settings).read_text()) if args.mpc_settings else None
            if mpc_config is not None and mpc_config["packet_sha256"] != args.reviewed_sha256:
                raise ValueError("MPC settings refer to a different reviewed packet")
            execute_hardware(packet, log, canceled, reviewed_sha256=digest, mpc_config=mpc_config)
        else:
            execute_shared(packet, log, canceled)
        return 0
    except BaseException as error:
        if log is not None:
            log.result.update(final_state="FAULT", task_completed=False, abort_reason=str(error))
        print(f"Shared {environment} execution failed: {error}", flush=True)
        return 1
    finally:
        if log is not None:
            log.finish()
            save(root / "run_report.json", log.result)
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
