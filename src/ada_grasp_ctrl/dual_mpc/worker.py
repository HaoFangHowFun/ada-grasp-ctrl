"""Isolated episode worker; JSON IPC only, no ROS imports or actuator handles."""

from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def main() -> None:
    """Use actual side models and tactile adapters behind the existing IPC boundary."""
    import torch  # noqa: F401
    import numpy as np
    from ada_grasp_ctrl.robot_environment import DualArmModel
    from ada_grasp_ctrl.experiments.right_ros_contract import side_names
    from ada_grasp_ctrl.pipeline.mpc_episode import Episode, settings
    from ada_grasp_ctrl.contact import ContactObservation
    from ada_grasp_ctrl.contact.compatibility import TactileContactEstimator
    from ada_grasp_ctrl.tactile_preview.adapter import TactileAdapter
    from ada_grasp_ctrl.tactile_preview.geometry import GeometryCatalog
    from ada_grasp_ctrl.tactile_preview.kinematics import load_hand
    from ada_grasp_ctrl.mpc.offline import json_value
    from ada_grasp_ctrl.mpc.contracts import fresh
    from ada_grasp_ctrl.pipeline.mpc_handoff import CarryChecks, carry_stages, release_stages
    from ada_grasp_ctrl.pipeline.mpc_retreat import hardware_retreat

    init = json.loads(sys.stdin.readline())
    with redirect_stdout(sys.stderr):
        robot = DualArmModel.load(Path(init["robot_snapshot"]))
        scene = SimpleNamespace(robot=robot, sim=SimpleNamespace(model=robot.mj_model))
        requested = settings({}, init["settings"])
        plan = init["plan"]
        initial = np.asarray(sum((plan["snapshot"][s]["positions_rad"] for s in ("left", "right")), []))
        episode = Episode(scene, plan, requested, initial)
        side = episode.side
        now = 0.0
        package = Path(init["package_share"])
        hand = load_hand(package / f"urdf/{side}_sharpa_wave_with_flange.urdf", package, side=side, load_meshes=False)
        adapter = TactileAdapter(
            hand, GeometryCatalog.installed_candidate(), side=side, stale_after=0.2, pose_skew=0.15, clock=lambda: now
        )
        checks = CarryChecks(plan, robot, init["table_plane"])
        estimator = TactileContactEstimator(
            episode.runner.robot_adaptor,
            object_bodies=("object",),
            side=side,
            tactile_joint_names=tuple(hand.actuated_joint_names),
            friction_mu=episode.runner.grasp_ctrl.mu,
            allow_candidate_geometry=True,
            measured_force_policy="diagnostic",
            ambiguous_contact_policy="omit",
        )
    print(json.dumps(dict(ready=True, schema_version=1)), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        began = time.monotonic()
        now = request["now"]
        try:
            with redirect_stdout(sys.stderr):
                if request.get("operation") == "plan_retreat":
                    stage, report = hardware_retreat(checks, request["feedback"], request["goal"], request["limits"])
                    result = dict(stages=[stage], retreat_planning=report)
                    result.update(request_id=request["request_id"], operation="plan_retreat")
                    print(json.dumps(result, allow_nan=False), file=sys.__stdout__, flush=True)
                    continue
                if request.get("operation") in ("validate_carry", "validate_release"):
                    builder = release_stages if request["operation"] == "validate_release" else carry_stages
                    if request["operation"] == "validate_release":
                        episode.finish_placement(
                            now, np.asarray(request["goal"]), np.asarray(request["feedback"][side]["positions_rad"])
                        )
                    stages = builder(plan, side, request["goal"], request["limits"])
                    result = dict(stages=stages, carry_checked=checks.validate(stages, request["feedback"]))
                    result.update(request_id=request["request_id"], operation=request["operation"])
                    print(json.dumps(result, allow_nan=False), file=sys.__stdout__, flush=True)
                    continue
                fb = SimpleNamespace(**request["feedback"])
                if fb.joint_names != list(sum(side_names(episode.side), ())):
                    raise ValueError("MPC feedback names differ from selected side")
                fresh(fb.source_timestamp, fb.receive_timestamp, now, 0.2)
                tactile = request["tactile"]
                snapshot = adapter.update(
                    tactile.get("frames", {}),
                    tactile.get("joints", {}),
                    errors=tactile.get("errors", {}),
                    allow_unverified_geometry=True,
                )
                estimate = estimator.estimate(snapshot, fb, now)
                observation = estimate.require_observation()
                errors = tuple(v for v in tactile.get("source_issues", {}).values() if v)
                if errors:
                    observation = ContactObservation(now, (), "receipt_aligned_tactile", False, errors)
                result = episode.step(
                    now,
                    np.asarray(fb.positions_rad),
                    np.asarray(request["q_cmd"]),
                    observation,
                    hardware=True,
                    phase=request.get("phase"),
                    reference=request.get("reference"),
                    reference_time=request.get("reference_time_s"),
                )
                result["diagnostics"]["contact_provenance"] = estimate.provenance
                result["diagnostics"]["adapter_snapshot"] = asdict(snapshot)
        except Exception as error:
            result = dict(
                complete=False,
                command=None,
                error=f"{type(error).__name__}: {error}",
                solver_diagnostics=episode.runner.grasp_ctrl.r_data["solver_diagnostics"],
                solver_degraded=episode.runner.grasp_ctrl.solver_degraded,
            )
        result.update(computed_at=now, solve_duration_s=time.monotonic() - began)
        result.update(request_id=request.get("request_id"), operation=request.get("operation", "solve"))
        print(json.dumps(json_value(result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
