"""Cached source inference and revision-bound placement selection, with no execution export."""

from copy import deepcopy
from collections import Counter
from pathlib import Path
import time

from ada_grasp_ctrl.grasp_selection.multi_arm import select_candidates
from ada_grasp_ctrl.grasp_selection.types import jsonable
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json, file_hash
from ada_grasp_ctrl.placement.feasibility import PlacementGate
from ada_grasp_ctrl.placement.session import write_json
from ada_grasp_ctrl.motion_planning.progress import report_progress, failure_summary
from .cartesian_approach import approach_results
from .dual_inference import infer_live_sides
from .dual_scene import live_scene
from .dual_selection import select_live_hierarchical
from .simulation_plan import simulation_candidates

LABEL = "Endpoint IK preview — transport path / placement stability not validated"


class PlacementPreview:
    """One settled observation's raw predictions; callers serialize worker access."""

    def __init__(self, config: dict, selector: str, root: Path, state: dict, processes: object) -> None:
        self.config, self.selector, self.root, self.state, self.processes = (
            deepcopy(config),
            selector,
            root,
            state,
            processes,
        )
        self.rows = self.native = None
        self.accepted_plan = None
        self.failure = None
        self.robot, self.static = live_scene(
            Path(config["robot_snapshot"]), state, read_json(Path(config["table_plane"])), simulation_planning=True
        )
        self.source_hash = file_hash(root / "object/object.npz")

    def prepare(self, target: dict, destination: Path, canceled: object, *, sim: object = None) -> dict | None:
        """Infer once on the source and reevaluate endpoint IK for each confirmed target."""
        with approach_results():
            return self._prepare(target, destination, canceled, sim=sim)

    def _prepare(self, target: dict, destination: Path, canceled: object, *, sim: object = None) -> dict | None:
        """Evaluate one fixed source/target with a fresh approach-result cache."""
        report_progress(phase="source_inference")
        if file_hash(self.root / "object/object.npz") != self.source_hash:
            raise ValueError("Original observation changed")
        if self.failure:
            raise RuntimeError(self.failure)
        if self.rows is None:
            try:
                rows = infer_live_sides(self.root / "object", self.config, self.processes, self.root)
                self.rows = simulation_candidates(rows, self.config)
                write_json(self.root / "simulation_candidates.json", dict(schema_version=1, candidates=self.rows))
                if self.config["grasp_model"] == "native_multimode":
                    self.native = read_json(self.root / "candidates.json")
            except Exception as error:
                self.failure = f"Source inference failed; Reset Scene to retry: {type(error).__name__}: {error}"
                raise
        if canceled():
            raise RuntimeError("Placement evaluation canceled")
        report_progress(phase="grasp_ik", candidate_total=len(self.rows))
        online = sim is not None and self.config.get("simulation", {}).get("placement_planner") != "rrt_connect"
        gate = PlacementGate(self.robot, self.static, target, canceled, simulation_branches=online)
        self.accepted_plan = None
        attempts = []

        def try_branch(mode: str, branch: dict) -> bool:
            placements = branch["placement"].get("feasible_branches", [branch["placement"]])
            for index, placement in enumerate(placements):
                trial = deepcopy(branch)
                trial["placement"].update(placement)
                if try_place_branch(mode, trial):
                    # The selection report and endpoint hashes must name the actual accepted branch.
                    branch.update(trial)
                    return True
                paired_forward = branch["required_arms"] == ["left", "right"]
                if paired_forward or attempts[-1]["stage"] in (
                    "hand_preshape",
                    "approach",
                    "pregrasp",
                    "pregrasp_endpoint",
                    "pregrasp_connector",
                    "grasp",
                    "squeeze",
                ):
                    # These phases depend on the source grasp, not the destination IK
                    # branch. Changing only the latter cannot repair this prefix.
                    # Paired carry also adopts forward IK from the source attachment;
                    # unlike single-arm fallback, it never uses the old Place q56.
                    skipped = [p.get("seed_index") for p in placements[index + 1 :]]
                    attempts[-1].update(skipped_place_seed_indices=skipped, retry_scope="next_grasp_branch")
                    write_json(destination / "planning_attempts.json", dict(attempts=jsonable(attempts)))
                    if skipped:
                        report_progress(
                            last_failure=(
                                f"{attempts[-1]['stage']}: {failure_summary(attempts[-1]['reason'])}; "
                                f"skipping {len(skipped)} duplicate place-branch retries"
                            )
                        )
                    break
            return False

        def try_place_branch(mode: str, branch: dict) -> bool:
            from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
            from .simulation_placement import prepare_branch

            if canceled():
                raise InterruptedError("Placement preparation canceled")
            began = time.monotonic()
            chosen = deepcopy(branch)
            chosen["candidate"] = next(row for row in self.rows if row["candidate_id"] == branch["candidate_id"])
            attempt = dict(
                mode=mode,
                candidate_id=branch["candidate_id"],
                seed_index=branch["seed_index"],
                effort=branch["effort"],
                place_seed_index=branch["placement"].get("seed_index"),
            )
            report_progress(
                phase="branch",
                **attempt,
                offset_mm=None,
                active_arms=branch["required_arms"],
                pregrasp_goal_q56=None,
                endpoint_status="pending",
            )
            try:
                planned = prepare_branch(self, chosen, target, sim, canceled)
            except CandidatePlanningFailure as error:
                attempt.update(status="failed", stage=error.stage, reason=error.reason)
                report_progress(phase="retry", last_failure=f"{error.stage}: {failure_summary(error.reason)}")
            else:
                if canceled():
                    raise InterruptedError("Placement preparation canceled")
                self.accepted_plan = planned
                branch.update(deepcopy(planned.get("resolved_branch", {})))
                attempt.update(status="success", stage="through_settle", reason=None)
            attempt["elapsed_s"] = time.monotonic() - began
            attempts.append(attempt)
            write_json(destination / "planning_attempts.json", dict(attempts=jsonable(attempts)))
            return self.accepted_plan is not None

        selection_began = time.monotonic()
        if self.selector == "hierarchical":
            selection, batch, audit = select_live_hierarchical(
                self.robot,
                self.static,
                self.rows,
                self.config["enabled_arms"],
                self.state["full_positions_rad"],
                self.config["hierarchical_selector"],
                native_diagnostics=self.native,
                grasp_mode=self.config.get("grasp_mode", "auto"),
                endpoint_gate=gate,
                **({"branch_gate": try_branch, "canceled": canceled} if online else {}),
            )
            write_json(destination / "canonical_candidates.json", batch)
            write_json(destination / "hierarchical_selection.json", audit)
        else:
            selection = select_candidates(
                self.robot,
                self.static,
                self.rows,
                self.config["enabled_arms"],
                self.state["full_positions_rad"],
                endpoint_gate=gate,
                **({"retain_feasible": True, "canceled": canceled} if online else {}),
            )
            if online:
                selection["selected"] = None
                from ada_grasp_ctrl.robot_environment.posture import order_branches
                import numpy as np

                for branch in order_branches(
                    self.robot, selection.pop("feasible"), np.asarray(self.state["full_positions_rad"])
                ):
                    if try_branch(branch["candidate"].get("mode", branch["selected_side"] + "_full"), branch):
                        selection["selected"] = branch
                        break
                selection["status"] = "selected" if selection["selected"] else "no_motion_feasible_candidate"
        if online:
            selection["planning_attempts"] = jsonable(attempts)
            planning_s = sum(a["elapsed_s"] for a in attempts)
            selection["planning_timing_s"] = dict(
                endpoint_selection=time.monotonic() - selection_began - planning_s,
                branch_planning=planning_s,
                total=time.monotonic() - selection_began,
            )
        # Preserve original grasp reasons, distinguishing skipped and place-not-evaluated.
        selection = jsonable(selection)
        counts = dict(total=len(selection["evaluations"]), evaluated=0, grasp_feasible=0, place_feasible=0)
        by_id = {row["candidate_id"]: row for row in self.rows}
        for diagnostic in selection["evaluations"]:
            row = by_id[diagnostic["candidate_id"]]
            diagnostic.update(
                arms=row["required_arms"], mode=row.get("mode", row["provenance"].get("source_model_mode"))
            )
            attempts = diagnostic.get("attempts", [])
            evaluated = bool(attempts) or any(
                r in ("invalid_candidate", "hand_joint_limits") for r in diagnostic["reasons"]
            )
            grasp_pass = any(a.get("grasp_feasible") for a in attempts)
            place_pass = any(a.get("placement", {}).get("accepted") for a in attempts)
            diagnostic.update(
                grasp_status="passed" if grasp_pass else "rejected" if evaluated else "not_evaluated",
                place_status="passed" if place_pass else "rejected" if grasp_pass else "not_evaluated",
            )
            counts["evaluated"] += int(evaluated)
            counts["grasp_feasible"] += int(grasp_pass)
            counts["place_feasible"] += int(place_pass)
        selection.update(
            preview_only=True,
            target_revision=target["target_revision"],
            target_sha256=target["target_sha256"],
            source_sha256=self.source_hash,
            counts=counts,
            label=LABEL,
            rejection_counts=dict(
                Counter(
                    reason
                    for item in selection["evaluations"]
                    for attempt in item.get("attempts", [])
                    for reason in attempt.get("reasons", [])
                )
            ),
        )
        write_json(destination / "placement_selection_report.json", selection)
        chosen = selection["selected"]
        if chosen is None:
            return None
        place = chosen["placement"]
        result = dict(
            schema_version=1,
            kind="simulation_placement_endpoint_preview",
            preview_only=True,
            execution_ready=False,
            hardware_ready=False,
            label=LABEL,
            frame_id="world",
            joint_unit="rad",
            target_revision=target["target_revision"],
            target_sha256=target["target_sha256"],
            source_sha256=self.source_hash,
            source_snapshot_sha256=target["source_sha256"],
            candidate_id=chosen["candidate_id"],
            arm=chosen["selected_side"],
            active_arms=chosen["required_arms"],
            mode=chosen["candidate"].get(
                "mode", chosen["candidate"]["provenance"].get("source_model_mode", "right_full")
            ),
            effort=chosen["effort"],
            counts=counts,
            full_joint_names=list(self.robot.joint_names),
            grasp_q56=place["source_held_q56"],
            place_q56=place["q56"],
            placement=place,
            grasp_feasible=True,
            target=target,
            simulation_pose_adjustment=chosen["candidate"]["provenance"].get("simulation_pose_adjustment"),
            references={
                str(path): file_hash(path)
                for path in (
                    self.root / "candidates.json",
                    self.root / "simulation_candidates.json",
                    self.root / "robot_state.json",
                    self.root / "scene.mjb",
                    self.root / "settled_state.npz",
                    destination / "placement_target.json",
                )
            },
        )
        write_json(destination / "placement_endpoint_preview.json", result)
        if online:
            from .simulation_placement import bind_plan

            if self.accepted_plan is None:
                raise RuntimeError("Accepted candidate has no cached plan")
            self.accepted_plan = bind_plan(self, self.accepted_plan, result, destination)
        return result
