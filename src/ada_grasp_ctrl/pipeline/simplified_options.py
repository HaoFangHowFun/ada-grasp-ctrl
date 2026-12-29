"""Shared simulation and replay options for single-hand simplified placement."""

import argparse


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mpc-mode", choices=("load_adaptive", "coorgrasp"), help="Simplified MPC policy (default load_adaptive)"
    )
    parser.add_argument(
        "--squeeze-strategy", choices=("A", "B", "C"), help="Adaptive simulation: legacy, wait or digit search"
    )
    parser.add_argument(
        "--adaptive-profile", choices=("legacy", "WR-REF-NATIVE"), help="Single-arm simulated grasp through Hold only"
    )
    parser.add_argument(
        "--lift-posture-group",
        choices=("A", "E"),
        help="Simulated WR-REF-NATIVE Lift: E (default) tracks measured posture, A tracks masked commands",
    )
    parser.add_argument("--me231a", action="store_true", help="Vertical 100 mm lift, 2 s hold and supported descent")
    parser.add_argument("--v3", action="store_true", help="ME231A adaptive release grip tracking")
    parser.add_argument("--grip-weight", type=float, default=0.002, help="Predicted grip tracking weight in Release 1")
    parser.add_argument(
        "--finger-end-factor", type=float, default=0.1, help="Release end finger posture cost multiplier"
    )
    parser.add_argument("--mass-kg", type=float, help="ME231A object mass in simulation only")
    parser.add_argument("--tilt", action="store_true", help="Track 5 degrees during ME231A descent")
    parser.add_argument("--lock-rp", action="store_true", help="Lock roll/pitch during unloading")


def configure(config: dict, args: argparse.Namespace, environment: str) -> None:
    """Keep simulation policy settings out of hardware packets."""
    if getattr(args, "grasp_only", False):
        if environment != "simulation" or args.arms not in ("auto", "right") or args.grasp_model != "right_full":
            raise ValueError("--grasp-only requires simulation with the right_full model and right arm")
        if args.placement_aware:
            raise ValueError("--grasp-only ends at Hold and cannot be combined with --placement-aware")
        args.arms = "right"
        args.simplified = args.me231a = args.mpc = True
        config["grasp_only"] = True
    elif getattr(args, "closing_speed", None) is not None:
        raise ValueError("--closing-speed requires --grasp-only")
    strategy = getattr(args, "squeeze_strategy", None)
    if strategy is not None:
        if not (
            environment == "simulation"
            and args.simplified
            and (args.mpc or args.mpc_mode)
            and (args.mpc_mode or config.get("mpc", {}).get("mode", "load_adaptive")) == "load_adaptive"
        ):
            raise ValueError("--squeeze-strategy requires simulated simplified load_adaptive MPC")
        config.setdefault("mpc", {})["squeeze_strategy"] = strategy
    if args.v3 and not (args.simplified and args.me231a and environment == "simulation"):
        raise ValueError("--v3 requires simulated --simplified --me231a")
    if args.v3:
        if not args.grip_weight > 0 or not 0 < args.finger_end_factor <= 1:
            raise ValueError("Use a positive grip weight and a finger factor in (0,1]")
        config["me231a_v3"] = True
        config.setdefault("load_feedback", {}).update(
            grip_weight=args.grip_weight, finger_end_factor=args.finger_end_factor
        )
    if (args.mpc_mode or args.me231a or args.mass_kg is not None or args.tilt or args.lock_rp) and not args.simplified:
        raise ValueError("Experiment options require --simplified")
    if args.mpc and environment != "simulation":
        raise ValueError("--mpc requires simulation")
    if args.mpc:
        config.setdefault("mpc", {})["enabled"] = True
    if not args.simplified:
        return
    config["simplified"] = True
    config["environment"] = environment
    if config.get("simulation", {}).get("placement_planner"):
        raise ValueError("--simplified requires default placement planning")
    if environment != "simulation":
        if (
            config.get("mpc", {}).get("enabled")
            or args.me231a
            or args.mpc_mode
            or args.lock_rp
            or args.tilt
            or args.mass_kg is not None
        ):
            raise ValueError("Simplified MPC and ME231A require simulation")
        return
    mpc = config.setdefault("mpc", {})
    if getattr(args, "adaptive_profile", None):
        mpc["adaptive_profile"] = args.adaptive_profile
    if getattr(args, "lift_posture_group", None):
        mpc["lift_posture_group"] = args.lift_posture_group
    if args.mpc_mode:
        mpc["enabled"] = True
        mpc["mode"] = args.mpc_mode
    if args.lock_rp:
        mpc["lock_rp"] = True
    if args.me231a or config.get("me231a"):
        config["me231a"] = True
        if args.mass_kg is not None:
            config["mass_kg"] = args.mass_kg
        if args.tilt:
            config["tilt"] = True
    elif args.mass_kg is not None or args.tilt:
        raise ValueError("--mass-kg and --tilt require --me231a")
    if getattr(args, "grasp_only", False):
        from .mpc_episode import settings

        if args.closing_speed is not None:
            mpc["closing_speed"] = args.closing_speed
        plan = dict(workflow="me231a_grasp", environment=environment, active_arms=["right"])
        resolved = settings(config, plan=plan)
        if "closing_speed" not in resolved:
            raise ValueError("--grasp-only uses the native load-adaptive controller")
        simulation = config.setdefault("simulation", {})
        simulation.setdefault("right_palm_hulls", "simulation/right_palm.npz")
        simulation.update(
            reference_hz=50,
            stage_completion="timed",
            squeeze_extrapolate_ratio=resolved["squeeze_reference_ratio"],
            physical_friction=resolved["physical_friction"],
        )
        mpc.update(closing_speed=resolved["closing_speed"], lift_posture_group=resolved["lift_posture_group"])
