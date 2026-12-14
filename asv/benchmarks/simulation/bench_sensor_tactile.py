# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Simulated tactile hold on the scene of ``example_sensor_tactile``: step time of collision, solver and maps.

The example replays recorded joint positions and runs no solver. This benchmark simulates its scene: the
Rizon 4s arm and Sharpa Wave hand, the five hydroelastic fingertip pads with their saved SDFs, the peg, the
board and the table, and the five 240x240 ``SensorTactile`` layouts. The recorded positions do not work as
drive targets, because a recording holds achieved positions, not the controller's targets: a finger that
reaches its recorded position presses with no force. So the benchmark starts from the recorded grasp at
frame 66, drives the hand's flexion joints 0.25 rad past it to squeeze the peg, holds it for 1 s, and then
plays the recorded arm motion of frames 66 to 100, which lifts the peg about 0.1 m.

Scene changes against the example, the same for every solver:

- The pads do not collide with the robot's own shapes. The example computes no collision.
- The robot's convex colliders on the fingertip elastomer bodies do not collide, so a fingertip touches
  only through its hydroelastic pad.
- The robot's other colliders (phalanges, palm, arm) do not collide with the peg, so only the pads hold it.
  A rigid collider next to a compliant pad keeps the pad from engaging and needs many more solver iterations.
- The robot's bodies do not feel gravity. SolverMuJoCo cancels it with the asset's ``mjc:gravcomp``,
  SolverSteel with ``Model.body_disable_gravity``.
- SolverSteel runs without joint friction loss, which it does not support with ``contact_compliance``.

Solvers:

- ``mujoco``: SolverMuJoCo with Newton contacts. Newton method, implicitfast, 100 iterations and 50 line-search
  iterations follow the tactile release; the elliptic cone and impratio 10 are this benchmark's choice.
- ``steel``: SolverSteel with ``contact_compliance=True``, ``friction_anchor_beta=0`` and, when the build has
  it, ``HydroelasticSDF.SpeculativeStiffness.PATCH``.

Collision buffers come from a calibration of this scene (``CollisionPipeline.buffer_usage()`` over the whole
hold and lift at 4 worlds, with a margin of 2), per world. The triangle-pair buffer is a fixed 1,000,000 by
default, whatever the world count; this scene needs about 25,000 per world, so it is always sized here.
These capacities hold at the default contact gap and are generous with ``--rigid-gap 0.005``, which cuts the
triangle pairs to about 300 per world and the collision pass about 7-fold.

Run the table from the command line (one process per row, CUDA graph capture)::

    python asv/benchmarks/simulation/bench_sensor_tactile.py --solver steel mujoco --worlds 256 1024 2048
    python asv/benchmarks/simulation/bench_sensor_tactile.py --worlds 256 1024 --rigid-gap 0.005

None of the ASV classes are in the PR gate; run them with e.g.
``uvx --with virtualenv asv run --launch-method spawn --bench bench_sensor_tactile``.
"""

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import warp as wp

wp.config.enable_backward = False
wp.config.log_level = wp.LOG_WARNING

ASSET = "flexiv_rizon4s_sharpa_wave"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
KH = 1.0e9  # pads and peg [Pa/m], as in the example
GAP = 0.001  # [m]
PEG_SDF = {"max_resolution": 64, "narrow_band_range": (-0.005, 0.005), "margin": 0.0101}
HZ = 240.0
GRASP_FRAME = 66  # recorded frame with the peg held by thumb, middle, ring and pinky
LIFT_END_FRAME = 100  # recorded frame where the lift ends
HOLD_SECONDS = 1.0
CLOSE = 0.25  # flexion bias of the hand's drive targets [rad]
TIMED_FROM_FRAME = 20  # frames of 30 Hz after the start; the grasp has settled
# Per-world capacities measured with buffer_usage() at 4 worlds over the hold and lift, margin 2.
CALIBRATED = {
    "buffer_fraction": 0.0567,
    "buffer_mult_broad": 18,
    "contact_buffer_fraction": 0.364,
    "rigid_contacts": 1167,
    "triangle_pairs": 49667,
    "steel_rows": 3264,
    "deterministic_face_contacts": 21516,
}


class TactileHoldScene:
    """The simulated hold and lift, replicated over ``world_count`` worlds."""

    def __init__(
        self,
        solver,
        world_count,
        *,
        deterministic=False,
        iterations=None,
        calibrated=True,
        sensors=True,
        graph=True,
        rigid_gap=None,
    ):
        from pxr import Usd  # noqa: PLC0415

        import newton  # noqa: PLC0415
        import newton.usd  # noqa: PLC0415
        import newton.utils  # noqa: PLC0415
        from newton.geometry import HydroelasticSDF  # noqa: PLC0415
        from newton.sensors import SensorTactile  # noqa: PLC0415

        self.newton = newton
        folder = newton.utils.download_asset(ASSET)
        with np.load(folder / "recordings" / "peg_insertion.npz") as data:
            self.rec = {key: data[key] for key in data.files}
        self.W = world_count
        self.solver_name = solver

        def load_mesh(path):
            stage = Usd.Stage.Open(str(path))  # keep the stage alive while its prim is read
            return newton.usd.get_mesh(stage.GetDefaultPrim())

        def load_pad(family):
            pads = folder / "pads"
            with np.load(pads / f"{family}_mesh.npz") as data:
                vertices, faces = data["vertices"], data["faces"]
            sdf = newton.SDF.create_from_file(pads / f"{family}.newton_sdf.npz")
            return newton.Mesh(vertices, faces.ravel(), compute_inertia=False, sdf=sdf)

        def register(b):
            newton.solvers.SolverMuJoCo.register_custom_attributes(b)
            newton.solvers.SolverSteel.register_custom_attributes(b)

        w = newton.ModelBuilder()
        if rigid_gap is not None:
            # Gap of the shapes without an authored one: the robot, the board and the table (default 0.1 m).
            w.rigid_gap = rigid_gap
        register(w)
        w.add_usd(
            str(folder / "usd_structured" / "rizon4s_sharpa_wave.usda"),
            xform=wp.transform(*self.rec["robot_xform"]),
            floating=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        robot_bodies, self.robot_coords = w.body_count, len(w.joint_q)
        hx, hy, hz = (float(v) for v in self.rec["table_half_extents"])
        static = newton.ModelBuilder.ShapeConfig(density=0.0)
        w.add_shape_box(-1, xform=wp.transform(*self.rec["table_xform"]), hx=hx, hy=hy, hz=hz, cfg=static)
        hydro = newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=KH, margin=0.0, gap=GAP, density=0.0)
        peg = load_mesh(folder / "objects" / "peg.usd")
        peg.build_sdf(**PEG_SDF)
        q0 = self.rec["joint_q"][0]
        rc = self.robot_coords
        peg_body = w.add_body(xform=wp.transform(*q0[rc : rc + 7]), label="peg")
        peg_cfg = hydro.copy()
        peg_cfg.density = 1000.0
        w.add_shape_mesh(peg_body, mesh=peg, cfg=peg_cfg, label="peg_shape")
        w.add_shape_mesh(
            -1,
            xform=wp.transform(*q0[rc + 7 : rc + 14]),
            mesh=load_mesh(folder / "objects" / "board.usd"),
            cfg=static,
            label="board",
        )
        pads = {family: load_pad(family) for family in ("thumb", "4f")}
        for digit in DIGITS:
            (body,) = [i for i, label in enumerate(w.body_label) if label.endswith(f"right_{digit}_elastomer")]
            w.add_shape_mesh(body, mesh=pads["thumb" if digit == "thumb" else "4f"], cfg=hydro, label=f"{digit}_pad")
        for i in range(robot_bodies):
            w.body_disable_gravity[i] = True
        elastomer = {i for i, label in enumerate(w.body_label) if label.endswith("_elastomer")}
        pad_ids = [i for i, label in enumerate(w.shape_label) if label.endswith("_pad")]
        for s, body in enumerate(w.shape_body):
            if body in elastomer and s not in pad_ids:
                w.shape_flags[s] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        pairs = w.shape_collision_filter_pairs
        for p in pad_ids:
            for s, body in enumerate(w.shape_body):
                if 0 <= body < robot_bodies and s != p:
                    pairs.append((min(p, s), max(p, s)))
        # Only the pads touch the peg. A rigid collider next to a compliant pad takes the load first and
        # slows the solve; the thumb's distal-phalanx collider stands about 0.4 mm proud of its pad.
        (peg_shape,) = [i for i, label in enumerate(w.shape_label) if label == "peg_shape"]
        for s, body in enumerate(w.shape_body):
            if 0 <= body < robot_bodies and s not in pad_ids:
                pairs.append((min(peg_shape, s), max(peg_shape, s)))

        b = newton.ModelBuilder()
        register(b)
        b.replicate(w, world_count)
        model = b.finalize()
        self.model = model
        if solver == "steel":
            model.joint_friction.zero_()
        labels = model.shape_label
        pad_shapes = {d: [i for i, s in enumerate(labels) if s.endswith(f"{d}_pad")] for d in DIGITS}
        peg_shapes = [i for i, s in enumerate(labels) if s.endswith("peg_shape")]
        self.peg_bodies = model.shape_body.numpy()[peg_shapes]

        config = {}
        if solver == "steel" and hasattr(HydroelasticSDF, "SpeculativeStiffness"):
            config["speculative_stiffness"] = HydroelasticSDF.SpeculativeStiffness.PATCH
        pipeline_kw = {"max_triangle_pairs": CALIBRATED["triangle_pairs"] * world_count}
        if calibrated:
            for key in ("buffer_fraction", "buffer_mult_broad", "contact_buffer_fraction"):
                config[key] = CALIBRATED[key]
            pipeline_kw["rigid_contact_max"] = CALIBRATED["rigid_contacts"] * world_count
        if deterministic:
            pipeline_kw["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
            if "deterministic_face_contacts" in HydroelasticSDF.Config.__dataclass_fields__:
                config["deterministic_face_contacts"] = min(
                    CALIBRATED["deterministic_face_contacts"] * world_count, (1 << 24) - 1
                )
        self.pipeline = newton.CollisionPipeline(
            model, sdf_hydroelastic_config=HydroelasticSDF.Config(**config), **pipeline_kw
        )
        self.contacts = self.pipeline.contacts()
        if solver == "mujoco":
            ncon = CALIBRATED["rigid_contacts"]
            self.solver = newton.solvers.SolverMuJoCo(
                model,
                use_mujoco_contacts=False,
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                iterations=100,
                ls_iterations=50,
                impratio=10.0,
                disable_sensors=True,
                nconmax=ncon,
                njmax=6 * ncon,
            )
        else:
            kw = {"iterations": iterations} if iterations else {}
            if deterministic:
                kw["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
            self.solver = newton.solvers.SolverSteel(
                model,
                contact_compliance=True,
                friction_anchor_beta=0.0,
                enable_restitution=False,
                articulation_constraint_max=CALIBRATED["steel_rows"],
                free_body_constraint_max=2048,
                **kw,
            )
        self.sensors = []
        if sensors:
            with np.load(folder / "pads" / "taxel_layouts.npz") as data:
                layouts = {key: data[key] for key in data.files}
            for family, digits in (("thumb", DIGITS[:1]), ("finger", DIGITS[1:])):
                shapes = [pad_shapes[d][i] for i in range(world_count) for d in digits]
                self.sensors.append(
                    SensorTactile(
                        model,
                        self.pipeline,
                        shapes,
                        layouts[f"{family}_points"],
                        layouts[f"{family}_normals"],
                        counterpart_shapes=peg_shapes,
                        reference_search=0.002,
                    )
                )
        self.taxels = sum(s.sensor_count * s.taxel_count for s in self.sensors)
        self.state_0, self.state_1, self.control = model.state(), model.state(), model.control()
        per_world = model.joint_coord_count // world_count
        q = np.tile(self.rec["joint_q"][GRASP_FRAME][:per_world], world_count).astype(np.float32)
        for state in (self.state_0, self.state_1):
            state.joint_q.assign(q)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        self.target = self.control.joint_target_q.numpy().copy()
        self.flex = np.zeros(self.robot_coords, np.float32)
        self.hand = np.zeros(self.robot_coords, bool)
        starts = model.joint_q_start.numpy()
        for j, label in enumerate(model.joint_label[: model.joint_count // world_count]):
            name = label.split("/")[-1]
            if name.startswith("right_") and starts[j] < self.robot_coords:
                self.hand[starts[j]] = True
                if any(k in name for k in ("_FE", "PIP", "DIP", "_IP")):
                    self.flex[starts[j]] = 1.0
        self.dt = 1.0 / HZ
        self.steps = 0
        self.graphs = None
        self.graph = graph

    def set_targets(self):
        """Hand: the grasp frame plus the flexion bias. Arm: the recorded lift after the hold."""
        t = self.steps * self.dt
        rec = self.rec["joint_q"]
        f = min(GRASP_FRAME + max(0.0, t - HOLD_SECONDS) / float(self.rec["dt"]), float(LIFT_END_FRAME))
        i = min(int(f), len(rec) - 2)
        a = f - i
        arm = (1 - a) * rec[i][: self.robot_coords] + a * rec[i + 1][: self.robot_coords]
        q = np.where(self.hand, rec[GRASP_FRAME][: self.robot_coords] + CLOSE * self.flex, arm)
        per_world = self.target.reshape(self.W, -1)
        per_world[:, : self.robot_coords] = q
        self.control.joint_target_q.assign(self.target)

    def stages(self, a, b):
        return [
            lambda: self.pipeline.collide(a, self.contacts),
            lambda: self.solver.step(a, b, self.control, self.contacts, self.dt),
            lambda: [sensor.update(b) for sensor in self.sensors],
        ]

    def advance(self, steps):
        """Run ``steps`` eager steps of the hold and lift, updating the drive targets every step."""
        for _ in range(steps):
            self.set_targets()
            for stage in self.stages(self.state_0, self.state_1):
                stage()
            self.state_0, self.state_1 = self.state_1, self.state_0
            self.steps += 1

    def capture(self):
        """Capture each stage of two steps (state 0 -> 1 -> 0) as its own graph; targets stay fixed."""
        self.set_targets()
        self.graphs = []
        for a, b in ((self.state_0, self.state_1), (self.state_1, self.state_0)):
            row = []
            for stage in self.stages(a, b):
                with wp.ScopedCapture() as capture:
                    stage()
                row.append(capture.graph)
            self.graphs.append(row)

    def timed_steps(self, count):
        """Median milliseconds of collide, solver and sensors over ``count`` steps, from CUDA events."""
        if self.graph and self.graphs is None:
            self.capture()
        runs = (
            [[(lambda g=g: wp.capture_launch(g)) for g in row] for row in self.graphs]
            if self.graph
            else [self.stages(self.state_0, self.state_1), self.stages(self.state_1, self.state_0)]
        )
        for k in range(4):
            for stage in runs[k % 2]:
                stage()
        wp.synchronize()
        events = [[wp.Event(enable_timing=True) for _ in range(4)] for _ in range(count)]
        for k in range(count):
            wp.record_event(events[k][0])
            for j, stage in enumerate(runs[k % 2]):
                stage()
                wp.record_event(events[k][j + 1])
        wp.synchronize()
        ms = np.array([[wp.get_event_elapsed_time(e[j], e[j + 1]) for j in range(3)] for e in events])
        return np.median(ms, axis=0)

    def peg_lift(self):
        """Height of each world's peg above its grasp-frame height [m]."""
        rc = self.robot_coords
        start = float(self.rec["joint_q"][GRASP_FRAME][rc + 2])
        return self.state_0.body_q.numpy()[self.peg_bodies, 2] - start


def run_row(
    solver,
    world_count,
    *,
    deterministic=False,
    iterations=None,
    calibrated=True,
    sensors=True,
    graph=True,
    steps=60,
    rigid_gap=None,
):
    """Build, play to the timed window, time ``steps`` steps; return one row of the table."""
    device = wp.get_device("cuda:0")
    t0 = time.perf_counter()
    scene = TactileHoldScene(
        solver,
        world_count,
        deterministic=deterministic,
        iterations=iterations,
        calibrated=calibrated,
        sensors=sensors,
        graph=graph,
        rigid_gap=rigid_gap,
    )
    build_s = time.perf_counter() - t0
    scene.advance(TIMED_FROM_FRAME * int(round(float(scene.rec["dt"]) * HZ)))
    ms = scene.timed_steps(steps)
    return {
        "solver": solver,
        "worlds": world_count,
        "deterministic": deterministic,
        "iterations": iterations or "default",
        "sizing": "calibrated" if calibrated else "default",
        "rigid_gap": rigid_gap if rigid_gap is not None else "default",
        "graph": graph,
        "taxels": scene.taxels,
        "ms_collide": round(float(ms[0]), 3),
        "ms_solver": round(float(ms[1]), 3),
        "ms_sensors": round(float(ms[2]), 3),
        "ms_step": round(float(ms.sum()), 3),
        "memory_MB": round(wp.get_mempool_used_mem_high(device) / 2**20),
        "finite": bool(np.isfinite(scene.state_0.body_q.numpy()).all()),
        "build_s": round(build_s, 1),
    }


def _require_cuda():
    from asv_runner.benchmarks.mark import SkipNotImplemented  # noqa: PLC0415

    if wp.get_cuda_device_count() == 0:
        raise SkipNotImplemented


class TactileHold:
    """One captured step (collision, solver and the five 240x240 maps) of the simulated hold, 64 worlds."""

    params = (["mujoco", "steel"],)
    param_names = ["solver"]
    number = 10
    repeat = 3
    timeout = 1200

    def setup(self, solver):
        _require_cuda()
        self.scene = TactileHoldScene(solver, 64)
        self.scene.advance(TIMED_FROM_FRAME * 8)
        self.scene.capture()
        wp.synchronize()

    def time_step(self, solver):
        for graph in self.scene.graphs[0]:
            wp.capture_launch(graph)
        wp.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--solver", nargs="+", default=["mujoco", "steel"], choices=["mujoco", "steel"])
    parser.add_argument("--worlds", nargs="+", type=int, default=[256, 1024, 2048])
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--iterations", type=int, default=None, help="SolverSteel iterations (default: its own)")
    parser.add_argument("--sizing", choices=["calibrated", "default"], default="calibrated")
    parser.add_argument("--no-sensors", action="store_true")
    parser.add_argument("--eager", action="store_true", help="Time eager launches instead of CUDA graphs")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument(
        "--rigid-gap", type=float, default=None, help="Contact gap of the shapes without one [m] (default 0.1)"
    )
    parser.add_argument("--row", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    options = {
        "deterministic": args.deterministic,
        "iterations": args.iterations,
        "calibrated": args.sizing == "calibrated",
        "sensors": not args.no_sensors,
        "graph": not args.eager,
        "steps": args.steps,
        "rigid_gap": args.rigid_gap,
    }
    if args.row:
        print(json.dumps(run_row(args.solver[0], args.worlds[0], **options)), flush=True)
        return
    # One process per row, so an out-of-memory row does not end the table and memory peaks stay per row.
    header = f"{'solver':8s}{'worlds':>8s}{'collide':>10s}{'solver':>10s}{'sensors':>10s}{'step':>10s}{'memory':>10s}"
    print(header + "   [ms per step; MB]")
    passthrough = []
    for flag, value in (
        ("--iterations", args.iterations),
        ("--sizing", args.sizing),
        ("--steps", args.steps),
        ("--rigid-gap", args.rigid_gap),
    ):
        if value is not None:
            passthrough += [flag, str(value)]
    for flag, on in (
        ("--deterministic", args.deterministic),
        ("--no-sensors", args.no_sensors),
        ("--eager", args.eager),
    ):
        if on:
            passthrough.append(flag)
    for solver in args.solver:
        for worlds in args.worlds:
            cmd = [sys.executable, __file__, "--row", "--solver", solver, "--worlds", str(worlds), *passthrough]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            rows = [line for line in result.stdout.splitlines() if line.startswith("{")]
            if not rows:
                reason = "out of memory" if "allocate" in result.stderr else result.stderr.strip().splitlines()[-1:]
                print(f"{solver:8s}{worlds:8d}   failed: {reason}")
                continue
            r = json.loads(rows[-1])
            print(
                f"{solver:8s}{worlds:8d}{r['ms_collide']:10.2f}{r['ms_solver']:10.2f}{r['ms_sensors']:10.2f}"
                f"{r['ms_step']:10.2f}{r['memory_MB']:10d}"
            )


if __name__ == "__main__":
    main()
