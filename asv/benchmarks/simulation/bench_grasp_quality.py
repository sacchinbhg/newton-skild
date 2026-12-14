# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Grasp quality of SolverSteel and SolverMuJoCo on two robot hands: hold, lift, twist and pull to slip.

Each run grasps one object with one hand in ``--worlds`` worlds, with the object's start pose perturbed by up
to 1 mm and 1 degree per world, so every number has a spread. The timeline, at ``--hz`` (240 by default):

1. Settle (1 s): the hand squeezes the object.
2. Lift: the hand lifts the object about 0.1 m.
3. Hold (2 s): the hand holds the object still in the air.
4. Ramp (2 s): a load on the object grows linearly to 1.5 times its Coulomb bound, measured per world at the
   start of the ramp from the solver's own contact forces:

   - ``twist``: a torque about the grasp axis, until the object has turned 2 degrees against its pads. The bound
     is ``min_c sum_i mu N_i |r_i - c|`` over the pad contacts, with ``r_i`` projected on the plane normal
     to the axis: the largest pure couple that Coulomb friction at those contacts can hold.
   - ``pull``: a force along the fingers (straight down, with gravity), until the object has slipped 1 mm
     against its pads. The bound is ``mu sum_i N_i``; the load counts the object's weight.

   Slip against the pads is the load-weighted mean, over the pads loaded at the start of the ramp, of the
   motion of the pad's load centroid fixed in the object against the same point fixed in the pad. The table
   also gives the load at which the object moves as much in the palm frame ("hand"), which includes the
   fingers' compliance.

Reported per run (median and range over worlds):

- (a) hold: the object's motion in the palm frame over the 2 s hold [mm, deg], and its slip against the pads.
- (b) lift: the object's motion in the palm frame from the start to the end of the lift, and the lift height.
- (c) twist: the torque that turns the object 2 degrees, divided by the bound, and the bound [mN m].
- (d) pull: the load that slips the object 1 mm, divided by the bound, and the bound [N].
- (e) per pad: the mean solver normal force over the hold, its coefficient of variation over 60 Hz samples,
  and the fraction of samples under 0.1 N.
- (f) per pad: the pressure field's normal force (the hydroelastic faces) divided by the solver's normal
  force on that pad, over the hold samples where the solver carries more than 0.2 N.

Hands:

- ``sharpa``: the simulated hold and lift of :mod:`bench_sensor_tactile` (the Rizon 4s arm and Sharpa Wave
  hand at the recorded grasp, the flexion drives 0.25 rad past it, then the recorded lift). Objects keep the
  peg's pose: ``peg`` (the mesh), ``box`` (a box of the peg's size), ``cylinder`` (radius 26.4 mm, the peg's
  half width, along the peg's long axis). The grasp axis runs from the middle and ring pads to the thumb pad.
  The robot's own colliders (phalanges, palm) touch the object too; ``--object-contacts pads`` leaves only
  the pads, and ``--object-contacts pad_links`` filters only the colliders of the links that carry a pad. In this grasp the thumb's distal phalanx collider stands about 0.4 mm proud of the thumb
  pad's surface and takes most of the thumb's load.
- ``panda``: two Panda fingers with the dome pads, drives and contact settings of
  ``example_robot_panda_hydro``, on a palm with a lift joint; no arm. Objects: ``peg``, ``box`` (the peg's
  size) and ``cylinder`` (radius 9.9 mm, the peg's half thickness), all held across their thin side. The
  grasp axis is the fingers' closing axis.

Every object weighs 0.157 kg (the peg). The robot bodies do not feel gravity (SolverMuJoCo: ``mjc:gravcomp``;
SolverSteel: ``Model.body_disable_gravity``). Shapes without an authored gap use 5 mm.

Solvers:

- ``mujoco``: SolverMuJoCo with Newton contacts, the settings of :mod:`bench_sensor_tactile` (Newton method,
  implicitfast, 100 iterations, 50 line-search iterations, elliptic cone, impratio 10), with the asset's
  joint friction loss.
- ``steel``: SolverSteel with ``contact_compliance=True``, ``friction_anchor_beta=0`` and
  ``HydroelasticSDF.SpeculativeStiffness.PATCH``, and ``enable_joint_limits=True`` (SolverMuJoCo enforces
  the limits too). It has no joint friction loss: SolverSteel rejects ``enable_joint_friction`` with
  ``contact_compliance``.
- ``steel_torsion``: ``steel`` with contact torsion on the object (``SLIDING_TORSIONAL``, minimum patch
  radius 0.1 mm). A build whose contact torsion refuses mesh shapes reports the refusal for the peg.

Print the table (one process per row; rows are appended to ``--out`` as JSON lines)::

    python asv/benchmarks/simulation/bench_grasp_quality.py --out grasp.jsonl
    python asv/benchmarks/simulation/bench_grasp_quality.py --hand panda --object box --solver steel --hz 4000
    python asv/benchmarks/simulation/bench_grasp_quality.py --hand sharpa --object-contacts pads --tag pads
    python asv/benchmarks/simulation/bench_grasp_quality.py --table grasp.jsonl

A 4 kHz run (``--hz 4000``) of each solver is the converged reference. Each row takes 2-25 s at 240 Hz and
1.5-6 min at 4 kHz on one RTX 4090 (CUDA graphs). The ASV class tracks the hold slip of one small case; it is
not in the PR gate.
"""

import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np
import warp as wp

wp.config.enable_backward = False
wp.config.log_level = wp.LOG_WARNING

try:
    from . import bench_sensor_tactile as tactile
except ImportError:
    import bench_sensor_tactile as tactile

HANDS = ("sharpa", "panda")
OBJECTS = ("peg", "box", "cylinder")
SOLVERS = ("mujoco", "steel", "steel_torsion")
TESTS = ("twist", "pull")
OBJECT_MASS = 0.157  # the Sharpa peg at 1000 kg/m^3 [kg]
PEG_HALF = (0.0264, 0.0099, 0.075)  # half extents of the Sharpa peg [m]
SETTLE_S = 1.0
HOLD_S = 2.0
RAMP_S = 2.0
RAMP_OVER_BOUND = 1.5
TWIST_SLIP_DEG = 2.0
PULL_SLIP_M = 0.001
LOADED_N = 0.2  # a pad carries load above this normal force [N]
OFF_N = 0.1  # a pad counts as off contact below this normal force [N]
SAMPLE_HZ = 60.0
CHECK_HZ = 240.0
JITTER_M = 0.001
JITTER_DEG = 1.0
GRAVITY = 9.81

# Panda gripper: pads, drives and contact settings of example_robot_panda_hydro.
PANDA_KH = 1.0e11
PANDA_GAP = 0.01
PANDA_PAD_APEX = 0.020  # height of the pad's dome apex in the pad frame [m]
PANDA_SQUEEZE = 0.0198  # finger drive target past contact [m]
PANDA_FINGER = {"ke": 400.0, "kd": 20.0, "effort": 10.0, "armature": 0.5}
PANDA_LIFT = {"ke": 2000.0, "kd": 100.0, "effort": 100.0, "armature": 0.1}
PANDA_LIFT_M = 0.1
PANDA_LIFT_S = 1.0
PANDA_Z0 = 0.3


def _quat_rotate(q, v):
    """Rotate vectors ``v`` by quaternions ``q`` (x, y, z, w), broadcast over leading axes."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_conj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def _quat_mul(a, b):
    av, aw = a[..., :3], a[..., 3:4]
    bv, bw = b[..., :3], b[..., 3:4]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, -1, keepdims=True)], -1)


def _in_frame(frame, pose):
    """Position [m] and quaternion of ``pose`` in ``frame`` (both arrays of 7-vectors)."""
    inv = _quat_conj(frame[..., 3:])
    return _quat_rotate(inv, pose[..., :3] - frame[..., :3]), _quat_mul(inv, pose[..., 3:])


def _angle_deg(qa, qb):
    """Rotation angle between quaternions [deg]."""
    d = np.abs(np.sum(qa * qb, -1))
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def _mesh_volume(mesh):
    """Enclosed volume of a closed triangle mesh [m^3]."""
    v = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.indices).reshape(-1, 3)]
    return abs(float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()) / 6.0)


def _coulomb_twist_bound(points, forces, axis, mu):
    """Largest pure couple about ``axis`` that Coulomb friction holds at contacts ``points`` with normal ``forces``.

    The rotation centre minimizes ``sum mu N_i |r_i - c|`` in the plane normal to ``axis`` (Weiszfeld).
    """
    if len(points) == 0 or forces.sum() <= 0.0:
        return 0.0
    r = points - np.outer(points @ axis, axis)
    c = (forces[:, None] * r).sum(0) / forces.sum()
    for _ in range(50):
        d = np.maximum(np.linalg.norm(r - c, axis=1), 1.0e-7)
        w = forces / d
        c = (w[:, None] * r).sum(0) / w.sum()
    return float(mu * (forces * np.linalg.norm(r - c, axis=1)).sum())


class GraspRun:
    """One hand, object and solver, replicated over ``worlds`` worlds with jittered object poses."""

    def __init__(
        self,
        hand,
        obj,
        solver,
        test,
        *,
        worlds=16,
        hz=240.0,
        substeps=1,
        seed=0,
        steel_kw=None,
        speculative=None,
        joint_friction=None,
        drive_scale=1.0,
        object_contacts="all",
        rigid_gap=0.005,
        graph=True,
    ):
        import newton  # noqa: PLC0415
        from newton.geometry import HydroelasticSDF  # noqa: PLC0415

        self.newton = newton
        self.hand, self.obj, self.solver_name, self.test = hand, obj, solver, test
        self.W, self.hz, self.substeps = worlds, float(hz), int(substeps)
        self.rng = np.random.default_rng(seed)
        torsion = solver == "steel_torsion"
        w = newton.ModelBuilder()
        w.rigid_gap = rigid_gap
        newton.solvers.SolverMuJoCo.register_custom_attributes(w)
        newton.solvers.SolverSteel.register_custom_attributes(w)
        if hand == "sharpa":
            self._build_sharpa(w, obj, torsion, object_contacts)
        else:
            self._build_panda(w, obj, torsion)
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        newton.solvers.SolverSteel.register_custom_attributes(b)
        b.replicate(w, worlds)
        model = b.finalize()
        self.model = model
        if joint_friction is None:
            joint_friction = solver == "mujoco"
        self.joint_friction = bool(joint_friction)
        if not self.joint_friction:
            model.joint_friction.zero_()
        self._scale_hand_drives(drive_scale)
        self.drive_scale = drive_scale

        labels = model.shape_label
        self.pad_shapes = np.array(
            [[i for i, s in enumerate(labels) if s.endswith(f"{pad}_pad")] for pad in self.pads]
        )  # pads x worlds
        self.obj_shapes = np.array([i for i, s in enumerate(labels) if s.endswith("object_shape")])
        shape_body = model.shape_body.numpy()
        self.pad_bodies = shape_body[self.pad_shapes]
        self.obj_bodies = shape_body[self.obj_shapes]
        self.palm_bodies = np.array([i for i, s in enumerate(model.body_label) if s.endswith(self.palm_label)])
        self.shape_pad = np.full(model.shape_count, -1, np.int32)
        for p in range(len(self.pads)):
            self.shape_pad[self.pad_shapes[p]] = p
        self.shape_obj = np.zeros(model.shape_count, bool)
        self.shape_obj[self.obj_shapes] = True
        self.shape_world = model.shape_world.numpy()
        mus = model.shape_material_mu.numpy()
        self.mu = float(max(mus[self.obj_shapes[0]], mus[self.pad_shapes[0, 0]]))
        self.mass = float(model.body_mass.numpy()[self.obj_bodies[0]])

        if speculative is None:
            speculative = "patch" if solver.startswith("steel") else "constant"
        self.speculative = speculative
        config = {"output_pressure_faces": True}
        if speculative == "patch":
            config["speculative_stiffness"] = HydroelasticSDF.SpeculativeStiffness.PATCH
        pipeline_kw = dict(self.pipeline_kw)
        if hand == "sharpa":
            for key in ("buffer_fraction", "buffer_mult_broad", "contact_buffer_fraction"):
                config[key] = tactile.CALIBRATED[key]
            pipeline_kw["rigid_contact_max"] = tactile.CALIBRATED["rigid_contacts"] * worlds
            pipeline_kw["max_triangle_pairs"] = tactile.CALIBRATED["triangle_pairs"] * worlds
        self.pipeline = newton.CollisionPipeline(
            model, sdf_hydroelastic_config=HydroelasticSDF.Config(**config), **pipeline_kw
        )
        self.contacts = self.pipeline.contacts()
        self.steel_kw = dict(steel_kw or {})
        if solver == "mujoco":
            ncon = self.contacts_per_world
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
            kw = {
                "contact_compliance": True,
                "friction_anchor_beta": 0.0,
                "enable_restitution": False,
                "articulation_constraint_max": self.steel_rows,
                "free_body_constraint_max": 2048,
                "enable_joint_limits": True,  # SolverMuJoCo enforces them too
            }
            if torsion:
                kw["contact_torsion_device"] = True
            if self.joint_friction:
                kw["enable_joint_friction"] = True
            kw.update(self.steel_kw)
            self.solver = newton.solvers.SolverSteel(model, **kw)
        self.obs = self.solver.observables(
            kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=self.contacts
        )
        self.state_0, self.state_1, self.control = model.state(), model.state(), model.control()
        q = np.tile(self.q0, worlds).astype(np.float32)
        per_world = len(self.q0)
        for wi in range(worlds):
            o = wi * per_world + self.obj_coord
            q[o : o + 3] += self.rng.uniform(-JITTER_M, JITTER_M, 3)
            yaw = np.radians(self.rng.uniform(-JITTER_DEG, JITTER_DEG))
            dq = np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
            q[o + 3 : o + 7] = _quat_mul(dq, q[o + 3 : o + 7].astype(np.float64))
        for state in (self.state_0, self.state_1):
            state.joint_q.assign(q)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        self.target = self.control.joint_target_q.numpy().copy()
        self.body_f = np.zeros((model.body_count, 6), np.float32)
        self.dt = 1.0 / (self.hz * self.substeps)
        self.steps = 0
        self.loading = False
        self.graph = graph
        self.graphs = None

    # Scenes ----------------------------------------------------------------------------------------------------

    def _object_cfg(self, base, obj, torsion, peg_mesh=None):
        """Shape config and custom attributes of the object."""
        from dataclasses import replace  # noqa: PLC0415

        newton = self.newton
        cfg = replace(base, is_hydroelastic=True)
        if obj != "peg":  # the peg mesh carries its own SDF
            cfg = replace(cfg, sdf_max_resolution=64, sdf_narrow_band_range=(-0.005, 0.005))
        hx, hy, hz = PEG_HALF
        volume = {
            "peg": _mesh_volume(peg_mesh) if peg_mesh is not None else 0.0,
            "box": 8.0 * hx * hy * hz,
            "cylinder": math.pi * self.cylinder_radius**2 * 2.0 * hz,
        }[obj]
        cfg.density = OBJECT_MASS / volume
        attributes = None
        if torsion:
            cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL
            attributes = {"steel:min_torsional_patch_radius": 1.0e-4}
        return cfg, attributes

    def _add_object(self, w, body, obj, cfg, attributes, peg_mesh):
        hx, hy, hz = PEG_HALF
        if obj == "peg":
            w.add_shape_mesh(body, mesh=peg_mesh, cfg=cfg, label="object_shape", custom_attributes=attributes)
        elif obj == "box":
            w.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=cfg, label="object_shape", custom_attributes=attributes)
        else:
            w.add_shape_cylinder(
                body,
                radius=self.cylinder_radius,
                half_height=hz,
                cfg=cfg,
                label="object_shape",
                custom_attributes=attributes,
            )

    def _load_peg(self, folder):
        from pxr import Usd  # noqa: PLC0415

        import newton.usd  # noqa: PLC0415

        stage = Usd.Stage.Open(str(folder / "objects" / "peg.usd"))
        peg = newton.usd.get_mesh(stage.GetDefaultPrim())
        peg.build_sdf(**tactile.PEG_SDF)
        return peg

    def _build_sharpa(self, w, obj, torsion, object_contacts="all"):
        from pxr import Usd  # noqa: PLC0415

        import newton.usd  # noqa: PLC0415
        import newton.utils  # noqa: PLC0415

        newton = self.newton
        folder = newton.utils.download_asset(tactile.ASSET)
        with np.load(folder / "recordings" / "peg_insertion.npz") as data:
            self.rec = {key: data[key] for key in data.files}
        self.pads = tactile.DIGITS
        self.palm_label = "right_hand_wrist"
        self.cylinder_radius = PEG_HALF[0]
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
        hydro = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True, kh=tactile.KH, margin=0.0, gap=tactile.GAP, density=0.0
        )
        q0 = self.rec["joint_q"][tactile.GRASP_FRAME]
        rc = self.robot_coords
        body = w.add_body(xform=wp.transform(*q0[rc : rc + 7]), label="object")
        peg = self._load_peg(folder) if obj == "peg" else None
        cfg, attributes = self._object_cfg(hydro, obj, torsion, peg)
        self._add_object(w, body, obj, cfg, attributes, peg)

        def load_mesh(path):
            stage = Usd.Stage.Open(str(path))
            return newton.usd.get_mesh(stage.GetDefaultPrim())

        w.add_shape_mesh(
            -1, xform=wp.transform(*q0[rc + 7 : rc + 14]), mesh=load_mesh(folder / "objects" / "board.usd"), cfg=static
        )

        def load_pad(family):
            with np.load(folder / "pads" / f"{family}_mesh.npz") as data:
                vertices, faces = data["vertices"], data["faces"]
            sdf = newton.SDF.create_from_file(folder / "pads" / f"{family}.newton_sdf.npz")
            return newton.Mesh(vertices, faces.ravel(), compute_inertia=False, sdf=sdf)

        pads = {family: load_pad(family) for family in ("thumb", "4f")}
        for digit in tactile.DIGITS:
            (pad_body,) = [i for i, label in enumerate(w.body_label) if label.endswith(f"right_{digit}_elastomer")]
            w.add_shape_mesh(
                pad_body, mesh=pads["thumb" if digit == "thumb" else "4f"], cfg=hydro, label=f"{digit}_pad"
            )
        for i in range(robot_bodies):
            w.body_disable_gravity[i] = True
        elastomer = {i for i, label in enumerate(w.body_label) if label.endswith("_elastomer")}
        pad_ids = [i for i, label in enumerate(w.shape_label) if label.endswith("_pad")]
        for s, shape_body in enumerate(w.shape_body):
            if shape_body in elastomer and s not in pad_ids:
                w.shape_flags[s] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        pairs = w.shape_collision_filter_pairs
        for p in pad_ids:
            for s, shape_body in enumerate(w.shape_body):
                if 0 <= shape_body < robot_bodies and s != p:
                    pairs.append((min(p, s), max(p, s)))
        if object_contacts != "all":
            (obj_shape,) = [i for i, label in enumerate(w.shape_label) if label == "object_shape"]
            filtered = set(range(robot_bodies))
            if object_contacts == "pad_links":
                # Only the links that carry a pad lose their rigid colliders against the object.
                filtered = {w.joint_parent[j] for j in range(len(w.joint_child)) if w.joint_child[j] in elastomer}
            for s, shape_body in enumerate(w.shape_body):
                if shape_body in filtered and s not in pad_ids:
                    pairs.append((min(obj_shape, s), max(obj_shape, s)))
        self.q0 = np.array(w.joint_q, np.float64)
        self.q0[: len(q0)] = q0[: len(self.q0)]
        self.obj_coord = rc
        self.flex = np.zeros(rc, np.float32)
        self.hand_coord = np.zeros(rc, bool)
        starts = w.joint_q_start
        for j, label in enumerate(w.joint_label):
            name = label.split("/")[-1]
            if name.startswith("right_") and starts[j] < rc:
                self.hand_coord[starts[j]] = True
                if any(k in name for k in ("_FE", "PIP", "DIP", "_IP")):
                    self.flex[starts[j]] = 1.0
        self.lift_s = (tactile.LIFT_END_FRAME - tactile.GRASP_FRAME) * float(self.rec["dt"])
        self.pipeline_kw = {}
        self.contacts_per_world = tactile.CALIBRATED["rigid_contacts"]
        self.steel_rows = tactile.CALIBRATED["steel_rows"]

    def _build_panda(self, w, obj, torsion):
        from dataclasses import replace  # noqa: PLC0415

        from pxr import Usd  # noqa: PLC0415

        import newton.usd  # noqa: PLC0415
        import newton.utils  # noqa: PLC0415

        newton = self.newton
        self.pads = ("left", "right")
        self.palm_label = "palm"
        self.cylinder_radius = PEG_HALF[1]
        base = newton.ModelBuilder.ShapeConfig(kh=PANDA_KH, gap=PANDA_GAP, mu_torsional=0.0, mu_rolling=0.0)
        pad_path = newton.utils.download_asset("manipulation_objects/pad")
        stage = Usd.Stage.Open(str(pad_path / "model.usda"))
        pad = newton.usd.get_mesh(
            stage.GetPrimAtPath("/root/Model/Model"),
            load_normals=True,
            face_varying_normal_conversion="vertex_splitting",
        )
        scale = np.asarray(newton.usd.get_scale(stage.GetPrimAtPath("/root/Model")), dtype=np.float32)
        pad = pad.copy(vertices=pad.vertices * scale, recompute_inertia=True)
        pad.build_sdf(max_resolution=64, narrow_band_range=(-0.01, 0.01), margin=PANDA_GAP)
        gravcomp = {"mujoco:gravcomp": 1.0}
        palm = w.add_link(
            xform=wp.transform((0.0, 0.0, PANDA_Z0), wp.quat_identity()),
            mass=0.7,
            label="palm",
            custom_attributes=gravcomp,
        )
        joints = [
            w.add_joint_prismatic(
                parent=-1,
                child=palm,
                parent_xform=wp.transform((0.0, 0.0, PANDA_Z0), wp.quat_identity()),
                axis=(0.0, 0.0, 1.0),
                target_q=0.0,
                target_ke=PANDA_LIFT["ke"],
                target_kd=PANDA_LIFT["kd"],
                effort_limit=PANDA_LIFT["effort"],
                armature=PANDA_LIFT["armature"],
                label="lift",
            )
        ]
        half_width = PEG_HALF[1] if obj != "cylinder" else self.cylinder_radius
        y0 = half_width + PANDA_PAD_APEX
        for side, name in ((-1, "left"), (1, "right")):
            link = w.add_link(
                xform=wp.transform((0.0, side * y0, PANDA_Z0), wp.quat_identity()),
                mass=0.1,
                label=f"{name}_finger",
                custom_attributes=gravcomp,
            )
            rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi) if side > 0 else wp.quat_identity()
            w.add_shape_mesh(
                link,
                mesh=pad,
                xform=wp.transform(wp.vec3(), rot),
                cfg=replace(base, is_hydroelastic=True),
                label=f"{name}_pad",
            )
            joints.append(
                w.add_joint_prismatic(
                    parent=palm,
                    child=link,
                    parent_xform=wp.transform((0.0, side * y0, 0.0), wp.quat_identity()),
                    axis=(0.0, 1.0, 0.0),
                    target_q=-side * PANDA_SQUEEZE,
                    target_ke=PANDA_FINGER["ke"],
                    target_kd=PANDA_FINGER["kd"],
                    effort_limit=PANDA_FINGER["effort"],
                    armature=PANDA_FINGER["armature"],
                    label=f"{name}_finger_joint",
                )
            )
        w.add_articulation(joints)
        for i in range(w.body_count):
            w.body_disable_gravity[i] = True
        body = w.add_body(xform=wp.transform((0.0, 0.0, PANDA_Z0), wp.quat_identity()), label="object")
        peg = self._load_peg(newton.utils.download_asset(tactile.ASSET)) if obj == "peg" else None
        cfg, attributes = self._object_cfg(base, obj, torsion, peg)
        self._add_object(w, body, obj, cfg, attributes, peg)
        self.q0 = np.array(w.joint_q, np.float64)
        self.robot_coords = 3
        self.obj_coord = 3
        self.hand_coord = np.array([False, True, True])
        self.flex = np.zeros(3, np.float32)
        self.lift_s = PANDA_LIFT_S
        self.pipeline_kw = {"reduce_contacts": True, "broad_phase": "explicit"}
        self.contacts_per_world = 500
        self.steel_rows = 1536

    def _scale_hand_drives(self, scale):
        if scale == 1.0:
            return
        per_world = self.model.joint_dof_count // self.W
        mask = np.zeros(per_world, bool)
        if self.hand == "sharpa":
            mask[: self.robot_coords] = self.hand_coord  # revolute joints: one coordinate per DOF
        else:
            mask[1:3] = True
        mask = np.tile(mask, self.W)
        for name in ("joint_target_ke", "joint_target_kd"):
            arr = getattr(self.model, name)
            values = arr.numpy()
            values[mask] *= scale
            arr.assign(values)

    # Timeline --------------------------------------------------------------------------------------------------

    @property
    def lift_start(self):
        return SETTLE_S

    @property
    def hold_start(self):
        return SETTLE_S + self.lift_s

    @property
    def ramp_start(self):
        return self.hold_start + HOLD_S

    @property
    def end(self):
        return self.ramp_start + RAMP_S

    def set_targets(self, t):
        per_world = self.target.reshape(self.W, -1)
        if self.hand == "sharpa":
            rec, rc = self.rec["joint_q"], self.robot_coords
            f = tactile.GRASP_FRAME + max(0.0, t - SETTLE_S) / float(self.rec["dt"])
            f = min(f, float(tactile.LIFT_END_FRAME))
            i = min(int(f), len(rec) - 2)
            a = f - i
            arm = (1 - a) * rec[i][:rc] + a * rec[i + 1][:rc]
            per_world[:, :rc] = np.where(
                self.hand_coord, rec[tactile.GRASP_FRAME][:rc] + tactile.CLOSE * self.flex, arm
            )
        else:
            s = min(max((t - SETTLE_S) / PANDA_LIFT_S, 0.0), 1.0)
            per_world[:, 0] = PANDA_LIFT_M * s * s * (3.0 - 2.0 * s)
        self.control.joint_target_q.assign(self.target)

    def _advance(self, a, b):
        """Launch one collision pass and ``substeps`` solver steps from state ``a``; return the final state."""
        self.pipeline.collide(a, self.contacts)
        for _ in range(self.substeps):
            self.solver.step(a, b, self.control, self.contacts, self.dt, observables=self.obs)
            a, b = b, a
        return a

    def step(self):
        """Advance one outer step: one collision pass and ``substeps`` solver steps.

        After two eager steps, each outer step replays a CUDA graph (one per starting state) when ``graph`` is set.
        Drive targets and loads are written into the captured buffers before the launch.
        """
        self.set_targets(self.steps / self.hz)
        if self.loading:
            for state in (self.state_0, self.state_1):
                state.body_f.assign(self.body_f)
        if self.graph and self.steps >= 2 and self.model.device.is_cuda:
            if self.graphs is None:
                self.graphs = {}
                for a, b in ((self.state_0, self.state_1), (self.state_1, self.state_0)):
                    with wp.ScopedCapture() as capture:
                        self._advance(a, b)
                    self.graphs[id(a)] = capture.graph
            wp.capture_launch(self.graphs[id(self.state_0)])
        else:
            self._advance(self.state_0, self.state_1)
        if self.substeps % 2 == 1:
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.steps += 1

    # Measurements ----------------------------------------------------------------------------------------------

    def sample(self):
        """Per world and pad: solver normal force [N], field normal force [N], contact points and forces."""
        W, P = self.W, len(self.pads)
        body_q = self.state_0.body_q.numpy().astype(np.float64)
        n = min(int(self.contacts.rigid_contact_count.numpy()[0]), self.contacts.rigid_contact_max)
        s0 = self.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = self.contacts.rigid_contact_shape1.numpy()[:n]
        normal = self.contacts.rigid_contact_normal.numpy()[:n].astype(np.float64)
        f = self.obs.contact_f.numpy()[:n, :3].astype(np.float64)
        sel = (self.shape_obj[s0] & (self.shape_pad[s1] >= 0)) | (self.shape_obj[s1] & (self.shape_pad[s0] >= 0))
        pad = np.where(self.shape_obj[s0], self.shape_pad[s1], self.shape_pad[s0])[sel]
        world = self.shape_world[s0][sel]
        fn = np.abs((f[sel] * normal[sel]).sum(1))
        solver_n = np.zeros((W, P))
        np.add.at(solver_n, (world, pad), fn)
        shape_body = self.model.shape_body.numpy()

        def world_point(shapes, points):
            bodies = shape_body[shapes]
            out = points.astype(np.float64).copy()
            moving = bodies >= 0
            q = body_q[bodies[moving]]
            out[moving] = _quat_rotate(q[:, 3:], out[moving]) + q[:, :3]
            return out

        p0 = world_point(s0[sel], self.contacts.rigid_contact_point0.numpy()[:n][sel])
        p1 = world_point(s1[sel], self.contacts.rigid_contact_point1.numpy()[:n][sel])
        faces = self.pipeline.hydroelastic_sdf.get_pressure_faces()
        m = min(int(faces.count.numpy()[0]), faces.capacity)
        field = np.zeros((W, P, 3))
        if m:
            pair = faces.shape_pair.numpy()[:m]
            fsel = (self.shape_obj[pair[:, 0]] & (self.shape_pad[pair[:, 1]] >= 0)) | (
                self.shape_obj[pair[:, 1]] & (self.shape_pad[pair[:, 0]] >= 0)
            )
            fpad = np.where(self.shape_obj[pair[:, 0]], self.shape_pad[pair[:, 1]], self.shape_pad[pair[:, 0]])[fsel]
            fworld = self.shape_world[pair[fsel, 0]]
            fa = (faces.area.numpy()[:m] * faces.pressure.numpy()[:m])[fsel]
            np.add.at(field, (fworld, fpad), fa[:, None] * faces.normal.numpy()[:m][fsel])
        return {
            "body_q": body_q,
            "solver_n": solver_n,
            "field_n": np.linalg.norm(field, axis=2),
            "world": world,
            "pad": pad,
            "point": 0.5 * (p0 + p1),
            "fn": fn,
        }

    def in_hand(self, body_q):
        """The object's pose in the palm frame, per world."""
        return _in_frame(body_q[self.palm_bodies], body_q[self.obj_bodies])

    def contact_anchor(self, s):
        """Per world and loaded pad: the load, the load centroid in the object and pad frames, and their rotation."""
        W, P = self.W, len(self.pads)
        weight = np.where(s["solver_n"] > LOADED_N, s["solver_n"], 0.0)
        centroid = np.zeros((W, P, 3))
        np.add.at(centroid, (s["world"], s["pad"]), s["fn"][:, None] * s["point"])
        centroid /= np.maximum(s["solver_n"], 1e-12)[..., None]
        body_q = s["body_q"]
        obj = np.broadcast_to(body_q[self.obj_bodies][:, None, :], (W, P, 7))
        pad = body_q[self.pad_bodies].transpose(1, 0, 2)  # worlds x pads x 7
        in_obj = _quat_rotate(_quat_conj(obj[..., 3:]), centroid - obj[..., :3])
        in_pad = _quat_rotate(_quat_conj(pad[..., 3:]), centroid - pad[..., :3])
        return weight, in_obj, in_pad, _quat_mul(_quat_conj(pad[..., 3:]), obj[..., 3:])

    def contact_motion(self, body_q, anchor):
        """Load-weighted slip [m] and rotation [deg] of the object against its loaded pads since ``anchor``."""
        weight, in_obj, in_pad, rel = anchor
        W, P = weight.shape
        obj = np.broadcast_to(body_q[self.obj_bodies][:, None, :], (W, P, 7))
        pad = body_q[self.pad_bodies].transpose(1, 0, 2)
        a = _quat_rotate(obj[..., 3:], in_obj) + obj[..., :3]
        b = _quat_rotate(pad[..., 3:], in_pad) + pad[..., :3]
        slip = np.linalg.norm(a - b, axis=2)
        angle = _angle_deg(_quat_mul(_quat_conj(pad[..., 3:]), obj[..., 3:]), rel)
        total = np.maximum(weight.sum(1), 1e-12)
        return (weight * slip).sum(1) / total, (weight * angle).sum(1) / total

    def grasp_axis(self, body_q):
        """Unit grasp axis per world, from the hand's pad bodies."""
        if self.hand == "sharpa":
            p = body_q[self.pad_bodies, :3]  # pads x worlds x 3
            a = p[0] - 0.5 * (p[2] + p[3])
        else:
            a = body_q[self.pad_bodies[1], :3] - body_q[self.pad_bodies[0], :3]
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    # Run ---------------------------------------------------------------------------------------------------------

    def run(self, progress=None):
        """Play the timeline; return the per-world measurements."""
        W, P = self.W, len(self.pads)
        sample_every = max(1, round(self.hz / SAMPLE_HZ))
        check_every = max(1, round(self.hz / CHECK_HZ))
        n_steps = round(self.end * self.hz)
        lift0 = round(self.lift_start * self.hz)
        hold0 = round(self.hold_start * self.hz)
        ramp0 = round(self.ramp_start * self.hz)
        self.loading = False
        marks = {}
        hold_samples = []
        break_load = np.full(W, np.nan)  # slip at the contacts
        break_hand = np.full(W, np.nan)  # motion in the hand
        bound = np.zeros(W)
        rate = np.zeros(W)
        axis = np.zeros((W, 3))
        t0 = time.perf_counter()
        for k in range(n_steps + 1):
            if k in (lift0, hold0, ramp0, n_steps):
                s = self.sample()
                marks[k] = s
                if k == ramp0:
                    axis = self.grasp_axis(s["body_q"])
                    for wi in range(W):
                        mine = s["world"] == wi
                        if self.test == "twist":
                            bound[wi] = _coulomb_twist_bound(s["point"][mine], s["fn"][mine], axis[wi], self.mu)
                        else:
                            bound[wi] = self.mu * s["fn"][mine].sum()
                    rate = RAMP_OVER_BOUND * bound / RAMP_S
                    ref_pos, ref_rot = self.in_hand(s["body_q"])
                    anchor = self.contact_anchor(s)
                    self.loading = True
            elif hold0 < k < ramp0 and (k - hold0) % sample_every == 0:
                hold_samples.append(self.sample())
            if self.loading and k > ramp0 and (k - ramp0) % check_every == 0:
                body_q = self.state_0.body_q.numpy().astype(np.float64)
                pos, rot = self.in_hand(body_q)
                slip, angle = self.contact_motion(body_q, anchor)
                load = rate * (k - ramp0) / self.hz + (0.0 if self.test == "twist" else self.mass * GRAVITY)
                if self.test == "twist":
                    moved, moved_hand = angle >= TWIST_SLIP_DEG, _angle_deg(rot, ref_rot) >= TWIST_SLIP_DEG
                else:
                    moved, moved_hand = slip >= PULL_SLIP_M, np.linalg.norm(pos - ref_pos, axis=1) >= PULL_SLIP_M
                newly = moved & np.isnan(break_load)
                break_load[newly] = load[newly]
                newly = moved_hand & np.isnan(break_hand)
                break_hand[newly] = load[newly]
            if k == n_steps:
                break
            if self.loading:
                t = (k - ramp0) / self.hz
                load = rate * t
                self.body_f[:] = 0.0
                if self.test == "twist":
                    self.body_f[self.obj_bodies, 3:] = load[:, None] * axis
                else:
                    self.body_f[self.obj_bodies, 2] = -load
            self.step()
            if progress and k % round(self.hz) == 0:
                progress(k / self.hz, time.perf_counter() - t0)
        wall = time.perf_counter() - t0

        def motion(a, b):
            pa, qa = self.in_hand(marks[a]["body_q"])
            pb, qb = self.in_hand(marks[b]["body_q"])
            return np.linalg.norm(pb - pa, axis=1) * 1e3, _angle_deg(qa, qb)

        def contact(a, b):
            slip, angle = self.contact_motion(marks[b]["body_q"], self.contact_anchor(marks[a]))
            return slip * 1e3, angle

        lift_slip, lift_rot = motion(lift0, hold0)
        hold_slip, hold_rot = motion(hold0, ramp0)
        lift_cslip, lift_crot = contact(lift0, hold0)
        hold_cslip, hold_crot = contact(hold0, ramp0)
        z = lambda k: marks[k]["body_q"][self.obj_bodies, 2]  # noqa: E731
        solver_n = np.array([s["solver_n"] for s in hold_samples])  # samples x worlds x pads
        field_n = np.array([s["field_n"] for s in hold_samples])
        mean = solver_n.mean(0)
        cov = solver_n.std(0) / np.maximum(mean, 1e-9)
        off = (solver_n < OFF_N).mean(0)
        ratio = np.where(solver_n > LOADED_N, field_n / np.maximum(solver_n, 1e-9), np.nan)
        ratio_med = np.array(
            [
                [np.nanmedian(ratio[:, wi, p]) if np.isfinite(ratio[:, wi, p]).any() else np.nan for p in range(P)]
                for wi in range(W)
            ]
        )
        thresh = TWIST_SLIP_DEG if self.test == "twist" else PULL_SLIP_M
        return {
            "lift_mm": ((z(hold0) - z(lift0)) * 1e3).tolist(),
            "lift_slip_mm": lift_slip.tolist(),
            "lift_rot_deg": lift_rot.tolist(),
            "hold_slip_mm": hold_slip.tolist(),
            "hold_rot_deg": hold_rot.tolist(),
            "lift_contact_slip_mm": lift_cslip.tolist(),
            "lift_contact_rot_deg": lift_crot.tolist(),
            "hold_contact_slip_mm": hold_cslip.tolist(),
            "hold_contact_rot_deg": hold_crot.tolist(),
            "dropped": bool(np.any(z(ramp0) - z(lift0) < 0.5 * (z(hold0) - z(lift0)).max())),
            f"{self.test}_bound": bound.tolist(),
            f"{self.test}_break": [None if np.isnan(x) else float(x) for x in break_load],
            f"{self.test}_ratio": [
                None if np.isnan(x) or b <= 0 else float(x / b) for x, b in zip(break_load, bound, strict=True)
            ],
            f"{self.test}_threshold": thresh,
            f"{self.test}_hand_ratio": [
                None if np.isnan(x) or b <= 0 else float(x / b) for x, b in zip(break_hand, bound, strict=True)
            ],
            "pad_mean_N": mean.tolist(),
            "pad_cov": cov.tolist(),
            "pad_off_frac": off.tolist(),
            "pad_field_over_solver": [[None if np.isnan(x) else float(x) for x in row] for row in ratio_med],
            "wall_s": round(wall, 1),
            "steps": n_steps,
            "finite": bool(np.isfinite(self.state_0.body_q.numpy()).all()),
        }


def run_row(hand, obj, solver, test, **options):
    """Build and run one case; return its JSON row."""
    row = {"hand": hand, "object": obj, "solver": solver, "test": test}
    row.update({k: v for k, v in options.items() if k != "seed"})
    t0 = time.perf_counter()
    try:
        run = GraspRun(hand, obj, solver, test, **options)
    except (ValueError, NotImplementedError) as error:
        row["refused"] = str(error)[:300]
        return row
    row["build_s"] = round(time.perf_counter() - t0, 1)
    row["pads"] = list(run.pads)
    row["mu"] = run.mu
    row["mass_kg"] = run.mass
    row["speculative"] = run.speculative
    row["joint_friction"] = run.joint_friction
    row.update(run.run())
    usage = run.pipeline.buffer_usage() if hasattr(run.pipeline, "buffer_usage") else None
    if usage:
        row["buffer_overflow"] = any(v.get("overflow_passes", 0) > 0 for v in usage.values() if isinstance(v, dict))
    return row


# Table -------------------------------------------------------------------------------------------------------------


def _spread(values, scale=1.0, digits=2):
    v = np.array([x for x in values if x is not None], dtype=float) * scale
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "-"
    lo, med, hi = np.percentile(v, (0, 50, 100))
    missing = len(values) - len(v)
    tail = f" ({missing} none)" if missing else ""
    return f"{med:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]{tail}"


def print_table(rows, out=sys.stdout):
    """Print the summary table and the per-pad table of the rows (JSON dicts)."""
    keyf = lambda r: (r["hand"], r["object"], r["solver"], r.get("hz", 240.0), r.get("tag", ""))  # noqa: E731
    order = lambda r: (  # noqa: E731
        HANDS.index(r["hand"]),
        OBJECTS.index(r["object"]),
        r.get("tag", ""),
        r.get("hz", 240.0),
        SOLVERS.index(r["solver"]),
    )
    groups = {}
    for r in sorted(rows, key=order):
        groups.setdefault(keyf(r), []).append(r)
    columns = (
        "hand",
        "object",
        "solver",
        "Hz",
        "lift mm",
        "lift: slip in hand mm",
        "hold: slip in hand mm",
        "hold: turn in hand deg",
        "hold: contact slip mm",
        "twist / bound (contact; hand)",
        "twist bound mN m",
        "pull / bound (contact; hand)",
        "pull bound N",
    )
    print("| " + " | ".join(columns) + " |", file=out)
    print("|---" * len(columns) + "|", file=out)
    for key, rs in groups.items():
        hand, obj, solver, hz, tag = key
        name = solver + (f" ({tag})" if tag else "")
        refused = [r for r in rs if "refused" in r]
        if refused:
            cells = [f"refused: {refused[0]['refused'][:90]}"] + [""] * (len(columns) - 5)
            print(f"| {hand} | {obj} | {name} | {hz:g} | " + " | ".join(cells) + " |", file=out)
            continue
        cat = lambda k, rs=rs: [x for r in rs for x in r.get(k, [])]  # noqa: E731
        cells = [
            _spread(cat("lift_mm"), digits=1),
            _spread(cat("lift_slip_mm")),
            _spread(cat("hold_slip_mm")),
            _spread(cat("hold_rot_deg")),
            _spread(cat("hold_contact_slip_mm")),
        ]
        for test, scale, digits in (("twist", 1e3, 2), ("pull", 1.0, 1)):
            r = [x for x in rs if x["test"] == test]
            if r:
                cells.append(f"{_spread(r[0][test + '_ratio'])}; {_spread(r[0][test + '_hand_ratio'])}")
                cells.append(_spread(r[0][test + "_bound"], scale=scale, digits=digits))
            else:
                cells += ["-", "-"]
        print(f"| {hand} | {obj} | {name} | {hz:g} | " + " | ".join(cells) + " |", file=out)
    print("", file=out)
    print("| hand | object | solver | Hz | pad | mean N | CoV | off fraction | field / solver |", file=out)
    print("|---" * 9 + "|", file=out)
    for key, rs in groups.items():
        hand, obj, solver, hz, tag = key
        ok = [r for r in rs if "refused" not in r]
        if not ok:
            continue
        name = solver + (f" ({tag})" if tag else "")
        for p, pad in enumerate(ok[0]["pads"]):
            col = lambda k, p=p, ok=ok: [w[p] for r in ok for w in r[k]]  # noqa: E731
            print(
                f"| {hand} | {obj} | {name} | {hz:g} | {pad} | {_spread(col('pad_mean_N'))} | {_spread(col('pad_cov'))} "
                f"| {_spread(col('pad_off_frac'))} | {_spread(col('pad_field_over_solver'))} |",
                file=out,
            )


class GraspHold:
    """Hold slip of the Panda pads on a box, 4 worlds (a smoke case; not in the PR gate)."""

    params = (["mujoco", "steel"],)
    param_names = ["solver"]
    timeout = 1200

    def setup(self, solver):
        from asv_runner.benchmarks.mark import SkipNotImplemented  # noqa: PLC0415

        if wp.get_cuda_device_count() == 0:
            raise SkipNotImplemented
        self.row = run_row("panda", "box", solver, "pull", worlds=4)

    def track_hold_slip_mm(self, solver):
        return float(np.median(self.row["hold_slip_mm"]))

    track_hold_slip_mm.unit = "mm"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hand", nargs="+", default=list(HANDS), choices=HANDS)
    parser.add_argument("--object", nargs="+", default=list(OBJECTS), choices=OBJECTS)
    parser.add_argument("--solver", nargs="+", default=list(SOLVERS), choices=SOLVERS)
    parser.add_argument("--test", nargs="+", default=list(TESTS), choices=TESTS)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--hz", type=float, default=240.0)
    parser.add_argument("--substeps", type=int, default=1, help="Solver steps per collision pass")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steel-kw", type=json.loads, default=None, help="JSON keyword arguments for SolverSteel")
    parser.add_argument("--speculative", choices=["constant", "patch"], default=None)
    parser.add_argument("--joint-friction", choices=["on", "off"], default=None, help="Default: on for MuJoCo only")
    parser.add_argument("--drive-scale", type=float, default=1.0, help="Scale of the hand's drive gains")
    parser.add_argument("--rigid-gap", type=float, default=0.005)
    parser.add_argument(
        "--object-contacts",
        choices=["all", "pad_links", "pads"],
        default="all",
        help="Sharpa: 'pads' keeps the robot's other colliders (phalanges, palm) from touching the object; "
        "'pad_links' only the colliders of the links that carry a pad",
    )
    parser.add_argument("--eager", action="store_true", help="Launch every step eagerly instead of CUDA graphs")
    parser.add_argument("--tag", default="", help="Label of a variant in the table")
    parser.add_argument("--out", default="grasp_quality.jsonl")
    parser.add_argument("--table", default=None, help="Print the table of an existing JSON-lines file")
    parser.add_argument("--row", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.table:
        with open(args.table) as f:
            print_table([json.loads(line) for line in f if line.startswith("{")])
        return
    options = {
        "worlds": args.worlds,
        "hz": args.hz,
        "substeps": args.substeps,
        "seed": args.seed,
        "steel_kw": args.steel_kw,
        "speculative": args.speculative,
        "joint_friction": None if args.joint_friction is None else args.joint_friction == "on",
        "drive_scale": args.drive_scale,
        "rigid_gap": args.rigid_gap,
        "object_contacts": args.object_contacts,
        "graph": not args.eager,
    }
    if args.row:
        row = run_row(args.hand[0], args.object[0], args.solver[0], args.test[0], **options)
        row["tag"] = args.tag
        print(json.dumps(row), flush=True)
        return
    passthrough = list(sys.argv[1:])
    for flag in ("--hand", "--object", "--solver", "--test"):
        if flag in passthrough:
            i = passthrough.index(flag)
            j = i + 1
            while j < len(passthrough) and not passthrough[j].startswith("--"):
                j += 1
            del passthrough[i:j]
    rows = []
    for hand in args.hand:
        for obj in args.object:
            for solver in args.solver:
                for test in args.test:
                    cmd = [sys.executable, __file__, "--row", "--hand", hand, "--object", obj]
                    cmd += ["--solver", solver, "--test", test, *passthrough]
                    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
                    if not lines:
                        print(result.stderr[-3000:], file=sys.stderr)
                        tail = result.stderr.strip().splitlines()[-1:] or ["no output"]
                        row = {"hand": hand, "object": obj, "solver": solver, "test": test, "hz": args.hz}
                        row.update(tag=args.tag, refused=f"failed: {tail[0]}")
                    else:
                        row = json.loads(lines[-1])
                    rows.append(row)
                    with open(args.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(
                        f"{hand} {obj} {solver} {test}: {row.get('refused', 'done')} {row.get('wall_s', '')}",
                        flush=True,
                    )
    print_table(rows)


if __name__ == "__main__":
    main()
