# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks of SolverSteel, under both contact responses and both sweeps: which contacts form a block, and what the
blocks converge to.

A contact between two moving bodies is a candidate on the one that holds most of its normal row's diagonal
(alpha > TAU: the body is light against what presses it), a body whose candidates push it from
opposite sides is pinched, and the contacts on pinched bodies join into blocks by their coupling (see
``pinch``). Each scene below states the blocks it must form by their moving bodies, and checks that with blocks the
solve settles where the plain sweep does at 2,000 iterations: under propagation (colored), and under immediate
(serial and colored).
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

_PAD = newton.ModelBuilder.ShapeConfig(mu=1.0, gap=0.001, density=0.0)


def _gripper(b, x, y, z, *, opening=0.012, squeeze=0.006, pad=0.006, fingers=(-1.0, 1.0), label="g", tip=False):
    """A hand welded to the world at (x, y, z) with prismatic fingers along +-y whose pad faces are driven to
    ``opening - squeeze`` from the centre (inside the held object's surface, so they squeeze it); with ``tip`` each
    finger ends in a sphere of radius ``pad`` touching at one point. Returns the finger bodies."""
    hand = b.add_link(
        xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
        label=f"{label}_hand",
    )
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()))]
    bodies = []
    for side in fingers:
        finger = b.add_link(
            xform=wp.transform(wp.vec3(x, y + side * (opening - squeeze), z), wp.quat_identity()),
            mass=0.03,
            inertia=wp.mat33(np.eye(3) * 1e-5),
            label=f"{label}_finger{int(side)}",
        )
        if tip:
            b.add_shape_sphere(finger, xform=wp.transform(wp.vec3(0.0, side * pad, 0.0), wp.quat_identity()),
                               radius=pad, cfg=_PAD)  # fmt: skip
        else:
            b.add_shape_box(finger, xform=wp.transform(wp.vec3(0.0, side * 0.005, 0.0), wp.quat_identity()),
                            hx=pad, hy=0.005, hz=pad, cfg=_PAD)  # fmt: skip
        dof = newton.ModelBuilder.JointDofConfig(
            axis=(0.0, -side, 0.0),
            limit_lower=-0.05,
            limit_upper=0.05,
            target_q=squeeze,
            target_ke=2500.0,
            target_kd=30.0,
            armature=0.01,
            effort_limit=35.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        joints.append(
            b.add_joint_prismatic(
                hand,
                finger,
                parent_xform=wp.transform(wp.vec3(0.0, side * opening, -0.06), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=dof,
            )
        )
        bodies.append(finger)
    b.add_articulation(joints)
    return bodies


def _rod(b, start, direction, length, segments, radius=0.008):
    first = b.body_count
    b.add_rod(rod=newton.Rod.create_straight(start=start, direction=direction, length=length,
              segment_count=segments, radius=radius), bend_stiffness=2, twist_stiffness=1)  # fmt: skip
    return list(range(first, b.body_count))


def _links_touching(bodies, x, pad, radius=0.008, start=-0.1, length=0.2):
    """The links of a rod built along +x from ``start`` whose capsules reach a pad spanning x +- pad (a capsule extends
    one radius past its segment's ends, so a pad near a joint touches both links)."""
    seg = length / len(bodies)
    return {
        b
        for k, b in enumerate(bodies)
        if start + k * seg - radius < x + pad and start + (k + 1) * seg + radius > x - pad
    }


def scene_single(b):
    """One gripper pinching one link of a cable: one block, both fingers and the link."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    f = _gripper(b, 0.0125, 0.0, 0.1)
    return [{f[0], f[1], *_links_touching(rod, 0.0125, 0.006)}]


def scene_multi_link(b):
    """Wide pads across two links: one block holding both links."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    f = _gripper(b, 0.0, 0.0, 0.1, pad=0.02)
    return [{f[0], f[1], *_links_touching(rod, 0.0, 0.02)}]


def scene_handover(b):
    """One link held by two grippers at once: a single block, since both grasps press the same light link."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    a = _gripper(b, 0.0045, 0.0, 0.1, pad=0.004, label="a")
    c = _gripper(b, 0.0205, 0.0, 0.1, pad=0.004, label="b")
    return [{a[0], a[1], c[0], c[1], *_links_touching(rod, 0.0045, 0.004), *_links_touching(rod, 0.0205, 0.004)}]


def scene_two_grasps(b):
    """Two grippers near the two ends of a long cable (as in the bimanual tasks): two blocks, since the cable couples
    the grasps far below the join threshold."""
    rod = _rod(b, (-0.4, 0.0, 0.1), (1.0, 0.0, 0.0), 0.8, 32)
    a = _gripper(b, -0.3875, 0.0, 0.1, label="a")
    c = _gripper(b, 0.3875, 0.0, 0.1, label="b")
    ta = _links_touching(rod, -0.3875, 0.006, start=-0.4, length=0.8)
    tc = _links_touching(rod, 0.3875, 0.006, start=-0.4, length=0.8)
    return [{a[0], a[1], *ta}, {c[0], c[1], *tc}]


def scene_free_box(b):
    """A light free box (4 g) between two fingertips: one block, the box's own response exact. (Flat pads touch it at
    two points a side, and each pair's coupling then counts the box's rotation: see the known limit in
    propagation_block.)"""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010, tip=True)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    return [{f[0], f[1], box}]


def scene_flat_pads(b):
    """The same box held by flat pads, two contact points a side: one block (alpha counts the box's rotation in both
    its own response and the contact's, so it stays near 1)."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    return [{f[0], f[1], box}]


def _pusher(b, x, y, z, *, press=0.004, mass=0.3, pad=0.006):
    """A pad on a vertical prismatic joint from a hand welded at (x, y, z + 0.06), driven ``press`` below z."""
    hand = b.add_link(
        xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()))]
    pusher = b.add_link(xform=wp.transform(wp.vec3(x, y, z - press), wp.quat_identity()), mass=mass,
                        inertia=wp.mat33(np.eye(3) * 1e-4))  # fmt: skip
    b.add_shape_box(pusher, xform=wp.transform(wp.vec3(0.0, 0.0, 0.005), wp.quat_identity()), hx=pad, hy=pad,
                    hz=0.005, cfg=_PAD)  # fmt: skip
    dof = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, -1.0), limit_lower=-0.05, limit_upper=0.05,
                                             target_q=press, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                             effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
    joints.append(b.add_joint_prismatic(hand, pusher, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.06),
                  wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
    b.add_articulation(joints)
    return pusher


def scene_press_on_table(b):
    """A pad pressing a cable lying on the ground: the links under it are squeezed between the pad and the static
    ground, which takes no candidates (both sides of a candidate must move, see pinch), and the pad alone presses
    from one side: no block."""
    _rod(b, (-0.1, 0.0, 0.008), (1.0, 0.0, 0.0), 0.2, 8)
    _pusher(b, 0.0125, 0.0, 0.016)
    return []


def scene_tripod(b):
    """Three fingers 120 degrees apart around a light free cylinder: one block. No two normals are more than 120
    degrees apart, but together they press from all sides (the convex hull of the normals holds the origin)."""
    hand = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()))]
    radius, squeeze = 0.01, 0.002
    fingers = []
    for k in range(3):
        a = 2.0 * np.pi * k / 3.0
        d = np.array([np.cos(a), np.sin(a), 0.0])
        rest = (radius + 0.004 - squeeze) * d
        finger = b.add_link(xform=wp.transform(wp.vec3(rest[0], rest[1], 0.1), wp.quat_identity()), mass=0.03,
                            inertia=wp.mat33(np.eye(3) * 1e-5))  # fmt: skip
        b.add_shape_sphere(finger, radius=0.004, cfg=_PAD)
        dof = newton.ModelBuilder.JointDofConfig(axis=tuple(-d), limit_lower=-0.05, limit_upper=0.05,
                                                 target_q=squeeze, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                 effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
        start = (radius + 0.004) * d
        joints.append(b.add_joint_prismatic(hand, finger, parent_xform=wp.transform(wp.vec3(start[0], start[1],
                      -0.06), wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
        fingers.append(finger)
    b.add_articulation(joints)
    obj = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 2e-7))  # fmt: skip
    b.add_shape_cylinder(obj, radius=radius, half_height=0.01, cfg=_PAD)
    return [{*fingers, obj}]


def scene_articulated_object(b):
    """A two-link hinged object between the fingers (its own articulation): one block."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.02,
                      inertia=wp.mat33(np.eye(3) * 2e-6))  # fmt: skip
    b.add_shape_box(root, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    tip = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.07), wp.quat_identity()), mass=0.01,
                     inertia=wp.mat33(np.eye(3) * 1e-6))  # fmt: skip
    b.add_shape_box(tip, hx=0.004, hy=0.004, hz=0.015, cfg=_PAD)
    j0 = b.add_joint_free(root)
    j1 = b.add_joint_revolute(root, tip, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.012), wp.quat_identity()),
                              child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.016), wp.quat_identity()),
                              axis=(1.0, 0.0, 0.0))  # fmt: skip
    b.add_articulation([j0, j1])
    return [{f[0], f[1], root}]


def scene_no_closed_form(b):
    """A two-link object joined by a ball joint between the fingers: its 3-DoF joint is neither a small articulation's
    cached response nor a rod chain, so its grasp has no closed form and keeps the plain sweep (reported)."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.02,
                      inertia=wp.mat33(np.eye(3) * 2e-6))  # fmt: skip
    b.add_shape_box(root, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    tip = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.07), wp.quat_identity()), mass=0.01,
                     inertia=wp.mat33(np.eye(3) * 1e-6))  # fmt: skip
    b.add_shape_box(tip, hx=0.004, hy=0.004, hz=0.015, cfg=_PAD)
    j0 = b.add_joint_free(root)
    j1 = b.add_joint_ball(root, tip, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.012), wp.quat_identity()),
                          child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.016), wp.quat_identity()))  # fmt: skip
    b.add_articulation([j0, j1])
    # Under the immediate response every joint's response is exact (J Y): the grasp is a block there.
    return ("no_closed_form", [{f[0], f[1], root}])


def scene_resting(b):
    """A cable resting across one finger, pressed from one side only: no block."""
    rod = _rod(b, (-0.1, 0.0, 0.122), (1.0, 0.0, 0.0), 0.2, 8)
    del rod
    _gripper(b, 0.0, 0.0, 0.1, opening=0.0, squeeze=0.0, fingers=(1.0,), pad=0.012)
    return []


def scene_table(b):
    """A cable lying on the ground, with a gripper elsewhere in the world: no contact between two moving bodies, so
    no candidate."""
    _rod(b, (-0.1, 0.0, 0.008), (1.0, 0.0, 0.0), 0.2, 8)
    _gripper(b, 0.3, 0.3, 0.1)
    return []


SCENES = {
    "single": scene_single,
    "multi_link": scene_multi_link,
    "handover": scene_handover,
    "two_grasps": scene_two_grasps,
    "free_box": scene_free_box,
    "flat_pads": scene_flat_pads,
    "press_on_table": scene_press_on_table,
    "tripod": scene_tripod,
    "articulated_object": scene_articulated_object,
    "no_closed_form": scene_no_closed_form,
    "resting": scene_resting,
    "table": scene_table,
}


def _build(device, scene):
    b = newton.ModelBuilder()
    # Contacts within 2 mm (the builder's default margin, 10 cm, would give every link rows on every finger).
    b.rigid_gap = 0.002
    expected = SCENES[scene](b)
    b.add_ground_plane()
    return b.finalize(device=device), expected


def _settle(model, steps, iterations, response="propagation", block=True, check=False, mode="colored", **extra):
    pipeline = newton.CollisionPipeline(model)
    options = {
        "articulated_contact_response": response,
        "solve_mode": mode,
        "enable_joint_limits": True,
        "articulation_constraint_max": 256,
    }
    if response == "propagation":
        options.update(propagation_same_articulation_rows=True, propagation_constraint_max=1024)
    options.update(extra)
    solver = newton.solvers.SolverSteel(model, iterations=iterations, pinch_blocks=block, **options)
    if check and solver._propagation_block is not None:
        from newton.tests.steel._pinch_probe import attach  # noqa: PLC0415

        attach(solver._propagation_block)
    a, b, control, contacts = model.state(), model.state(), model.control(), pipeline.contacts()
    control.joint_target_q.assign(model.joint_target_q)
    for _ in range(steps):
        pipeline.collide(a, contacts)
        solver.step(a, b, control, contacts, 1.0 / 240.0)
        a, b = b, a
    return solver, a


def _search(solver, response):
    """The pinch search and the rows' bodies of the response that ran."""
    if response == "propagation":
        pb = solver._propagation_block
        return (pb, solver._propagation_body_a, solver._propagation_body_b) if pb is not None else (None, None, None)
    block = solver._immediate_block
    return (block.search, block.body_a, block.body_b) if block is not None else (None, None, None)


def _blocks(solver, response):
    """The blocks of world 0 at the last solve, as sets of their moving bodies."""
    pb, body_a, body_b = _search(solver, response)
    ng = int(pb.blk_ng.numpy()[0])
    gs = pb.blk_gs.numpy()[0]
    rows = pb.blk_row.numpy()[0]
    ba = body_a.numpy()[0]
    bb = body_b.numpy()[0]
    # Free-body rows a block takes for its free bodies' static contacts (ids past 1 << 24) add no body.
    dense = [[p for p in range(gs[g], gs[g + 1]) if rows[p] < (1 << 24)] for g in range(ng)]
    return [{int(x) for p in dense[g] for x in (ba[rows[p]], bb[rows[p]]) if x >= 0} for g in range(ng)]


def _check_scene(test, device, scene, response="propagation", mode="colored"):
    model, expected = _build(device, scene)
    solver, state = _settle(model, 30, 200, response, check=True, mode=mode)
    q = state.body_q.numpy()[:, :3]
    test.assertTrue(np.all(np.isfinite(q)), scene)
    pb, _, _ = _search(solver, response)
    test.assertIsNotNone(pb, scene)
    if isinstance(expected, tuple):
        expected = expected[0] if response == "propagation" else expected[1]
    if expected == "no_closed_form":
        test.assertEqual(_blocks(solver, response), [], scene)
        test.assertGreater(pb.stats.numpy()[4], 0.0, scene)  # reported, not silent
        _, ref = _settle(model, 30, 2000, response, block=False, mode=mode)
        np.testing.assert_allclose(q, ref.body_q.numpy()[:, :3], atol=5.0e-4, err_msg=scene)
        return
    got = _blocks(solver, response)
    test.assertEqual(sorted(map(sorted, got)), sorted(map(sorted, expected)), scene)
    stats = pb.stats.numpy()
    test.assertEqual(stats[2], 0.0, scene)  # no capacity fallback
    test.assertEqual(stats[4], 0.0, scene)  # every pair has a response
    if expected and response == "propagation":
        test.assertLess(float(pb.probe_error.numpy()[0]), 1.0e-3, scene)  # closed forms against the probe
    if not expected:
        # Resting contact never becomes a candidate, so it never wakes the block branch.
        test.assertEqual(int(pb.any_candidate.numpy()[0]), 0, scene)
    _, ref = _settle(model, 30, 2000, response, block=False, mode=mode)
    np.testing.assert_allclose(q, ref.body_q.numpy()[:, :3], atol=5.0e-4, err_msg=scene)


def _velocity_iterations_solve_rigid(test, device, mode):
    """Velocity iterations leave the position solve's regularization out of the blocks: a held box does not sink.

    The immediate response prepares its block table once per step, with the rows' regularization, and solves the same
    blocks during the velocity iterations, which follow the rigid law.
    """
    model, _expected = _build(device, "free_box")
    box = int(np.flatnonzero(np.isclose(model.body_mass.numpy(), 0.004))[0])
    solver, state = _settle(
        model,
        30,
        8,
        "immediate",
        mode=mode,
        contact_regularization=1.0,
        velocity_iterations=4,
        friction_anchor_beta=0.0,
    )
    test.assertGreater(len(_blocks(solver, "immediate")), 0)
    test.assertLess(abs(float(state.body_qd.numpy()[box, 2])), 1.0e-3)


def _resting_sphere_velocity_iterations(test, device):
    """A resting sphere under the propagation response's serial sweep keeps the rigid law in its velocity iterations."""
    b = newton.ModelBuilder()
    sphere = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), mass=0.0175)
    b.add_shape_sphere(sphere, radius=0.05)
    b.add_ground_plane()
    model = b.finalize(device=device)
    solver = newton.solvers.SolverSteel(
        model,
        articulated_contact_response="propagation",
        contact_regularization=1.0,
        velocity_iterations=4,
        friction_anchor_beta=0.0,
    )
    pipeline = newton.CollisionPipeline(model)
    a, b2, control, contacts = model.state(), model.state(), model.control(), pipeline.contacts()
    for _ in range(60):
        pipeline.collide(a, contacts)
        solver.step(a, b2, control, contacts, 1.0 / 240.0)
        a, b2 = b2, a
    test.assertLess(abs(float(a.body_qd.numpy()[sphere, 2])), 1.0e-3)


def _box_on_ground(device, press=0.004):
    """A light free box (4 g) resting on the ground, pinched by fingertips whose hand (0.65 kg) slides on a vertical
    prismatic joint driven ``press`` below the grasp: the fingers' friction pushes the box into the ground."""
    b = newton.ModelBuilder()
    b.rigid_gap = 0.002
    z = 0.01
    hand = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
    lift = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, -1.0), limit_lower=-0.05, limit_upper=0.05,
                                              target_q=press, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                              effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
    joints = [b.add_joint_prismatic(-1, hand, parent_xform=wp.transform(wp.vec3(0.0, 0.0, z + 0.06),
              wp.quat_identity()), child_xform=wp.transform_identity(), axis=lift)]  # fmt: skip
    opening, squeeze = 0.022, 0.010
    for side in (-1.0, 1.0):
        finger = b.add_link(xform=wp.transform(wp.vec3(0.0, side * (opening - squeeze), z), wp.quat_identity()),
                            mass=0.03, inertia=wp.mat33(np.eye(3) * 1e-5))  # fmt: skip
        b.add_shape_sphere(finger, xform=wp.transform(wp.vec3(0.0, side * 0.006, 0.0), wp.quat_identity()),
                           radius=0.006, cfg=_PAD)  # fmt: skip
        dof = newton.ModelBuilder.JointDofConfig(axis=(0.0, -side, 0.0), limit_lower=-0.05, limit_upper=0.05,
                                                 target_q=squeeze, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                 effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
        joints.append(b.add_joint_prismatic(hand, finger, parent_xform=wp.transform(wp.vec3(0.0, side * opening,
                      -0.06), wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
    b.add_articulation(joints)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=z, cfg=_PAD)
    b.add_ground_plane()
    return b.finalize(device=device), box, z


def _pinched_box_on_ground(test, device, mode):
    """A pinched free body's contacts with static geometry join its block: a box held by fingertips whose hand presses
    down sinks into the ground with blocks no deeper than the converged plain sweep, and matches it.

    Without those rows the block holds the box to the fingers exactly while the ground row converges against it one
    contact at a time, at the hand's mass ratio to the box's.
    """
    model, box, hz = _box_on_ground(device)
    # The hand's two fingers branch its tree, which selects the sparse mass factors; the immediate block works on the
    # dense rows' J and Y, so keep the dense factors.
    with kernel_overrides({"sparse_mass_matrix": False}):
        solver, state = _settle(model, 30, 8, "immediate", block=True, mode=mode, friction_anchor_beta=0.0)
        _, ref = _settle(model, 30, 2000, "immediate", block=False, mode=mode, friction_anchor_beta=0.0)
    pb, _, _ = _search(solver, "immediate")
    rows = pb.blk_row.numpy()[0][: int(pb.blk_n.numpy()[0])]
    test.assertGreater(len(_blocks(solver, "immediate")), 0)
    test.assertTrue(np.any(rows >= (1 << 24)), "the box's ground rows are not in its block")
    q = state.body_q.numpy()[:, :3]
    q_ref = ref.body_q.numpy()[:, :3]
    depth = hz - float(q[box, 2])
    depth_ref = hz - float(q_ref[box, 2])
    test.assertLess(depth, depth_ref + 2.0e-4, (depth, depth_ref))
    np.testing.assert_allclose(q, q_ref, atol=5.0e-4)


def _attach_layout(device, dense_per_block, ground_per_box=4):
    """``_attach`` on one world laid out as three grippers holding three boxes on the ground.

    Bodies: hand, finger, finger for each gripper (0-8), then the boxes (9-11), then six bystanders (12-17), each its
    own articulation, so a box's body id indexes a non-free articulation's flag. Block g holds ``dense_per_block``
    finger-box contacts; each box has ``ground_per_box`` free-body contacts with the ground (contact and sliding pair).
    Returns the block starts, the block row ids and the status.
    """
    from newton._src.solvers.steel.immediate_block import _attach  # noqa: PLC0415
    from newton._src.solvers.steel.kernels import (  # noqa: PLC0415
        PGS_CONSTRAINT_TYPE_CONTACT,
        PGS_CONSTRAINT_TYPE_FRICTION,
    )
    from newton._src.solvers.steel.pinch import KMAX  # noqa: PLC0415

    boxes = (9, 10, 11)
    body_art = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 5, *range(6, 12)], dtype=np.int32)
    is_free = np.array([0, 0, 0, 1, 1, 1] + [0] * 6, dtype=np.int32)
    rows = 3 * 3 * dense_per_block
    body_a = np.full((1, rows), -1, dtype=np.int32)
    body_b = np.full((1, rows), -1, dtype=np.int32)
    blk_row = np.zeros((1, KMAX), dtype=np.int32)
    blk_gs = np.zeros((1, KMAX + 1), dtype=np.int32)
    for g in range(3):
        blk_gs[0, g + 1] = blk_gs[0, g] + dense_per_block
        for k in range(dense_per_block):
            r = 3 * (g * dense_per_block + k)
            body_a[0, r : r + 3] = 3 * g + 1 + k % 2
            body_b[0, r : r + 3] = boxes[g]
            blk_row[0, blk_gs[0, g] + k] = r
    blk_goff = np.zeros((1, KMAX + 1), dtype=np.int32)
    for g in range(3):
        n = 3 * dense_per_block
        blk_goff[0, g + 1] = blk_goff[0, g] + n * n
    nmf = 3 * 3 * ground_per_box
    mf_type = np.full((1, nmf), PGS_CONSTRAINT_TYPE_FRICTION, dtype=np.int32)
    mf_parent = np.full((1, nmf), -1, dtype=np.int32)
    mf_dof_a = np.full((1, nmf), -1, dtype=np.int32)
    mf_dof_b = np.full((1, nmf), -1, dtype=np.int32)
    mf_body_a = np.full((1, nmf), -1, dtype=np.int32)
    mf_body_b = np.full((1, nmf), -1, dtype=np.int32)
    for g, box in enumerate(boxes):
        for k in range(ground_per_box):
            m = 3 * (g * ground_per_box + k)
            mf_type[0, m] = PGS_CONSTRAINT_TYPE_CONTACT
            mf_parent[0, m : m + 3] = m
            mf_dof_a[0, m : m + 3] = 6 * g
            mf_body_a[0, m : m + 3] = box
    arrays = {
        name: wp.array(value, dtype=wp.int32, device=device)
        for name, value in {
            "body_a": body_a, "body_b": body_b, "mf_type": mf_type, "mf_parent": mf_parent, "mf_dof_a": mf_dof_a,
            "mf_dof_b": mf_dof_b, "mf_body_a": mf_body_a, "mf_body_b": mf_body_b, "body_art": body_art,
            "is_free": is_free, "blk_row": blk_row, "blk_gs": blk_gs, "blk_goff": blk_goff,
        }.items()
    }  # fmt: skip
    status = wp.zeros(1, dtype=wp.int32, device=device)
    blk_n = wp.array([3 * dense_per_block], dtype=wp.int32, device=device)
    wp.launch(
        _attach,
        dim=1,
        inputs=[1, arrays["body_a"], arrays["body_b"], wp.array([nmf], dtype=wp.int32, device=device),
                arrays["mf_type"], arrays["mf_parent"], arrays["mf_dof_a"], arrays["mf_dof_b"], arrays["mf_body_a"],
                arrays["mf_body_b"], wp.ones((1, nmf), dtype=float, device=device), arrays["body_art"],
                arrays["is_free"], wp.zeros((1, 2 * KMAX + 2), dtype=wp.int32, device=device)],
        outputs=[arrays["blk_row"], arrays["blk_gs"], arrays["blk_goff"], wp.array([3], dtype=wp.int32, device=device),
                 blk_n, status],
        device=device,
    )  # fmt: skip
    gs = arrays["blk_gs"].numpy()[0, :4]
    assert int(blk_n.numpy()[0]) == int(gs[3])
    return [int(x) for x in gs], arrays["blk_row"].numpy()[0], int(status.numpy()[0])


def _attach_reads_free_flag_by_articulation(test, device):
    """Each box's ground contacts join its block, though no box's body id indexes its own articulation's flag."""
    gs, rows, status = _attach_layout(device, dense_per_block=2)
    test.assertEqual(gs, [0, 6, 12, 18])
    for g in range(3):
        test.assertEqual(list(rows[gs[g] : gs[g] + 2]), [6 * g, 6 * g + 3])
        test.assertEqual(list(rows[gs[g] + 2 : gs[g + 1]] - (1 << 24)), [12 * g + 3 * k for k in range(4)])
    test.assertEqual(status, 0)


def _attach_keeps_room_for_later_blocks(test, device):
    """Three 20-contact blocks fill 60 of the world's 64 slots: the first block's members take the four left, and
    every block keeps its original contacts (the rest of the ground contacts stay on the sweep, counted)."""
    gs, rows, status = _attach_layout(device, dense_per_block=20)
    test.assertEqual(gs, [0, 24, 44, 64])
    for g, start in enumerate((0, 24, 44)):
        test.assertEqual(list(rows[start : start + 20]), [3 * (20 * g + k) for k in range(20)])
    test.assertTrue(np.all(rows[20:24] >= (1 << 24)))
    test.assertNotEqual(status, 0)


def _patch_walk_exceeds_64_normals(test, device):
    """A friction patch cycling through more than 64 normal rows pools every partner's normal load in the block solve."""
    from newton._src.solvers.steel.pinch import GCAP, KMAX, NBODY, WARP_WORLDS  # noqa: PLC0415
    from newton._src.solvers.steel.propagation_block import ROWW, pblock_warp_solve_kernel  # noqa: PLC0415

    n_normals = 80  # > 64 to exercise the patch walk past the former 64-step cap
    n_rows = 3 * n_normals
    row_parent = np.full((1, n_rows), -1, dtype=np.int32)
    impulses = np.zeros((1, n_rows), dtype=np.float32)
    for k in range(n_normals):
        row_parent[0, 3 * k] = 3 * ((k + 1) % n_normals)
        if k > 0:
            impulses[0, 3 * k] = 1.0  # 79 external patch partners, each carrying 1.0 normal load

    blk_gs = np.zeros((1, KMAX + 1), dtype=np.int32)
    blk_gs[0, 1] = 1
    blk_goff = np.zeros((1, KMAX + 1), dtype=np.int32)
    blk_goff[0, 1] = 9
    blk_ng = np.array([1], dtype=np.int32)
    G = np.zeros((1, GCAP), dtype=np.float32)
    G[0, :9] = np.eye(3, dtype=np.float32).ravel()
    blk_rowid = np.zeros((1, 3 * KMAX), dtype=np.int32)
    blk_rowid[0, :3] = [0, 1, 2]
    blk_next = np.full((1, 3 * KMAX), -1, dtype=np.int32)
    blk_next[0, 0] = -2 - 3  # first external partner at row 3
    blk_creg = np.zeros((1, 3 * KMAX), dtype=np.float32)
    blk_mu = np.zeros((1, 3 * KMAX), dtype=np.float32)
    blk_mu[0, 0] = 1.0
    blk_L = np.zeros((1, KMAX), dtype=np.float32)
    blk_L[0, 0] = 1.0

    # Strong tangential velocity error (-100) with zero normal load on row 0 saturates friction at mu * 79.
    rowf = np.zeros((1, 3 * KMAX, ROWW), dtype=np.float32)
    rowf[0, 1, 12] = -100.0
    rowi = np.full((1, 3 * KMAX, 4), -1, dtype=np.int32)

    impulses_wp = wp.array(impulses, dtype=wp.float32, device=device)
    wp.launch_tiled(
        pblock_warp_solve_kernel(),
        dim=[1],
        inputs=[
            1,
            wp.array(blk_gs, dtype=wp.int32, device=device),
            wp.array(blk_goff, dtype=wp.int32, device=device),
            wp.array(blk_ng, dtype=wp.int32, device=device),
            wp.array(G, dtype=wp.float32, device=device),
            wp.array(blk_rowid, dtype=wp.int32, device=device),
            wp.array(blk_next, dtype=wp.int32, device=device),
            wp.array(blk_creg, dtype=wp.float32, device=device),
            wp.array(blk_mu, dtype=wp.float32, device=device),
            wp.array(blk_L, dtype=wp.float32, device=device),
            wp.array(row_parent, dtype=wp.int32, device=device),
            wp.zeros((1, NBODY), dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.array(rowf, dtype=wp.float32, device=device),
            wp.array(rowi, dtype=wp.int32, device=device),
            wp.zeros((1, NBODY * 6, NBODY, 6), dtype=wp.float32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            0,
            1,
        ],
        outputs=[
            wp.zeros((1, 6), dtype=wp.float32, device=device),
            impulses_wp,
            wp.zeros((1, 6), dtype=wp.float32, device=device),
        ],
        block_dim=32 * WARP_WORLDS,
        device=device,
    )
    solved = impulses_wp.numpy()[0]
    test.assertAlmostEqual(float(solved[0]), 0.0, places=5)
    test.assertAlmostEqual(float(solved[1]), float(n_normals - 1), places=4)
    test.assertAlmostEqual(float(solved[2]), 0.0, places=5)


def _branched_gripper_with_light_part(device, worlds=4):
    """A palm on x and z slides with two stiff prismatic fingers (a branched 4-DOF tree) around a 20 g box on the
    ground. The fingers are driven 3 mm past the box faces with ``ke = 1e5`` and a 10 N effort limit."""
    world = newton.ModelBuilder()
    half, z = 0.01, 0.0105
    gx = world.add_link(xform=wp.transform((0.0, 0.0, z), wp.quat_identity()), mass=0.5,
                        inertia=wp.mat33(np.eye(3) * 1e-3), disable_gravity=True)  # fmt: skip
    joints = [world.add_joint_prismatic(-1, gx, parent_xform=wp.transform((0.0, 0.0, z), wp.quat_identity()),
                                        axis=(1.0, 0.0, 0.0), target_ke=3000.0, target_kd=150.0, armature=0.1)]  # fmt: skip
    palm = world.add_link(xform=wp.transform((0.0, 0.0, z), wp.quat_identity()), mass=0.5,
                          inertia=wp.mat33(np.eye(3) * 1e-3), disable_gravity=True)  # fmt: skip
    joints.append(world.add_joint_prismatic(gx, palm, axis=(0.0, 0.0, 1.0), target_ke=3000.0, target_kd=150.0,
                                            armature=0.1))  # fmt: skip
    opening = half + 0.012
    pad = newton.ModelBuilder.ShapeConfig(mu=1.0, density=1000.0)
    for side in (-1.0, 1.0):
        finger = world.add_link(xform=wp.transform((0.0, side * opening, z), wp.quat_identity()), mass=0.05,
                                inertia=wp.mat33(np.eye(3) * 1e-5), disable_gravity=True)  # fmt: skip
        world.add_shape_box(finger, xform=wp.transform((0.0, side * 0.003, 0.0), wp.quat_identity()), hx=0.008,
                            hy=0.003, hz=0.008, cfg=pad)  # fmt: skip
        joints.append(world.add_joint_prismatic(palm, finger,
                                                parent_xform=wp.transform((0.0, side * opening, 0.0), wp.quat_identity()),
                                                axis=(0.0, 1.0, 0.0), target_ke=1.0e5, target_kd=200.0,
                                                effort_limit=10.0, armature=0.001))  # fmt: skip
    world.add_articulation(joints)
    box = world.add_body(xform=wp.transform((0.0, 0.0, z), wp.quat_identity()))
    world.add_shape_box(box, hx=half, hy=half, hz=half,
                        cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, density=0.02 / (2.0 * half) ** 3))  # fmt: skip
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(world, worlds)
    return builder.finalize(device=device)


def _branched_gripper_keeps_the_dense_route(test, device):
    """Asking for pinch blocks keeps a small branched gripper on the dense factors, whose sweep has the blocks."""
    model = _branched_gripper_with_light_part(device)
    automatic = newton.solvers.SolverSteel(model)
    test.assertTrue(automatic._sparse_mass_matrix_active)
    test.assertIsNone(automatic._immediate_block)
    blocks = newton.solvers.SolverSteel(model, pinch_blocks=True)
    test.assertFalse(blocks._sparse_mass_matrix_active)
    test.assertIsNotNone(blocks._immediate_block)
    off = newton.solvers.SolverSteel(model, pinch_blocks=False)
    test.assertTrue(off._sparse_mass_matrix_active)


def _light_part_lift(device, rate, deterministic=None, **options):
    """Close the fingers over 0.3 s, then lift the palm 5 cm over 0.3 s; returns the box's height above its start
    minus the palm's, per world, at the end. ``deterministic`` goes to the solver and the collision pipeline."""
    model = _branched_gripper_with_light_part(device)
    solver = newton.solvers.SolverSteel(model, deterministic=deterministic, **options)
    pipeline = newton.CollisionPipeline(model, deterministic=deterministic)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    targets = np.zeros((4, 4), dtype=np.float32)
    dt = 1.0 / rate
    for k in range(int(0.9 * rate)):
        t = (k + 1) * dt
        close = 0.015 * min(1.0, t / 0.3)
        lift = 0.05 * min(1.0, max(0.0, (t - 0.4) / 0.3))
        targets[:, 1], targets[:, 2], targets[:, 3] = lift, close, -close
        control.joint_target_q.assign(np.concatenate([np.concatenate([row, [0.0] * 7]) for row in targets]))
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
    q = state_0.joint_q.numpy().reshape(4, -1)
    return (q[:, 6] - 0.0105) - q[:, 1]


def _light_part_is_held_at_60_hz(test, device):
    """At 60 Hz a finger's implicit drive weighs dt^2 ke = 28 kg against the 20 g box; the sweep alone loses the box,
    the pinch blocks hold it."""
    held = _light_part_lift(device, 60, pinch_blocks=True)
    np.testing.assert_allclose(held, 0.0, atol=2.0e-3)


def _light_part_is_held_with_few_block_iterations(test, device):
    """A cap of 32 on each block solve (a quarter of the built-in 128) still holds the light part at 60 Hz. The cap
    compiles into the block kernel. (Here 16 is too few: the box stays on the ground.)"""
    held = _light_part_lift(device, 60, pinch_blocks=True, pinch_block_iterations=32)
    np.testing.assert_allclose(held, 0.0, atol=2.0e-3)
    model = _branched_gripper_with_light_part(device)
    test.assertEqual(
        newton.solvers.SolverSteel(model, pinch_blocks=True, pinch_block_iterations=8)._immediate_block.inner_max, 8
    )
    test.assertEqual(newton.solvers.SolverSteel(model, pinch_blocks=True)._immediate_block.inner_max, 128)


def _default_block_iterations_match_the_built_in_cap(test, device):
    """``pinch_block_iterations=None`` and the built-in cap (128 under the immediate response) give bitwise equal
    steps; a different cap changes them."""
    rtr = wp.DeterministicMode.RUN_TO_RUN
    runs = [
        _light_part_lift(device, 60, rtr, pinch_blocks=True),
        _light_part_lift(device, 60, rtr, pinch_blocks=True, pinch_block_iterations=128),
        _light_part_lift(device, 60, rtr, pinch_blocks=True, pinch_block_iterations=4),
    ]
    test.assertEqual(runs[0].tobytes(), runs[1].tobytes())
    test.assertNotEqual(runs[0].tobytes(), runs[2].tobytes())


def _block_iterations_are_validated(test, device):
    model = _branched_gripper_with_light_part(device, worlds=1)
    for bad in (0, -3, 2.5, True, "8"):
        with test.assertRaises(ValueError):
            newton.solvers.SolverSteel(model, pinch_block_iterations=bad)
    solver = newton.solvers.SolverSteel(model, pinch_block_iterations=16)
    test.assertEqual(solver.pinch_block_iterations, 16)
    with test.assertRaises(AttributeError):
        solver.pinch_block_iterations = 8


def _block_reuse_off_is_unchanged(test, device):
    """``pinch_block_reuse=False`` gives the same steps bit for bit as leaving it out; ``True`` changes them (the option
    reaches the block kernels) and still holds the light part at 60 Hz."""
    rtr = wp.DeterministicMode.RUN_TO_RUN
    runs = [
        _light_part_lift(device, 60, rtr, pinch_blocks=True, pinch_block_iterations=32),
        _light_part_lift(device, 60, rtr, pinch_blocks=True, pinch_block_iterations=32, pinch_block_reuse=False),
        _light_part_lift(device, 60, rtr, pinch_blocks=True, pinch_block_iterations=32, pinch_block_reuse=True),
    ]
    test.assertEqual(runs[0].tobytes(), runs[1].tobytes())
    test.assertNotEqual(runs[0].tobytes(), runs[2].tobytes())
    np.testing.assert_allclose(runs[2], 0.0, atol=2.0e-3)
    np.testing.assert_allclose(runs[2], runs[0], atol=2.0e-4)


def _synthetic_block(device, contacts=4):
    """One immediate-response block of ``contacts`` contacts on a 20 g body between 10 kg jaws (J = I, Y = G), with
    friction patches inside the block (contacts 0 and 1) and across it (the last contact and an outside row that
    carries 0.5 of normal impulse). Returns the solve kernel's inputs and outputs (impulses, velocity) as a callable of
    the kernel, and the block's objective."""
    from newton._src.solvers.steel.pinch import GCAP, KMAX  # noqa: PLC0415

    rng = np.random.default_rng(3)
    k, n = contacts, 3 * contacts
    rows = n + 3
    jb = np.zeros((n, 6))
    for c in range(k):
        side = 1.0 if c % 2 == 0 else -1.0
        nrm = np.array([side, 0.0, 0.0]) + 0.05 * rng.standard_normal(3)
        nrm /= np.linalg.norm(nrm)
        t1 = np.cross(nrm, [0.0, 0.0, 1.0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nrm, t1)
        p = np.array([-side * 0.01, rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)])
        for i, d in enumerate((nrm, t1, t2)):
            jb[3 * c + i, :3] = d
            jb[3 * c + i, 3:] = np.cross(p, d)
    G = jb @ np.diag([50.0] * 3 + [5.0e5] * 3) @ jb.T + np.eye(n) / 10.0
    rhs = np.zeros(rows)
    rhs[0:n:3] = -0.05
    rhs[1:n:3] = 0.02 * rng.standard_normal(k)
    rhs[2:n:3] = -0.1
    row_parent = np.full((1, rows), -1, np.int32)
    for c in range(k):
        row_parent[0, 3 * c + 1] = row_parent[0, 3 * c + 2] = 3 * c
    row_parent[0, 0], row_parent[0, 3] = 3, 0
    row_parent[0, 3 * (k - 1)], row_parent[0, n] = n, 3 * (k - 1)
    blk_gs = np.zeros((1, KMAX + 1), np.int32)
    blk_gs[0, 1] = k
    blk_goff = np.zeros((1, KMAX + 1), np.int32)
    blk_goff[0, 1] = n * n
    g_flat = np.zeros((1, GCAP), np.float32)
    g_flat[0, : n * n] = G.ravel()
    rowid = np.zeros((1, 3 * KMAX), np.int32)
    rowid[0, :n] = np.arange(n)
    nxt = np.full((1, 3 * KMAX), -1, np.int32)
    creg = np.zeros((1, 3 * KMAX), np.float32)
    mu = np.zeros((1, 3 * KMAX), np.float32)
    for c in range(k):
        p = row_parent[0, 3 * c]
        nxt[0, 3 * c] = p if p < n else -2 - p
        creg[0, 3 * c] = 1.0e-3 * G[3 * c, 3 * c]
        mu[0, 3 * c] = 0.8
    H = G + np.diag(creg[0, :n])
    step = np.zeros((1, KMAX), np.float32)
    step[0, 0] = 1.25 * np.linalg.eigvalsh(H).max()
    J = np.zeros((1, rows, n), np.float32)
    J[0, :n] = np.eye(n)
    Y = np.zeros((1, rows, n), np.float32)
    Y[0, :n] = G
    start = np.zeros((1, rows), np.float32)
    start[0, n] = 0.5

    def arr(x, dtype=wp.float32):
        return wp.array(x, dtype=dtype, device=device)

    def run(kernel):
        impulses = arr(start)
        v = wp.zeros(n, dtype=wp.float32, device=device)
        z6 = wp.zeros((1, 1, 6), dtype=wp.float32, device=device)
        zi = wp.zeros((1, 1), dtype=wp.int32, device=device)
        zf = wp.zeros((1, 1), dtype=wp.float32, device=device)
        wp.launch_tiled(
            kernel,
            dim=[1],
            inputs=[1, arr(blk_gs, wp.int32), arr(blk_goff, wp.int32), arr(np.array([1], np.int32), wp.int32),
                    arr(g_flat), arr(rowid, wp.int32), arr(nxt, wp.int32), arr(creg), arr(mu), arr(step),
                    arr(row_parent, wp.int32), arr(J), arr(Y), arr(rhs[None, :].astype(np.float32)),
                    arr(np.arange(n, dtype=np.int32)[None, :], wp.int32), z6, z6, z6, z6, zi, zi, zf, 1, 1],
            outputs=[impulses, wp.zeros((1, 1), dtype=wp.float32, device=device), v],
            block_dim=128,
            device=device,
        )  # fmt: skip
        return impulses.numpy()[0, :n].astype(np.float64), v.numpy().astype(np.float64)

    def objective(x):
        return 0.5 * x @ H @ x + rhs[:n] @ x

    return run, objective, G


def _cached_block_solve_matches_the_plain_solve(test, device):
    """The cached iteration of ``pinch_block_reuse`` (each solve's row data, patch partners and outside patch loads
    gathered into shared memory) gives the plain block solve's iterates, and moves the velocity by Y dlambda."""
    from newton._src.solvers.steel.immediate_block import _solve_kernel  # noqa: PLC0415

    run, objective, G = _synthetic_block(device)
    for cap in (8, 64):
        plain, _ = run(_solve_kernel(False, cap, False))
        cached, v_cached = run(_solve_kernel(False, cap, True))
        np.testing.assert_allclose(cached, plain, rtol=1.0e-4, atol=1.0e-6)
        np.testing.assert_allclose(v_cached, G @ cached, rtol=1.0e-3, atol=1.0e-5)
        test.assertLess(objective(cached), 0.0)
    # The outside partner's load widens the last contact's friction disk: without it the disk would be smaller.
    long_plain, _ = run(_solve_kernel(False, 4096, False))
    long_cached, _ = run(_solve_kernel(False, 4096, True))
    test.assertAlmostEqual(objective(long_cached), objective(long_plain), delta=1.0e-6 * abs(objective(long_plain)))


def _lift_with_solver(device, rate, steps, deterministic=None, capture=False, **options):
    """``_light_part_lift`` that also returns the solver; ``capture`` replays each step from a CUDA graph (one per
    buffer parity, captured after two real steps)."""
    model = _branched_gripper_with_light_part(device)
    solver = newton.solvers.SolverSteel(model, deterministic=deterministic, **options)
    pipeline = newton.CollisionPipeline(model, deterministic=deterministic)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    targets = np.zeros((4, 4), dtype=np.float32)
    dt = 1.0 / rate
    graphs = {}

    def one(k):
        pipeline.collide(states[k % 2], contacts)
        solver.step(states[k % 2], states[(k + 1) % 2], control, contacts, dt)

    for k in range(steps):
        t = (k + 1) * dt
        close = 0.015 * min(1.0, t / 0.3)
        lift = 0.05 * min(1.0, max(0.0, (t - 0.4) / 0.3))
        targets[:, 1], targets[:, 2], targets[:, 3] = lift, close, -close
        control.joint_target_q.assign(np.concatenate([np.concatenate([row, [0.0] * 7]) for row in targets]))
        if not capture or k < 2:
            one(k)
            continue
        parity = k % 2
        if parity not in graphs:
            with wp.ScopedCapture(device=device) as cap:
                one(k)
            graphs[parity] = cap.graph
        wp.capture_launch(graphs[parity])
    q = states[steps % 2].joint_q.numpy().reshape(4, -1)
    return (q[:, 6] - 0.0105) - q[:, 1], solver


def _kept_blocks_match_a_fresh_search(test, device):
    """With ``pinch_block_reuse`` most steps of a held grasp keep the last full search's blocks, and on each such step
    the kept blocks hold exactly the rows a fresh search of that step finds (contacts change rows every step; a kept row
    is found again by its contact). A contact set that changes, or a refresh, searches in full."""
    import newton._src.solvers.steel.immediate_block as ib_module  # noqa: PLC0415

    model = _branched_gripper_with_light_part(device)
    solver = newton.solvers.SolverSteel(model, pinch_blocks=True, pinch_block_iterations=32, pinch_block_reuse=True)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    block = solver._immediate_block
    search = block.search
    original = ib_module.ImmediateBlock._prepare_reuse
    compared = []

    def snapshot():
        ng, gs, rows = search.blk_ng.numpy(), search.blk_gs.numpy(), search.blk_row.numpy()
        return [[sorted(rows[w, gs[w, g] : gs[w, g + 1]].tolist()) for g in range(ng[w])] for w in range(4)]

    def checked(self, solver_, contacts_, regularize):
        kept_before = int(block.steps.numpy()[1])
        original(self, solver_, contacts_, regularize)
        if int(block.steps.numpy()[1]) == kept_before:
            return
        kept = snapshot()
        saved = [wp.clone(x) for x in (search.blk_row, search.blk_gs, search.blk_goff, search.blk_ng, search.blk_n,
                                       search.any_block)]  # fmt: skip
        self._search(solver_, contacts_, 0)
        search.blk_ng.zero_()
        if search.any_candidate.numpy()[0]:
            self._form(solver_)
        compared.append(kept == snapshot())
        for dst, src in zip((search.blk_row, search.blk_gs, search.blk_goff, search.blk_ng, search.blk_n,
                             search.any_block), saved, strict=True):  # fmt: skip
            wp.copy(dst, src)
        if search.any_block.numpy()[0]:
            self._build_blocks(solver_, regularize)

    ib_module.ImmediateBlock._prepare_reuse = checked
    try:
        state_0, state_1, control = model.state(), model.state(), model.control()
        targets = np.zeros((4, 4), dtype=np.float32)
        for k in range(54):
            t = (k + 1) / 60.0
            close = 0.015 * min(1.0, t / 0.3)
            lift = 0.05 * min(1.0, max(0.0, (t - 0.4) / 0.3))
            targets[:, 1], targets[:, 2], targets[:, 3] = lift, close, -close
            control.joint_target_q.assign(np.concatenate([np.concatenate([row, [0.0] * 7]) for row in targets]))
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
    finally:
        ib_module.ImmediateBlock._prepare_reuse = original
    full, kept = (int(x) for x in block.steps.numpy())
    test.assertEqual(full + kept, 54)
    test.assertGreaterEqual(full, 54 // block.refresh)  # every refresh step searches in full
    test.assertGreater(kept, 27)
    test.assertEqual(len(compared), kept)
    test.assertTrue(all(compared))


def _kept_row_without_its_contact_searches_in_full(test, device):
    """A kept block row whose contact no longer has a block's row layout (or is gone) is never solved: the step falls
    back to a full search."""
    model = _branched_gripper_with_light_part(device)
    solver = newton.solvers.SolverSteel(model, pinch_blocks=True, pinch_block_iterations=32, pinch_block_reuse=True)
    block = solver._immediate_block
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    control.joint_target_q.assign(np.tile(np.array([0.0, 0.0, 0.015, -0.015] + [0.0] * 7, np.float32), 4))
    for _ in range(20):  # close on the part
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
    test.assertGreater(int(block.c_ng.numpy().sum()), 0)
    # Corrupt the kept keys of world 2: no contact matches them, so the next kept step must search in full.
    keys = block.c_key.numpy()
    keys[2, :, 0] = 10_000
    block.c_key.assign(keys)
    block.counter.assign(np.array([1], np.int32))  # not a refresh step
    before = block.steps.numpy().copy()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
    after = block.steps.numpy()
    test.assertEqual(int(after[0] - before[0]), 1)  # a full search
    if int(block.flag.numpy()[0]) == 1:  # the contact sets matched: the missing row alone forced the search
        test.assertEqual(int(block.missing.numpy()[0]), 1)
    keys = block.c_key.numpy()[2, : int(block.c_n.numpy()[2])]
    test.assertTrue(np.all((keys[:, 0] >= 0) & (keys[:, 0] < 10_000)))  # world 2's real contacts are kept again


def _block_reuse_runs_in_a_graph(test, device):
    """``pinch_block_reuse`` branches on the device (kept or full search) and replays from CUDA graphs with the eager
    result, bit for bit under RUN_TO_RUN."""
    rtr = wp.DeterministicMode.RUN_TO_RUN
    options = {"pinch_blocks": True, "pinch_block_iterations": 32, "pinch_block_reuse": True}
    eager, s_eager = _lift_with_solver(device, 60, 54, rtr, **options)
    graph, s_graph = _lift_with_solver(device, 60, 54, rtr, capture=True, **options)
    test.assertEqual(eager.tobytes(), graph.tobytes())
    np.testing.assert_allclose(graph, 0.0, atol=2.0e-3)
    test.assertEqual(s_eager._immediate_block.steps.numpy().tolist(), s_graph._immediate_block.steps.numpy().tolist())


def _block_reuse_is_validated(test, device):
    model = _branched_gripper_with_light_part(device, worlds=1)
    for bad in (1, "yes", None):
        with test.assertRaises(ValueError):
            newton.solvers.SolverSteel(model, pinch_block_reuse=bad)
    solver = newton.solvers.SolverSteel(model, pinch_block_reuse=True)
    test.assertTrue(solver.pinch_block_reuse)
    test.assertFalse(newton.solvers.SolverSteel(model).pinch_block_reuse)
    with test.assertRaises(AttributeError):
        solver.pinch_block_reuse = False


class TestSteelPinchBlocks(unittest.TestCase):
    pass


for _name, _fn in (
    ("test_attach_reads_free_flag_by_articulation", _attach_reads_free_flag_by_articulation),
    ("test_attach_keeps_room_for_later_blocks", _attach_keeps_room_for_later_blocks),
):
    add_function_test(TestSteelPinchBlocks, _name, _fn, devices=get_test_devices())

for _name, _fn in (
    ("test_branched_gripper_keeps_the_dense_route", _branched_gripper_keeps_the_dense_route),
    ("test_light_part_is_held_at_60_hz", _light_part_is_held_at_60_hz),
    ("test_light_part_is_held_with_few_block_iterations", _light_part_is_held_with_few_block_iterations),
    ("test_default_block_iterations_match_the_built_in_cap", _default_block_iterations_match_the_built_in_cap),
    ("test_block_reuse_off_is_unchanged", _block_reuse_off_is_unchanged),
    ("test_cached_block_solve_matches_the_plain_solve", _cached_block_solve_matches_the_plain_solve),
    ("test_kept_blocks_match_a_fresh_search", _kept_blocks_match_a_fresh_search),
    ("test_kept_row_without_its_contact_searches_in_full", _kept_row_without_its_contact_searches_in_full),
    ("test_block_reuse_runs_in_a_graph", _block_reuse_runs_in_a_graph),
):
    add_function_test(TestSteelPinchBlocks, _name, _fn, devices=get_cuda_test_devices())

add_function_test(
    TestSteelPinchBlocks, "test_block_reuse_is_validated", _block_reuse_is_validated, devices=get_test_devices()
)

add_function_test(
    TestSteelPinchBlocks,
    "test_block_iterations_are_validated",
    _block_iterations_are_validated,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelPinchBlocks,
    "test_patch_walk_exceeds_64_normals",
    _patch_walk_exceeds_64_normals,
    devices=get_cuda_test_devices(),
)


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_pinched_box_on_ground_immediate_{_mode}",
        lambda test, device, mode=_mode: _pinched_box_on_ground(test, device, mode),
        devices=get_cuda_test_devices(),
    )


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_velocity_iterations_solve_rigid_immediate_{_mode}",
        lambda test, device, mode=_mode: _velocity_iterations_solve_rigid(test, device, mode),
        devices=get_cuda_test_devices(),
    )
add_function_test(
    TestSteelPinchBlocks,
    "test_resting_sphere_velocity_iterations",
    _resting_sphere_velocity_iterations,
    devices=get_cuda_test_devices(),
)


for _name in SCENES:
    add_function_test(
        TestSteelPinchBlocks,
        f"test_{_name}",
        lambda test, device, scene=_name: _check_scene(test, device, scene),
        devices=get_cuda_test_devices(),
    )
    for _mode in ("serial", "colored"):
        add_function_test(
            TestSteelPinchBlocks,
            f"test_{_name}_immediate_{_mode}",
            lambda test, device, scene=_name, mode=_mode: _check_scene(test, device, scene, "immediate", mode),
            devices=get_cuda_test_devices(),
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
