# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Time-of-impact integration of isolated restitution impacts of free rigid bodies.

By default a firing restitution row sets the end-of-step relative normal velocity to ``-e u0`` (``u0`` the
step-start closing velocity), and the step integrates positions with that velocity over the whole step. A contact
that starts at gap ``phi`` therefore ends ``(1 + e) phi`` farther out than a body that flies to the surface and
rebounds there, and the rebound does not depend on where in the step the impact falls, although the step's
forces act before the impact for part of the step and after it for the rest.

``restitution_time_of_impact=True`` splits the step of an isolated impact at its time of impact ``t_c``
(:func:`time_of_impact_law`). The integrator moves positions with the end-of-step velocity, so it reads
velocities at half steps: the step-start velocity ``u0`` holds half a step before the step and the unconstrained
velocity ``u_free`` (step-start velocity plus the step's force impulse) at its middle. With ``D = u_free - u0``
and ``s = t_c / dt``, the row rebounds the impact-time closing velocity ``u0 + (s + 1/2) D`` and adds the force
impulse of the rest of the step, and the positions follow free flight until ``t_c`` and the rebound afterwards:

- positions integrate with ``v_pos = v + alpha (v_free - v)``, ``v`` the solved velocity, with ``alpha`` set so
  the gap ends where the law puts it. ``v - v_free`` is the velocity change of the contact impulses, so the
  extra displacement ``alpha dt (v_free - v)`` conserves the momentum of a pair and moves no center of mass;
- without forces (``D = 0``) the rebound stays ``-e u0`` and ``alpha = s = phi / (-u0 dt)``: free flight to
  the surface, then the rebound velocity.

Under gravity alone this keeps a bouncing ball on the integrator's own free-flight parabola (the exact one shifted
by half a step) at every impact phase.

An impact is isolated when:

- each responding side is a free rigid body (one FREE root joint, no other joint on the body), not prescribed,
  and the contact takes the free-body rows;
- every contact of such a body that the step acts on (touching, or reaching the surface with the unconstrained
  or the solved velocity), and every contact with another responding body, is a firing restitution contact with
  a positive gap, whose rebound separates and does not return to the surface within the step;
- these contacts share one partner (the world, a shape without response DOFs, or one other such free body) and
  agree on ``alpha`` to within :data:`TIME_OF_IMPACT_SPREAD`.

Everything else keeps the default law, including resting, pressed, sliding, articulated and multi-partner
contacts. A body found to reach another contact only with its solved velocity keeps its timed rebound target and
the whole-step position integration. This is not continuous collision detection: the contacts come from the
step's collision pass, and an impact the pass misses is still missed.
"""

import numpy as np
import warp as wp

from .kernels import (
    _CONTACT_END_GAP_SLOP,
    WARP_DETERMINISM_OFF,
    FrictionPatches,
    _contact_points_world,
    contact_rebound_velocity,
    contact_restitution_fires,
    contact_row_points,
    mixed_contact_restitution,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# Largest spread of the position fractions (``alpha``) of one body's impacting contacts that still counts as one
# impact (a box landing flat hits with four corners at once).
TIME_OF_IMPACT_SPREAD = 1.0e-3

_NO_PARTNER = wp.constant(-1)
_UNSET_PARTNER = wp.constant(2147483647)
_UNSET_PARTNER_MAX = wp.constant(-2)


def eligible_free_articulations(model, plan) -> tuple[np.ndarray, np.ndarray]:
    """Return a per-articulation 0/1 mask of unprescribed free rigid bodies with no other joint on the body,
    and each articulation's last tree joint (the FREE root of a free rigid body)."""
    eligible = (plan.is_free_rigid != 0).astype(np.int32)
    eligible[plan.prescribed_articulation != 0] = 0
    root_joint = (plan.articulation_joint_end.astype(np.int64) - 1).astype(np.int32)
    if np.any(eligible):
        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        references = np.zeros(max(model.body_count, 1), dtype=np.int64)
        np.add.at(references, joint_child[joint_child >= 0], 1)
        np.add.at(references, joint_parent[joint_parent >= 0], 1)
        for art in np.flatnonzero(eligible):
            if references[int(joint_child[int(root_joint[art])])] != 1:
                eligible[art] = 0
    return eligible, root_joint


@wp.func
def _free_point_normal_velocity(
    art: int,
    point: wp.vec3,
    normal: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    articulation_dof_start: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    velocity: wp.array[float],
):
    """Normal velocity of a free body's point from its ``[v, omega]`` at the origin, in the FREE anchor frame."""
    d = articulation_dof_start[art]
    anchor = free_root_anchor[art]
    v = wp.quat_rotate(anchor, wp.vec3(velocity[d + 0], velocity[d + 1], velocity[d + 2]))
    w = wp.quat_rotate(anchor, wp.vec3(velocity[d + 3], velocity[d + 4], velocity[d + 5]))
    return wp.dot(normal, v + wp.cross(w, point - articulation_origin[art]))


@wp.func
def _relative_normal_velocity(
    free_a: bool,
    art_a: int,
    point_a: wp.vec3,
    free_b: bool,
    art_b: int,
    point_b: wp.vec3,
    normal: wp.vec3,
    articulation_origin: wp.array[wp.vec3],
    articulation_dof_start: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    velocity: wp.array[float],
):
    u = float(0.0)
    if free_a:
        u += _free_point_normal_velocity(
            art_a, point_a, normal, articulation_origin, articulation_dof_start, free_root_anchor, velocity
        )
    if free_b:
        u -= _free_point_normal_velocity(
            art_b, point_b, normal, articulation_origin, articulation_dof_start, free_root_anchor, velocity
        )
    return u


@wp.func
def _moving_body(body: int, art: int, body_v_s: wp.array[wp.spatial_vector]):
    """Whether a body side moves at the start of the step (a kinematic or prescribed body)."""
    if body < 0 or art < 0:
        return False
    twist = body_v_s[body]
    return wp.length_sq(wp.spatial_top(twist)) + wp.length_sq(wp.spatial_bottom(twist)) > 0.0


@wp.func
def _record_side(
    art: int,
    partner: int,
    blocked: bool,
    alpha: float,
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
):
    if blocked:
        wp.atomic_add(split_blocked, art, 1)
        return
    wp.atomic_add(split_events, art, 1)
    wp.atomic_min(split_alpha_min, art, alpha)
    wp.atomic_max(split_alpha_max, art, alpha)
    wp.atomic_min(split_partner_min, art, partner)
    wp.atomic_max(split_partner_max, art, partner)


@wp.kernel
def reset_time_of_impact(
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    split_fraction: wp.array[float],
):
    art = wp.tid()
    split_events[art] = 0
    split_blocked[art] = 0
    split_alpha_min[art] = 1.0e30
    split_alpha_max[art] = -1.0e30
    split_partner_min[art] = _UNSET_PARTNER
    split_partner_max[art] = _UNSET_PARTNER_MAX
    split_fraction[art] = 0.0


@wp.struct
class ContactGeometry:
    """The Contacts arrays and Steel's per-contact routing that the time-of-impact kernels read."""

    count: wp.array[int]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    shape0: wp.array[int]
    shape1: wp.array[int]
    thickness0: wp.array[float]
    thickness1: wp.array[float]
    path: wp.array[int]
    art_a: wp.array[int]
    art_b: wp.array[int]


@wp.struct
class FreeBodies:
    """Free-body metadata: eligibility, response DOFs, step-start origins and FREE anchor frames."""

    eligible: wp.array[int]
    response_dof_count: wp.array[int]
    origin: wp.array[wp.vec3]
    dof_start: wp.array[int]
    anchor: wp.array[wp.quat]


@wp.func
def _contact_sides(c: int, geo: ContactGeometry, bodies: FreeBodies, shape_body: wp.array[int]):
    """Return ``(body_a, body_b, responding_a, responding_b, free_a, free_b)`` of contact ``c``."""
    body_a = int(-1)
    body_b = int(-1)
    if geo.shape0[c] >= 0:
        body_a = shape_body[geo.shape0[c]]
    if geo.shape1[c] >= 0:
        body_b = shape_body[geo.shape1[c]]
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    # A side without response DOFs is ground for the solve, and so it is here.
    resp_a = body_a >= 0 and art_a >= 0 and bodies.response_dof_count[art_a] > 0
    resp_b = body_b >= 0 and art_b >= 0 and bodies.response_dof_count[art_b] > 0
    free_a = resp_a and bodies.eligible[art_a] != 0
    free_b = resp_b and bodies.eligible[art_b] != 0
    return body_a, body_b, resp_a, resp_b, free_a, free_b


@wp.func
def time_of_impact_law(phi: float, u0: float, u_free: float, restitution: float, dt: float):
    """Return ``(rebound, fraction)`` of a timed impact, or a negative fraction when the impact cannot be timed.

    The step's velocity is read at half steps, as the integrator moves positions: the step-start closing velocity
    ``u0`` holds half a step before the step and ``u_free`` at its middle, so the closing velocity is
    ``u(t) = u0 + (t / dt + 1/2) D`` with ``D = u_free - u0``, and the gap ``phi + (u0 + D/2) t + D t^2 / (2 dt)``
    ends at ``phi + u_free dt`` like the free drift. With ``t_c`` its first zero and ``s = t_c / dt``:

    - the rebound target (the end-of-step relative normal velocity) is ``-e u(t_c) + (1/2 - s) D``;
    - the gap ends at ``g = -e u(t_c) (dt - t_c) + D (dt - t_c)^2 / (2 dt)``;
    - ``fraction`` is the ``alpha`` of ``v_pos = v + alpha (v_free - v)`` that ends the gap at ``g``.

    Without forces (``D = 0``) the rebound is ``-e u0`` and ``alpha = s``. An impact whose rebound does not
    separate, or that would come back to the surface within the step, is not timed.
    """
    d = u_free - u0
    b = u0 + 0.5 * d
    a = 0.5 * d / dt
    disc = wp.max(b * b - 4.0 * a * phi, 0.0)
    denominator = -b + wp.sqrt(disc)
    if denominator <= 0.0:
        return 0.0, -1.0
    t_c = wp.min(2.0 * phi / denominator, dt)
    s = t_c / dt
    u_impact = u0 + (s + 0.5) * d
    rebound = -restitution * u_impact + (0.5 - s) * d
    remaining = dt - t_c
    end_gap = -restitution * u_impact * remaining + 0.5 * d * remaining * remaining / dt
    if rebound <= 0.0 or end_gap < 0.0 or u_free >= rebound:
        return 0.0, -1.0
    fraction = ((end_gap - phi) / dt - rebound) / (u_free - rebound)
    if fraction < 0.0 or fraction > 1.0:
        return 0.0, -1.0
    return rebound, fraction


@wp.kernel
def classify_time_of_impact_contacts(
    geo: ContactGeometry,
    bodies: FreeBodies,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    shape_material_restitution: wp.array[float],
    restitution_combine: int,
    restitution_velocity_threshold: float,
    recovery_phi: wp.array[float],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    free_velocity: wp.array[float],
    dt: float,
    # outputs
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    contact_split: wp.array[int],
    contact_rebound: wp.array[float],
):
    """Record, per responding articulation, its timed impacts and the contacts that block timing.

    Mirrors the free-body normal row: the same witness points, gap, rebound and firing test
    (:func:`~newton._src.solvers.steel.kernels.contact_restitution_fires`) with the unconstrained velocity.
    A timed impact stores its time-of-impact rebound target in ``contact_rebound``.
    """
    c = wp.tid()
    if c >= geo.count[0]:
        return
    contact_split[c] = 0
    if geo.path[c] < 0:
        return
    body_a, body_b, resp_a, resp_b, free_a, free_b = _contact_sides(c, geo, bodies, shape_body)
    if not resp_a and not resp_b:
        return
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    shape_a = geo.shape0[c]
    shape_b = geo.shape1[c]
    normal = -geo.normal[c]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, geo.point0, geo.point1, geo.thickness0, geo.thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    restitution = mixed_contact_restitution(shape_a, shape_b, shape_material_restitution, restitution_combine)
    if recovery_phi and recovery_phi[c] <= 0.0:
        phi = recovery_phi[c]
        restitution = 0.0
    point_a_normal, point_b_normal = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )

    # A responding side that is not a free body (an articulated link) cannot be timed; it blocks its partner.
    timed = (not resp_a or free_a) and (not resp_b or free_b)
    # A moving side without response DOFs (a kinematic body) is not ground: its motion is not in u_free.
    if not resp_a and _moving_body(body_a, art_a, body_v_s):
        timed = False
    if not resp_b and _moving_body(body_b, art_b, body_v_s):
        timed = False
    split = False
    alpha = float(0.0)
    if timed:
        u_free = _relative_normal_velocity(
            free_a,
            art_a,
            point_a_normal,
            free_b,
            art_b,
            point_b_normal,
            normal,
            bodies.origin,
            bodies.dof_start,
            bodies.anchor,
            free_velocity,
        )
        rebound = contact_rebound_velocity(
            restitution,
            body_a,
            art_a,
            body_b,
            art_b,
            point_a_normal,
            point_b_normal,
            normal,
            bodies.origin,
            body_v_s,
            restitution_velocity_threshold,
        )
        fires = rebound > 0.0 and contact_restitution_fires(phi, u_free, dt)
        ground = not resp_a or not resp_b
        if not fires and ground and phi > _CONTACT_END_GAP_SLOP and phi + dt * u_free > _CONTACT_END_GAP_SLOP:
            # A contact the free motion does not reach does not act. Against ground the timed body moves with a
            # convex combination of its solved and free velocities, so the post-solve check of the solved motion
            # covers it. Two bodies timed with different fractions do not, so such a contact blocks both.
            return
        # Only an impact that starts separated, on the free-body rows, has a time of impact inside the step.
        split = fires and phi > _CONTACT_END_GAP_SLOP and u_free < 0.0 and geo.path[c] == 1
        if split:
            # rebound = -e u0, so u0 = -rebound / e.
            u0 = -rebound / restitution
            rebound_timed, fraction = time_of_impact_law(phi, u0, u_free, restitution, dt)
            if fraction >= 0.0:
                contact_rebound[c] = rebound_timed
                contact_split[c] = 1
                alpha = fraction
            else:
                split = False
    partner_of_a = _NO_PARTNER
    partner_of_b = _NO_PARTNER
    if resp_b:
        partner_of_a = art_b
    if resp_a:
        partner_of_b = art_a
    if resp_a:
        _record_side(
            art_a,
            partner_of_a,
            not split,
            alpha,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
        )
    if resp_b:
        _record_side(
            art_b,
            partner_of_b,
            not split,
            alpha,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
        )


@wp.func
def _isolated(
    art: int,
    eligible: wp.array[int],
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    spread: float,
):
    return (
        eligible[art] != 0
        and split_events[art] > 0
        and split_blocked[art] == 0
        and split_partner_min[art] == split_partner_max[art]
        and split_alpha_max[art] - split_alpha_min[art] <= spread
    )


@wp.kernel
def finalize_time_of_impact(
    eligible: wp.array[int],
    split_events: wp.array[int],
    split_blocked: wp.array[int],
    split_alpha_min: wp.array[float],
    split_alpha_max: wp.array[float],
    split_partner_min: wp.array[int],
    split_partner_max: wp.array[int],
    spread_fraction: float,
    # outputs
    split_fraction: wp.array[float],
):
    """Set ``alpha`` for each articulation whose impact, and its partner's, is isolated; else zero."""
    art = wp.tid()
    spread = spread_fraction
    if not _isolated(
        art,
        eligible,
        split_events,
        split_blocked,
        split_alpha_min,
        split_alpha_max,
        split_partner_min,
        split_partner_max,
        spread,
    ):
        return
    partner = split_partner_min[art]
    if partner >= 0:
        # The partner must be isolated with this body alone, so both see the same contact set.
        if not _isolated(
            partner,
            eligible,
            split_events,
            split_blocked,
            split_alpha_min,
            split_alpha_max,
            split_partner_min,
            split_partner_max,
            spread,
        ):
            return
        if split_partner_min[partner] != art:
            return
    # Keep the fraction positive so it marks a timed body even for an impact at the step start.
    split_fraction[art] = wp.max(0.5 * (split_alpha_min[art] + split_alpha_max[art]), 1.0e-30)


@wp.kernel
def apply_time_of_impact_rebound(
    geo: ContactGeometry,
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_split: wp.array[int],
    contact_rebound: wp.array[float],
    split_fraction: wp.array[float],
    # outputs
    mf_row_rebound_velocity: wp.array2d[float],
):
    """Give the free-body normal row of each isolated impact its time-of-impact rebound target."""
    c = wp.tid()
    if c >= geo.count[0] or contact_split[c] == 0:
        return
    art_a = geo.art_a[c]
    art_b = geo.art_b[c]
    if (art_a >= 0 and split_fraction[art_a] > 0.0) or (art_b >= 0 and split_fraction[art_b] > 0.0):
        mf_row_rebound_velocity[contact_world[c], contact_slot[c]] = contact_rebound[c]


@wp.kernel
def block_time_of_impact_after_solve(
    geo: ContactGeometry,
    bodies: FreeBodies,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_patches: FrictionPatches,
    contact_shared_anchor: int,
    contact_friction_shared_anchor: int,
    contact_split: wp.array[int],
    split_partner_min: wp.array[int],
    solved_velocity: wp.array[float],
    dt: float,
    # in/out
    split_fraction: wp.array[float],
):
    """Untime the positions of a body that its solved velocity carries into another contact this step."""
    c = wp.tid()
    if c >= geo.count[0] or geo.path[c] < 0 or contact_split[c] != 0:
        return
    body_a, body_b, _resp_a, _resp_b, free_a, free_b = _contact_sides(c, geo, bodies, shape_body)
    timed_a = free_a and split_fraction[geo.art_a[c]] > 0.0
    timed_b = free_b and split_fraction[geo.art_b[c]] > 0.0
    if not timed_a and not timed_b:
        return
    normal = -geo.normal[c]
    point_a_world, point_b_world = _contact_points_world(
        c, body_a, body_b, normal, geo.point0, geo.point1, geo.thickness0, geo.thickness1, body_q
    )
    phi = wp.dot(normal, point_a_world - point_b_world)
    # The same points as the classification, so both checks see one convex combination of velocities.
    point_a, point_b = contact_row_points(
        c, 0, point_a_world, point_b_world, contact_shared_anchor, contact_friction_shared_anchor, friction_patches
    )
    u = _relative_normal_velocity(
        free_a,
        geo.art_a[c],
        point_a,
        free_b,
        geo.art_b[c],
        point_b,
        normal,
        bodies.origin,
        bodies.dof_start,
        bodies.anchor,
        solved_velocity,
    )
    if phi + dt * u > _CONTACT_END_GAP_SLOP:
        return
    for k in range(2):
        art = geo.art_a[c]
        if k == 1:
            art = geo.art_b[c]
        if art >= 0 and bodies.eligible[art] != 0 and split_fraction[art] > 0.0:
            partner = split_partner_min[art]
            split_fraction[art] = 0.0
            if partner >= 0:
                split_fraction[partner] = 0.0


@wp.kernel
def time_of_impact_position_velocity(
    dof_articulation: wp.array[int],
    kinematic_dof_mask: wp.array[int],
    split_fraction: wp.array[float],
    free_velocity: wp.array[float],
    velocity: wp.array[float],
    # outputs
    position_velocity: wp.array[float],
):
    """``v_pos = v + s (v_free - v)`` on the dynamic DOFs of timed articulations; a copy of ``v`` elsewhere."""
    d = wp.tid()
    v = velocity[d]
    art = dof_articulation[d]
    if art >= 0 and kinematic_dof_mask[d] == 0:
        s = split_fraction[art]
        if s > 0.0:
            v = v + s * (free_velocity[d] - v)
    position_velocity[d] = v


@wp.kernel
def apply_time_of_impact_positions(
    root_joint: wp.array[int],
    joint_q_start: wp.array[int],
    split_fraction: wp.array[float],
    split_joint_q: wp.array[float],
    # outputs
    joint_q: wp.array[float],
):
    """Take the free root's coordinates from the time-of-impact integration on timed articulations."""
    art = wp.tid()
    if split_fraction[art] <= 0.0:
        return
    start = joint_q_start[root_joint[art]]
    for k in range(7):
        joint_q[start + k] = split_joint_q[start + k]
