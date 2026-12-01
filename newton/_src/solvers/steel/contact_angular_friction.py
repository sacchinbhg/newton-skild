# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Experimental rolling and spin friction rows for free-body contacts.

A shape opts in through the ``steel:condim`` custom attribute, borrowing MuJoCo's 3/4/6
convention: at 4 it contributes :attr:`~newton.Model.shape_material_mu_torsional` [m]
to a spin row about the contact normal, at 6 also :attr:`~newton.Model.shape_material_mu_rolling`
[m] to a rolling pair about the contact tangents. A contact takes the larger coefficient of its
two shapes; a shape whose friction mode is ``NONE`` contributes none. The rows follow the contact's sliding pair, ``[normal, t1, t2, roll1, roll2, spin]``,
and are bounded by their coefficient times the pooled normal load of the contact's patch: the
rolling pair on a disk, the spin row on a box. Only contacts on the free-body route (free bodies
against free bodies or static and kinematic geometry) receive them.
"""

import numpy as np
import warp as wp

from ...sim import ShapeFrictionMode
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT
from ...sim.shape_contact_pairs import _shape_contact_pair_override, _shape_contact_pair_topology
from .contact_torsion import _SUPPORTED_TYPES
from .kernels import (
    MF_META_ROW_TYPE_BITS,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    accumulate_free_rigid_angular_wrenches_from_impulses,
    build_mf_angular_friction_rows,
    build_propagation_free_rigid_angular_rows,
    gate_free_rigid_angular_coefficients,
)


def configure_free_rigid_angular_friction(solver, model, torsional: float | None, rolling: float | None) -> None:
    """Decide from ``steel:condim`` and the solver-wide overrides whether free-body contacts get angular rows.

    Raises :class:`ValueError` for a condim other than 3, 4 or 6, an invalid gated coefficient or override, and
    :class:`NotImplementedError` for an option the angular rows do not support.
    """
    for name, value in (("free_rigid_torsional_friction", torsional), ("free_rigid_rolling_friction", rolling)):
        if value is not None and (not np.isfinite(float(value)) or float(value) < 0.0):
            raise ValueError(f"{name} must be finite and non-negative [m], or None")
    solver._free_rigid_torsional_friction = None if torsional is None else float(torsional)
    solver._free_rigid_rolling_friction = None if rolling is None else float(rolling)
    condim = solver._namespaced_attribute("condim")
    values = condim.numpy() if condim is not None and model.shape_count else None
    if values is not None:
        _check_condim_values(values)
    overridden = torsional is not None or rolling is not None
    # Kernel argument for a model without steel:condim or friction modes; the gate kernel ignores it.
    solver._free_rigid_condim_placeholder = wp.zeros(1, dtype=wp.int32, device=model.device)
    # Capability follows condim and the overrides; refreshes gate each shape's coefficients by its current mode.
    solver._free_rigid_angular_rows = bool(overridden or (values is not None and np.any(values >= 4)))
    if not solver._free_rigid_angular_rows:
        return
    if values is not None:
        _check_gated_coefficients(model, values)
    unsupported = [
        name
        for name, requested in (
            (f"row_schedule={solver._row_schedule!r}", solver._row_schedule != "interleaved"),
            (f"friction_mode={solver._friction_mode!r}", solver._friction_mode != "fixed_normal"),
            ("contact_compliance=True", solver._contact_compliance),
        )
        if requested
    ]
    if unsupported:
        source = "free_rigid_*_friction" if overridden else "steel:condim above 3"
        raise NotImplementedError(f"{source} does not support {', '.join(unsupported)}")


def refresh_free_rigid_angular_friction(solver) -> None:
    """Write each shape's gated torsional and rolling coefficients [m] on the device; capturable."""
    if not solver._free_rigid_angular_rows:
        return
    model = solver.model
    condim = solver._namespaced_attribute("condim")
    modes = model.shape_material_friction_mode
    torsional, rolling = solver._free_rigid_torsional_friction, solver._free_rigid_rolling_friction
    wp.launch(
        gate_free_rigid_angular_coefficients,
        dim=model.shape_count,
        inputs=[
            condim if condim is not None else solver._free_rigid_condim_placeholder,
            int(condim is not None),
            modes if modes is not None else solver._free_rigid_condim_placeholder,
            int(modes is not None),
            model.shape_material_mu_torsional,
            model.shape_material_mu_rolling,
            -1.0 if torsional is None else torsional,
            -1.0 if rolling is None else rolling,
        ],
        outputs=[solver._free_rigid_mu_torsional, solver._free_rigid_mu_rolling],
        device=model.device,
    )


def validate_free_rigid_angular_friction(solver) -> None:
    """Read ``steel:condim`` and the gated coefficients on the host and raise :class:`ValueError` for invalid values."""
    condim = solver._namespaced_attribute("condim")
    if solver._free_rigid_angular_rows and condim is not None:
        values = condim.numpy()
        _check_condim_values(values)
        _check_gated_coefficients(solver.model, values)


def unsupplied_angular_friction(solver, torsion_radius: np.ndarray) -> tuple[bool, bool]:
    """Return whether a shape requests rolling, or torsional, friction that no row supplies.

    Each candidate contact pair is checked: it gets free-body angular rows when both bodies are on the free-body route
    and either shape enables the row (condim or override, mode not ``NONE``); off that route torsional friction comes
    from a positive ``torsion_radius`` [m] on either shape when contact torsion supports both geometries. Without the
    rows, a free-body pair and a shape with no candidate pair need a radius on each requesting shape, and a radius that
    no candidate pair can use counts as unsupplied.
    """
    model = solver.model
    modes = model.shape_material_friction_mode.numpy()
    rolling_requested = modes & FRICTION_ROLLING_BIT != 0
    torsional_requested = modes & FRICTION_TORSIONAL_BIT != 0
    shape_body = model.shape_body.numpy()
    on_route = (shape_body < 0) | _route_body_mask(solver)[np.maximum(shape_body, 0)]
    spin_rows = rolling_rows = np.zeros_like(on_route)
    if solver._free_rigid_angular_rows:
        condim = solver._namespaced_attribute("condim")
        values = condim.numpy() if condim is not None else np.full(model.shape_count, 3)
        enabled = _friction_enabled(model)
        spin_rows = enabled & ((solver._free_rigid_torsional_friction is not None) | (values >= 4))
        rolling_rows = enabled & ((solver._free_rigid_rolling_friction is not None) | (values >= 6))
    rows = solver._free_rigid_angular_rows
    none = np.zeros_like(on_route)
    rolling = _has_unsupplied_pair(model, rolling_requested, on_route, rolling_rows, none, none, rows)
    # Patch torsion, host and device, builds a row only when both shapes have supported geometry.
    geometry = np.isin(model.shape_type.numpy(), _SUPPORTED_TYPES)
    torsional = _has_unsupplied_pair(
        model, torsional_requested, on_route, spin_rows, torsion_radius > 0.0, geometry, rows
    )
    return rolling, torsional


def free_rigid_route_bodies(solver) -> wp.array | None:
    """Mark the bodies whose contacts can take the free-body route; ``None`` without angular rows.

    A contact takes that route when each side is a free rigid body or has no response DOFs, as the allocator decides.
    """
    if not solver._free_rigid_angular_rows:
        return None
    return wp.array(_route_body_mask(solver).astype(np.int32), dtype=wp.int32, device=solver.model.device)


def launch_free_rigid_angular_friction_rows(solver, state_aug, contacts, threads: int) -> None:
    """Write the rolling and spin rows that follow each free-body contact's sliding pair."""
    wp.launch(
        build_mf_angular_friction_rows,
        dim=threads,
        inputs=[
            contacts.rigid_contact_count,
            threads,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._articulation_response_dof_count,
            solver.model.shape_body,
            state_aug._body_v_s,
            solver._prescribed_articulation,
            int(solver._has_prescribed_response),
            solver._free_rigid_mu_torsional,
            solver._free_rigid_mu_rolling,
        ],
        outputs=[
            solver._mf_body_a,
            solver._mf_body_b,
            solver._mf_J_a,
            solver._mf_J_b,
            solver._mf_row_type,
            solver._mf_row_parent,
            solver._mf_row_mu,
            solver._mf_phi,
            solver._mf_target_velocity,
            solver._mf_row_rebound_velocity,
        ],
        device=solver.model.device,
    )


def launch_propagation_free_rigid_angular_friction_rows(solver, state_aug, contacts, threads: int) -> None:
    """Write the rolling and spin rows that follow each free-body propagation contact's sliding pair."""
    wp.launch(
        build_propagation_free_rigid_angular_rows,
        dim=threads,
        inputs=[
            contacts.rigid_contact_count,
            threads,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._articulation_response_dof_count,
            solver._is_free_rigid,
            solver.model.shape_body,
            state_aug._body_v_s,
            solver._prescribed_articulation,
            solver._free_rigid_mu_torsional,
            solver._free_rigid_mu_rolling,
        ],
        outputs=[
            solver._propagation_body_a,
            solver._propagation_body_b,
            solver._propagation_J_a,
            solver._propagation_J_b,
            solver._propagation_row_type,
            solver._propagation_row_parent,
            solver._propagation_row_mu,
            solver._propagation_phi,
            solver._propagation_target_velocity,
            solver._propagation_row_rebound_velocity,
        ],
        device=solver.model.device,
    )


def accumulate_free_rigid_angular_wrenches(solver, contacts, rigid_contact_max: int, inv_dt: float, wrench) -> None:
    """Add the solved rolling and spin torques of free-body contacts to the ``BODY_PARENT_F`` contact wrenches."""
    wp.launch(
        accumulate_free_rigid_angular_wrenches_from_impulses,
        dim=rigid_contact_max,
        inputs=[
            contacts.rigid_contact_count,
            rigid_contact_max,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver.model.shape_body,
            solver._mf_constraint_count,
            solver._mf_row_type,
            solver._mf_impulses,
            solver._propagation_constraint_count,
            # Contacts take path 2 only under an active propagation response, which allocates its row types.
            solver._propagation_row_type if solver._propagation_active else solver._mf_row_type,
            solver._propagation_impulses,
            inv_dt,
        ],
        outputs=[wrench],
        device=solver.model.device,
    )


def free_rigid_angular_friction_gs_sources() -> tuple[str, str, str]:
    """Return the fused GS sweep's angular-row skip, bound and projection sources.

    The rolling pair is solved as one disk block at its first row, as the sliding pair is; the spin row is a box.
    Both take their bound from the coefficient times the pooled normal load at each visit.
    """
    rolling = int(PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
    spin = int(PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
    angular = f"(mf_rt == {rolling} || mf_rt == {spin})"
    skip = f"""
            if ({angular} && global_iter < friction_start_iteration) {{
                s_lam_mf[i] = 0.0f;
                __syncwarp();
                continue;
            }}
            // The rolling pair is solved at its first row, three after the normal.
            if (mf_rt == {rolling} && i != mf_par + 3) continue;"""
    radius = f"""
            float angular_radius = 0.0f;
            if ({angular}) {{
                // The contact's sliding pair, visited just before in this sweep, pooled the same normals.
                float lambda_n = angular_load;
                if (mf_par != angular_load_parent) {{
                    lambda_n = s_lam_mf[mf_par];
                    for (int patch_row = (mf_meta.data[off_meta + mf_par * 4 + 3] >> {MF_META_ROW_TYPE_BITS});
                         patch_row >= 0 && patch_row != mf_par;
                         patch_row = (mf_meta.data[off_meta + patch_row * 4 + 3] >> {MF_META_ROW_TYPE_BITS}))
                        lambda_n += s_lam_mf[patch_row];
                }}
                angular_radius = fmaxf(mf_row_mu.data[off_mf + i] * lambda_n, 0.0f);
                // A zero bound with no carried impulse cannot change the velocity.
                if (angular_radius == 0.0f && s_lam_mf[i] == 0.0f && (mf_rt != {rolling} || s_lam_mf[i + 1] == 0.0f))
                    continue;
            }}"""
    update = f""" else if (mf_rt == {spin}) {{
                new_impulse = fminf(fmaxf(new_impulse, -angular_radius), angular_radius);
            }} else if (mf_rt == {rolling}) {{
                int sib = i + 1;
                int sib_mf6 = mf6_base + sib * 6;
                float2 pair = make_float2(0.0f, 0.0f);
                if (angular_radius > 0.0f) {{
                    float sibling_residual = 0.0f;
                    float cross = 0.0f;
                    if (lane < 6 && dof_a >= 0) {{
                        sibling_residual = mf_J_a.data[sib_mf6 + lane] * s_v[dof_a + lane];
                        cross = cur_Ja * mf_MiJt_a.data[sib_mf6 + lane];
                    }}
                    if (lane >= 6 && lane < 12 && dof_b >= 0) {{
                        sibling_residual = mf_J_b.data[sib_mf6 + lane - 6] * s_v[dof_b + lane - 6];
                        cross = cur_Jb * mf_MiJt_b.data[sib_mf6 + lane - 6];
                    }}
                    sibling_residual = warp_sum(sibling_residual) + __int_as_float(mf_meta.data[off_meta + sib * 4 + 2]);
                    cross = warp_sum(cross);
                    float inv_sib = __int_as_float(mf_meta.data[off_meta + sib * 4 + 1]);
                    pair = friction_pair_candidate(mf_diag > 0.0f ? 1.0f / mf_diag : 0.0f, cross,
                        inv_sib > 0.0f ? 1.0f / inv_sib : 0.0f, residual, sibling_residual, old_impulse,
                        s_lam_mf[sib], angular_radius, omega);
                }}
                float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                float scale = mag > angular_radius ? angular_radius / mag : 1.0f;
                new_impulse = pair.x * scale;
                float sib_delta = pair.y * scale - s_lam_mf[sib];
                __syncwarp();
                s_lam_mf[sib] = pair.y * scale;
                if (sib_delta != 0.0f) {{
                    iteration_changed = 1;
                    if (lane < 6 && dof_a >= 0) s_v[dof_a + lane] += mf_MiJt_a.data[sib_mf6 + lane] * sib_delta;
                    if (lane >= 6 && lane < 12 && dof_b >= 0)
                        s_v[dof_b + lane - 6] += mf_MiJt_b.data[sib_mf6 + lane - 6] * sib_delta;
                }}
            }}"""
    return skip, radius, update


def _check_condim_values(values: np.ndarray) -> None:
    """Reject a ``steel:condim`` other than the implemented 3, 4 and 6."""
    invalid = np.setdiff1d(values, (3, 4, 6))
    if invalid.size:
        raise ValueError(f"steel:condim must be 3, 4 or 6, got {int(invalid[0])}")


def _friction_enabled(model) -> np.ndarray:
    """Mark the shapes whose friction mode is not ``NONE``; a ``NONE`` shape contributes no angular coefficient."""
    if model.shape_material_friction_mode is None:
        return np.ones(model.shape_count, dtype=bool)
    return model.shape_material_friction_mode.numpy() != int(ShapeFrictionMode.NONE)


def _check_gated_coefficients(model, condim: np.ndarray) -> None:
    """Reject a negative or non-finite coefficient on a shape whose condim enables its row."""
    enabled = _friction_enabled(model)
    for name, array, gate in (
        ("shape_material_mu_torsional", model.shape_material_mu_torsional, 4),
        ("shape_material_mu_rolling", model.shape_material_mu_rolling, 6),
    ):
        values = array.numpy()[(condim >= gate) & enabled]
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"{name} must be finite and non-negative on shapes with steel:condim {gate} or above")


def _has_unsupplied_pair(
    model,
    requested: np.ndarray,
    on_route: np.ndarray,
    rows: np.ndarray,
    radius: np.ndarray,
    geometry: np.ndarray,
    rows_enabled: bool,
) -> bool:
    """Whether a candidate pair has a request that neither its rows nor a torsion radius supply.

    A radius supplies a pair off the free-body route whose shapes both have supported torsion ``geometry``. Without
    free-body rows a free-body pair, and a shape with no candidate pair, need the requesting shape's own radius, and
    a requesting shape whose radius no candidate pair can use also counts.
    """
    if not np.any(requested):
        return False
    # Category bits per shape: requested, on route, enables the row, has a torsion radius, supported torsion geometry.
    categories = (requested * 1 + on_route * 2 + rows * 4 + radius * 8 + geometry * 16).astype(np.int32)
    a, b = np.divmod(np.arange(1024), 32)
    patch = (((a | b) & 8) != 0) & (((a & b) & 16) != 0)
    req = ((a | b) & 1) != 0
    routed = ((a & b) & 2) != 0
    if rows_enabled:
        # Patch torsion skips free-body pairs, so a radius supplies only the other routes.
        unsupplied = req & ~np.where(routed, ((a | b) & 4) != 0, patch)
    else:
        unsupplied = np.where(routed, ((a & 9) == 1) | ((b & 9) == 1), req & ~patch)
    weights = unsupplied.astype(np.int64).reshape(32, 32)
    lone = requested & ~radius
    # A free-body shape's radius that no candidate pair can use: every pair it is in is on the free-body route.
    stranded = requested & radius & on_route
    authored, pairs = _shape_contact_pair_override(model)
    if authored:
        pairs = np.empty((0, 2), dtype=np.int32) if pairs is None else pairs.numpy().reshape((-1, 2))
        if np.any(weights[categories[pairs[:, 0]], categories[pairs[:, 1]]]):
            return True
    else:
        topology = _shape_contact_pair_topology(model)
        if topology.count_pairs(categories=categories, weights=weights).any():
            return True
        if rows_enabled or not np.any(lone | stranded):
            return False
        # Enumerate only the worlds of the shapes the pair count cannot settle.
        world = topology.shape_world
        pairs = topology.build_pairs(np.isin(world, np.unique(world[lone | stranded])) | (world < 0))
    if rows_enabled:
        return False
    paired = np.zeros(len(requested), dtype=bool)
    paired[pairs.ravel()] = True
    usable = np.zeros(len(requested), dtype=bool)
    off = ~(on_route[pairs[:, 0]] & on_route[pairs[:, 1]]) & geometry[pairs[:, 0]] & geometry[pairs[:, 1]]
    usable[pairs[off].ravel()] = True
    return bool(np.any(lone & ~paired) or np.any(stranded & paired & ~usable))


def _route_body_mask(solver) -> np.ndarray:
    """Mark each body on the free-body route on the host."""
    model = solver.model
    route = np.zeros(max(model.body_count, 1), dtype=bool)
    if model.body_count and solver._has_free_rigid_bodies:
        body_art = solver._body_to_articulation.numpy()[: model.body_count]
        response = solver._articulation_response_dof_count.numpy()
        free = solver._is_free_rigid.numpy()
        safe = np.maximum(body_art, 0)
        route[: model.body_count] = (body_art < 0) | (response[safe] == 0) | (free[safe] != 0)
    return route
