"""通用 LBM 边界标记和边界处理函数。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray

TYPE_F = 0
TYPE_S = 1 << 0
TYPE_E = 1 << 1
TYPE_X = 1 << 2
TYPE_Y = 1 << 3


@dataclass
class BoundaryArrays:
    flags: Array
    rho_boundary: Array
    ux_boundary: Array
    uy_boundary: Array
    rho_is_fixed: Array
    velocity_is_fixed: Array


def create_boundary_arrays(ny: int, nx: int, rho0: float) -> BoundaryArrays:
    """创建边界 flags 和 TYPE_E 所需的固定 rho/velocity 数组。"""
    shape = (ny, nx)
    return BoundaryArrays(
        flags=np.full(shape, TYPE_F, dtype=np.int32),
        rho_boundary=np.full(shape, rho0, dtype=float),
        ux_boundary=np.zeros(shape, dtype=float),
        uy_boundary=np.zeros(shape, dtype=float),
        rho_is_fixed=np.zeros(shape, dtype=bool),
        velocity_is_fixed=np.zeros(shape, dtype=bool),
    )


def apply_equilibrium_boundaries(
    f: Array,
    boundary: BoundaryArrays,
    equilibrium_func,
    macroscopic_func,
) -> Array:
    """对 TYPE_E 格点按固定密度或固定速度重建平衡态。"""
    out = f.copy()
    e_mask = (boundary.flags & TYPE_E) != 0
    if not np.any(e_mask):
        return out

    rho, u = macroscopic_func(out)
    rho_target = rho.copy()
    ux_target = u[..., 0].copy()
    uy_target = u[..., 1].copy()

    rho_fixed = e_mask & boundary.rho_is_fixed
    vel_fixed = e_mask & boundary.velocity_is_fixed
    rho_target[rho_fixed] = boundary.rho_boundary[rho_fixed]
    ux_target[vel_fixed] = boundary.ux_boundary[vel_fixed]
    uy_target[vel_fixed] = boundary.uy_boundary[vel_fixed]

    target_u = np.stack((ux_target[e_mask], uy_target[e_mask]), axis=-1)
    out[e_mask] = equilibrium_func(rho_target[e_mask], target_u)
    return out


def pull_stream_with_boundaries(
    f_post: Array,
    boundary: BoundaryArrays,
    c: Array,
    opposite: Array,
    periodic_x: bool,
    periodic_y: bool,
) -> Array:
    """通用 pull-streaming：periodic 方向用 modulo，solid 用 bounce-back。"""
    ny, nx = f_post.shape[:2]
    streamed = np.empty_like(f_post)
    solid = (boundary.flags & TYPE_S) != 0
    y_idx = np.arange(ny)
    x_idx = np.arange(nx)

    for i, (cx, cy) in enumerate(c):
        sx_raw = x_idx[None, :] - cx
        sy_raw = y_idx[:, None] - cy
        sx = np.mod(sx_raw, nx) if periodic_x else np.clip(sx_raw, 0, nx - 1)
        sy = np.mod(sy_raw, ny) if periodic_y else np.clip(sy_raw, 0, ny - 1)
        valid = np.ones((ny, nx), dtype=bool)
        if not periodic_x:
            valid &= (sx_raw >= 0) & (sx_raw < nx)
        if not periodic_y:
            valid &= (sy_raw >= 0) & (sy_raw < ny)

        candidate = f_post[sy, sx, i]
        source_solid = solid[sy, sx] & valid
        bounce = source_solid & ~solid
        streamed[..., i] = candidate
        streamed[bounce, i] = f_post[bounce, opposite[i]]

    return streamed
