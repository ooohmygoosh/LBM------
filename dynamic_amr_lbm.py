"""二维动态 block-AMR LBM 圆柱绕流原型。

这是研究用途的最小实现：D2Q9 BGK-LBM、两层 2:1 block-AMR、圆柱
bounce-back、动态重网格和 matplotlib 可视化辅助函数。代码优先保证
可读、可运行和可测试，不追求生产级 CFD 精度。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

import boundaries as boundary_ops
from boundaries import TYPE_S
from config_models import SimulationCase


Array = np.ndarray
BlockKey = tuple[int, int]

C = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=int,
)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=float)
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)
CS2 = 1.0 / 3.0


@dataclass
class FineBlock:
    """一个动态细化块，只永久保存内部有效细网格状态。"""

    block_x: int
    block_y: int
    f: Array
    solid_mask: Array
    keep_counter: int = 0
    highlight_created: int = 0
    highlight_removed: int = 0


@dataclass
class AMRConfig:
    """圆柱绕流和动态 AMR 的默认参数。"""

    nx_coarse: int = 320
    ny_coarse: int = 120
    cylinder_diameter: float = 20.0
    cylinder_center_x: float = 60.0
    u_in: float = 0.06
    inlet_perturbation: float = 1.0e-4
    reynolds: float = 100.0
    refinement_ratio: int = 2
    block_size: int = 8
    ghost_width: int = 2
    regrid_interval: int = 20
    refine_threshold: float = 0.18
    coarsen_threshold: float = 0.08
    coarsen_patience: int = 3
    mandatory_refine_distance_factor: float = 1.5
    max_active_blocks: int = 180
    inlet_block_buffer: int = 2
    outlet_block_buffer: int = 2
    tau_coarse_override: float | None = None
    case: SimulationCase | None = None
    boundary: object | None = None

    @property
    def cylinder_radius(self) -> float:
        return 0.5 * self.cylinder_diameter

    @property
    def cylinder_center_y(self) -> float:
        return 0.5 * self.ny_coarse

    @property
    def nu_lattice(self) -> float:
        return self.u_in * self.cylinder_diameter / self.reynolds

    @property
    def tau_coarse(self) -> float:
        if self.tau_coarse_override is not None:
            return self.tau_coarse_override
        return 0.5 + 3.0 * self.nu_lattice

    @property
    def tau_fine(self) -> float:
        return 0.5 + self.refinement_ratio * (self.tau_coarse - 0.5)

    @property
    def omega_coarse(self) -> float:
        return 1.0 / self.tau_coarse

    @property
    def omega_fine(self) -> float:
        return 1.0 / self.tau_fine

    @property
    def fine_size(self) -> int:
        return self.refinement_ratio * self.block_size

    @property
    def nblocks_x(self) -> int:
        return self.nx_coarse // self.block_size

    @property
    def nblocks_y(self) -> int:
        return self.ny_coarse // self.block_size


@dataclass
class DynamicAMRSimulation:
    """动态 AMR 圆柱绕流求解器状态。"""

    config: AMRConfig = field(default_factory=AMRConfig)
    coarse_f: Array = field(init=False)
    coarse_solid: Array = field(init=False)
    active_blocks: dict[BlockKey, FineBlock] = field(default_factory=dict)
    regrid_history: list[dict[str, float]] = field(default_factory=list)
    step_count: int = 0
    initial_composite_mass: float = field(init=False)

    def __post_init__(self) -> None:
        cfg = self.config
        if cfg.nx_coarse % cfg.block_size or cfg.ny_coarse % cfg.block_size:
            raise ValueError(
                "coarse domain must be divisible by block_size: "
                f"nx={cfg.nx_coarse}, ny={cfg.ny_coarse}, block_size={cfg.block_size}, "
                f"remainders=({cfg.nx_coarse % cfg.block_size}, {cfg.ny_coarse % cfg.block_size})"
            )
        rho = np.ones((cfg.ny_coarse, cfg.nx_coarse), dtype=float)
        u = np.zeros((cfg.ny_coarse, cfg.nx_coarse, 2), dtype=float)
        u[..., 0] = cfg.u_in
        self.coarse_solid = cylinder_solid_mask(
            cfg.nx_coarse,
            cfg.ny_coarse,
            cfg.cylinder_center_x,
            cfg.cylinder_center_y,
            cfg.cylinder_radius,
        )
        u[self.coarse_solid] = 0.0
        self.coarse_f = equilibrium(rho, u)
        self.coarse_f[self.coarse_solid] = equilibrium(
            np.ones(np.count_nonzero(self.coarse_solid)),
            np.zeros((np.count_nonzero(self.coarse_solid), 2)),
        )
        self.regrid(force=True)
        self.initial_composite_mass = composite_mass(self.coarse_f, self.coarse_solid, self.active_blocks, cfg)

    def step(self) -> None:
        """推进一个粗网格时间步，包含两个细网格子步和必要重网格。"""
        cfg = self.config
        coarse_old = self.coarse_f.copy()
        coarse_pred = advance_coarse_one_step(coarse_old, self.coarse_solid, cfg)

        fine_snapshot = copy_current_fine_states(self.active_blocks)
        for theta in (0.0, 0.5):
            ghosted = fill_all_fine_ghost_cells(
                self.active_blocks,
                fine_snapshot,
                coarse_old,
                coarse_pred,
                cfg,
                theta,
            )
            new_states = advance_all_fine_blocks_one_substep(ghosted, cfg)
            replace_all_fine_states_simultaneously(self.active_blocks, new_states)
            fine_snapshot = copy_current_fine_states(self.active_blocks)

        self.coarse_f = restrict_all_fine_blocks_to_coarse(self.active_blocks, coarse_pred, cfg)
        self.step_count += 1
        if self.step_count % cfg.regrid_interval == 0:
            self.regrid(force=False)

    def regrid(self, force: bool = False, eta_override: Array | None = None) -> None:
        """在同步时刻执行动态创建、保留和删除细网格块。"""
        cfg = self.config
        if eta_override is None:
            if cfg.case is not None:
                eta = cfg.case.hooks.refinement_indicator(self, 0)
            else:
                eta = compute_refinement_indicator(self.coarse_f, self.coarse_solid, cfg)
        else:
            eta = eta_override
        scores = block_scores(eta, cfg)
        desired, mandatory = select_blocks_to_refine(scores, cfg)

        retained: dict[BlockKey, FineBlock] = {}
        removed: list[BlockKey] = []
        created: list[BlockKey] = []
        candidate_keys = set(desired) | set(self.active_blocks)
        limited_desired = limit_active_blocks(desired, mandatory, scores, cfg)

        for key in sorted(candidate_keys):
            block = self.active_blocks.get(key)
            score = scores[key[1], key[0]]
            must_keep = key in limited_desired
            if block is None:
                if must_keep:
                    retained[key] = initialize_fine_block_from_coarse(self.coarse_f, self.coarse_solid, key, cfg)
                    retained[key].highlight_created = 1
                    created.append(key)
                continue

            if force or must_keep or score > cfg.coarsen_threshold:
                block.keep_counter = 0
                retained[key] = block
                continue

            block.keep_counter += 1
            if block.keep_counter >= cfg.coarsen_patience:
                removed.append(key)
            else:
                retained[key] = block

        if len(retained) > cfg.max_active_blocks:
            retained_keys = limit_active_blocks(set(retained), mandatory & set(retained), scores, cfg)
            overflow = sorted(set(retained) - retained_keys)
            removed.extend(overflow)
            retained = {key: retained[key] for key in retained_keys}

        old_mass = composite_mass(self.coarse_f, self.coarse_solid, self.active_blocks, cfg)
        self.active_blocks = retained
        new_mass = composite_mass(self.coarse_f, self.coarse_solid, self.active_blocks, cfg)
        event = {
            "step": float(self.step_count),
            "created_blocks": float(len(created)),
            "removed_blocks": float(len(removed)),
            "retained_blocks": float(len(retained) - len(created)),
            "active_blocks": float(len(retained)),
            "leaf_cell_count": float(leaf_cell_count(retained, cfg)),
            "refinement_ratio_vs_uniform_fine": float(refinement_saving_vs_full_fine(retained, cfg)),
            "mass_delta": float(abs(new_mass - old_mass)),
        }
        self.regrid_history.append(event)
        print(
            f"[regrid step={self.step_count:05d}] "
            f"created={len(created)} removed={len(removed)} "
            f"retained={int(event['retained_blocks'])} active={len(retained)} "
            f"leaf_cells={int(event['leaf_cell_count'])} "
            f"saving_vs_full_fine={event['refinement_ratio_vs_uniform_fine']:.3f}"
        )

    def mass_drift(self) -> float:
        """返回当前组合网格相对质量漂移。"""
        current = composite_mass(self.coarse_f, self.coarse_solid, self.active_blocks, self.config)
        return abs(current - self.initial_composite_mass) / max(abs(self.initial_composite_mass), 1.0e-30)


class DynamicAMRLBMSolver(DynamicAMRSimulation):
    """case-driven 动态 AMR-LBM solver。

    几何、边界、初值和细化指标都来自 `SimulationCase`，solver 核心不导入
    具体 case 文件。
    """

    def __init__(self, case: SimulationCase):
        self.case = case
        self.config = config_from_case(case)
        cfg = self.config
        if cfg.nx_coarse % cfg.block_size or cfg.ny_coarse % cfg.block_size:
            raise ValueError(
                "domain size must be divisible by AMR block_size: "
                f"nx={cfg.nx_coarse}, ny={cfg.ny_coarse}, block_size={cfg.block_size}, "
                f"remainders=({cfg.nx_coarse % cfg.block_size}, {cfg.ny_coarse % cfg.block_size})"
            )

        yy, xx = np.indices((cfg.ny_coarse, cfg.nx_coarse))
        x = xx + 0.5
        y = yy + 0.5
        rho, ux, uy = case.hooks.initialize_macroscopic(x, y)
        velocity = np.stack((ux, uy), axis=-1)

        boundary = boundary_ops.create_boundary_arrays(cfg.ny_coarse, cfg.nx_coarse, case.physics.rho0)
        case.hooks.configure_boundary_flags(
            x,
            y,
            boundary.flags,
            boundary.rho_boundary,
            boundary.ux_boundary,
            boundary.uy_boundary,
            boundary.rho_is_fixed,
            boundary.velocity_is_fixed,
            case.runtime.boundary_mode,
        )
        cfg.boundary = boundary
        self.coarse_solid = (boundary.flags & TYPE_S) != 0
        velocity[self.coarse_solid] = 0.0
        self.coarse_f = equilibrium(rho, velocity)
        if np.any(self.coarse_solid):
            self.coarse_f[self.coarse_solid] = equilibrium(
                np.ones(np.count_nonzero(self.coarse_solid)),
                np.zeros((np.count_nonzero(self.coarse_solid), 2)),
            )
        self.active_blocks = {}
        self.regrid_history = []
        self.step_count = 0
        self.mesh_revision = 0
        self.regrid(force=True)
        self.initial_composite_mass = composite_mass(self.coarse_f, self.coarse_solid, self.active_blocks, cfg)

    def regrid(self, force: bool = False, eta_override: Array | None = None) -> None:
        super().regrid(force=force, eta_override=eta_override)
        self.mesh_revision = getattr(self, "mesh_revision", 0) + 1

    def reset(self) -> None:
        """按原始 case 重新初始化 solver。"""
        self.__init__(self.case)

    def macroscopic_level(self, level: int) -> tuple[Array, Array, Array]:
        """case hook 使用的层级宏观量接口。当前只暴露 L0 coarse。"""
        if level != 0:
            raise ValueError("this prototype exposes only level 0 indicator fields")
        rho, u = macroscopic(self.coarse_f, self.coarse_solid)
        return rho, u[..., 0], u[..., 1]

    def compute_vorticity_level(self, level: int, ux: Array, uy: Array) -> Array:
        """case hook 使用的层级涡量接口。"""
        if level != 0:
            raise ValueError("this prototype exposes only level 0 vorticity")
        return compute_vorticity(np.stack((ux, uy), axis=-1))

    def distribution_level(self, level: int) -> Array:
        """case hook 使用的层级分布函数接口。"""
        if level != 0:
            raise ValueError("this prototype exposes only level 0 distributions")
        return self.coarse_f

    def equilibrium(self, rho: Array, ux: Array, uy: Array) -> Array:
        """case hook 使用的平衡态接口。"""
        return equilibrium(rho, np.stack((ux, uy), axis=-1))


def config_from_case(case: SimulationCase) -> AMRConfig:
    """将外部 SimulationCase 映射到 solver 内部轻量配置。"""
    physics = case.physics
    tau = physics.tau_coarse
    if tau is None:
        nu = physics.u_in * physics.reference_length / physics.reynolds
        tau = 0.5 + 3.0 * nu
    return AMRConfig(
        nx_coarse=case.domain.nx,
        ny_coarse=case.domain.ny,
        cylinder_diameter=physics.reference_length,
        cylinder_center_x=0.0,
        u_in=physics.u_in,
        reynolds=physics.reynolds,
        refinement_ratio=case.amr.refinement_ratio,
        block_size=case.amr.block_size,
        ghost_width=case.amr.ghost_width,
        regrid_interval=case.amr.regrid_interval,
        refine_threshold=case.amr.refine_threshold,
        coarsen_threshold=case.amr.coarsen_threshold,
        coarsen_patience=case.amr.coarsen_patience,
        mandatory_refine_distance_factor=1.0,
        max_active_blocks=case.amr.max_active_blocks,
        inlet_block_buffer=case.amr.boundary_exclusion_blocks,
        outlet_block_buffer=case.amr.boundary_exclusion_blocks,
        tau_coarse_override=tau,
        case=case,
    )


def equilibrium(rho: Array, velocity: Array) -> Array:
    """计算 D2Q9 平衡分布函数。"""
    rho_arr = np.asarray(rho, dtype=float)
    u = np.asarray(velocity, dtype=float)
    cu = u[..., 0, None] * C[:, 0] + u[..., 1, None] * C[:, 1]
    uu = np.sum(u * u, axis=-1, keepdims=True)
    return W * rho_arr[..., None] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu)


def macroscopic(f: Array, solid_mask: Array | None = None) -> tuple[Array, Array]:
    """由分布函数计算 rho 和速度；solid 格点速度置零。"""
    rho = np.sum(f, axis=-1)
    rhoux = np.tensordot(f, C[:, 0], axes=([-1], [0]))
    rhouy = np.tensordot(f, C[:, 1], axes=([-1], [0]))
    u = np.zeros(f.shape[:-1] + (2,), dtype=float)
    np.divide(rhoux, rho, out=u[..., 0], where=rho != 0.0)
    np.divide(rhouy, rho, out=u[..., 1], where=rho != 0.0)
    if solid_mask is not None:
        u[solid_mask] = 0.0
    return rho, u


def project_nonequilibrium(fneq: Array) -> Array:
    """投影非平衡分量，使质量矩和动量矩严格接近零。"""
    m0 = np.sum(fneq, axis=-1, keepdims=True)
    mx = np.tensordot(fneq, C[:, 0], axes=([-1], [0]))[..., None]
    my = np.tensordot(fneq, C[:, 1], axes=([-1], [0]))[..., None]
    return fneq - W * m0 - 3.0 * W * (C[:, 0] * mx + C[:, 1] * my)


def collide(f: Array, tau: float, solid_mask: Array | None = None) -> Array:
    """执行 BGK 碰撞；solid 格点保持静止平衡态。"""
    rho, u = macroscopic(f, solid_mask)
    feq = equilibrium(rho, u)
    out = f - (1.0 / tau) * (f - feq)
    if solid_mask is not None and np.any(solid_mask):
        out[solid_mask] = equilibrium(np.ones(np.count_nonzero(solid_mask)), np.zeros((np.count_nonzero(solid_mask), 2)))
    return out


def pull_stream_with_boundaries(f_post: Array, solid_mask: Array, cfg: AMRConfig) -> Array:
    """粗网格 pull-streaming，含 x 入口/出口、y 周期和 solid bounce-back。"""
    if cfg.case is not None and cfg.boundary is not None:
        streamed = boundary_ops.pull_stream_with_boundaries(
            f_post,
            cfg.boundary,
            C,
            OPPOSITE,
            cfg.case.domain.periodic_x,
            cfg.case.domain.periodic_y,
        )
        streamed = boundary_ops.apply_equilibrium_boundaries(streamed, cfg.boundary, equilibrium, macroscopic)
        if np.any(solid_mask):
            streamed[solid_mask] = equilibrium(
                np.ones(np.count_nonzero(solid_mask)),
                np.zeros((np.count_nonzero(solid_mask), 2)),
            )
        return streamed

    ny, nx = f_post.shape[:2]
    streamed = np.empty_like(f_post)
    y_idx = np.arange(ny)
    x_idx = np.arange(nx)
    for i, (cx, cy) in enumerate(C):
        sx = x_idx[None, :] - cx
        sy = (y_idx[:, None] - cy) % ny
        valid_x = (sx >= 0) & (sx < nx)
        sx_clip = np.clip(sx, 0, nx - 1)
        candidate = f_post[sy, sx_clip, i]
        source_solid = solid_mask[sy, sx_clip] & valid_x
        bounce = source_solid & ~solid_mask
        streamed[..., i] = candidate
        streamed[bounce, i] = f_post[bounce, OPPOSITE[i]]

    return apply_flow_boundaries(streamed, solid_mask, cfg)


def apply_flow_boundaries(f: Array, solid_mask: Array, cfg: AMRConfig) -> Array:
    """施加固定速度入口、一阶零梯度出口和 solid 静止状态。"""
    out = f.copy()
    ny = out.shape[0]
    y = np.arange(ny, dtype=float) + 0.5
    u_in = np.zeros((ny, 2), dtype=float)
    u_in[:, 0] = cfg.u_in
    u_in[:, 1] = cfg.inlet_perturbation * np.sin(2.0 * np.pi * y / ny)
    out[:, 0, :] = equilibrium(np.ones(ny), u_in)
    out[:, -1, :] = out[:, -2, :]
    if np.any(solid_mask):
        out[solid_mask] = equilibrium(np.ones(np.count_nonzero(solid_mask)), np.zeros((np.count_nonzero(solid_mask), 2)))
    return out


def advance_coarse_one_step(coarse_f: Array, solid_mask: Array, cfg: AMRConfig) -> Array:
    """粗网格推进一个时间步。"""
    return pull_stream_with_boundaries(collide(coarse_f, cfg.tau_coarse, solid_mask), solid_mask, cfg)


def bilinear_sample_coarse(field: Array, x: Array, y: Array) -> Array:
    """在 cell-centered 粗网格上双线性插值；x clamp，y 周期。"""
    values = np.asarray(field, dtype=float)
    ny, nx = values.shape[:2]
    gx = np.asarray(x, dtype=float) - 0.5
    gy = np.asarray(y, dtype=float) - 0.5
    i0_raw = np.floor(gx).astype(int)
    j0_raw = np.floor(gy).astype(int)
    tx = gx - i0_raw
    ty = gy - j0_raw
    i0 = np.clip(i0_raw, 0, nx - 1)
    i1 = np.clip(i0_raw + 1, 0, nx - 1)
    j0 = np.mod(j0_raw, ny)
    j1 = np.mod(j0_raw + 1, ny)
    f00 = values[j0, i0]
    f10 = values[j0, i1]
    f01 = values[j1, i0]
    f11 = values[j1, i1]
    while tx.ndim < f00.ndim:
        tx = tx[..., None]
        ty = ty[..., None]
    return (1.0 - tx) * (1.0 - ty) * f00 + tx * (1.0 - ty) * f10 + (1.0 - tx) * ty * f01 + tx * ty * f11


def initialize_fine_block_from_coarse(coarse_f: Array, coarse_solid: Array, key: BlockKey, cfg: AMRConfig) -> FineBlock:
    """从粗网格守恒重构新增 FineBlock。"""
    bx, by = key
    fs = cfg.fine_size
    rr = cfg.refinement_ratio
    yy, xx = np.indices((fs, fs))
    x = bx * cfg.block_size + (xx + 0.5) / rr
    y = by * cfg.block_size + (yy + 0.5) / rr
    rho_c, u_c = macroscopic(coarse_f, coarse_solid)
    feq_c = equilibrium(rho_c, u_c)
    fneq_c = coarse_f - feq_c
    rho = bilinear_sample_coarse(rho_c, x, y)
    rhoux = bilinear_sample_coarse(rho_c * u_c[..., 0], x, y)
    rhouy = bilinear_sample_coarse(rho_c * u_c[..., 1], x, y)
    fneq = bilinear_sample_coarse(fneq_c, x, y)

    rho, rhoux, rhouy = enforce_parent_conservation(rho, rhoux, rhouy, rho_c, u_c, key, cfg)
    u = np.stack((rhoux / rho, rhouy / rho), axis=-1)
    fneq = project_nonequilibrium(fneq)
    scale = cfg.omega_coarse / (cfg.refinement_ratio * cfg.omega_fine)
    f = equilibrium(rho, u) + scale * fneq
    solid = fine_solid_mask_for_block(key, cfg, include_ghost=False)
    if np.any(solid):
        f[solid] = equilibrium(np.ones(np.count_nonzero(solid)), np.zeros((np.count_nonzero(solid), 2)))
    return FineBlock(bx, by, f, solid)


def enforce_parent_conservation(
    rho: Array,
    rhoux: Array,
    rhouy: Array,
    rho_c: Array,
    u_c: Array,
    key: BlockKey,
    cfg: AMRConfig,
) -> tuple[Array, Array, Array]:
    """让每个 coarse parent 的 2x2 children 平均守恒。"""
    rr = cfg.refinement_ratio
    bx, by = key
    rho_out = rho.copy()
    rhoux_out = rhoux.copy()
    rhouy_out = rhouy.copy()
    for jc in range(cfg.block_size):
        for ic in range(cfg.block_size):
            ys = slice(jc * rr, (jc + 1) * rr)
            xs = slice(ic * rr, (ic + 1) * rr)
            cy = by * cfg.block_size + jc
            cx = bx * cfg.block_size + ic
            targets = (
                rho_c[cy, cx],
                rho_c[cy, cx] * u_c[cy, cx, 0],
                rho_c[cy, cx] * u_c[cy, cx, 1],
            )
            arrays = (rho_out, rhoux_out, rhouy_out)
            for arr, target in zip(arrays, targets):
                arr[ys, xs] += target - np.mean(arr[ys, xs])
    return rho_out, rhoux_out, rhouy_out


def fill_all_fine_ghost_cells(
    active_blocks: dict[BlockKey, FineBlock],
    fine_snapshot: dict[BlockKey, Array],
    coarse_old: Array,
    coarse_pred: Array,
    cfg: AMRConfig,
    theta: float,
) -> dict[BlockKey, tuple[Array, Array]]:
    """为所有 FineBlock 创建临时 ghost 扩展数组。"""
    rho_old, rhoux_old, rhouy_old, fneq_old = macro_and_fneq(coarse_old)
    rho_pred, rhoux_pred, rhouy_pred, fneq_pred = macro_and_fneq(coarse_pred)
    rho_c = (1.0 - theta) * rho_old + theta * rho_pred
    rhoux_c = (1.0 - theta) * rhoux_old + theta * rhoux_pred
    rhouy_c = (1.0 - theta) * rhouy_old + theta * rhouy_pred
    fneq_c = (1.0 - theta) * fneq_old + theta * fneq_pred
    out: dict[BlockKey, tuple[Array, Array]] = {}
    for key, block in active_blocks.items():
        out[key] = fill_one_fine_ghost_block(block, fine_snapshot, rho_c, rhoux_c, rhouy_c, fneq_c, cfg)
    return out


def fill_one_fine_ghost_block(
    block: FineBlock,
    fine_snapshot: dict[BlockKey, Array],
    rho_c: Array,
    rhoux_c: Array,
    rhouy_c: Array,
    fneq_c: Array,
    cfg: AMRConfig,
) -> tuple[Array, Array]:
    """按 fine 邻居优先、coarse 插值兜底的规则填充单个块 ghost。"""
    fs = cfg.fine_size
    gw = cfg.ghost_width
    rr = cfg.refinement_ratio
    ext_shape = (fs + 2 * gw, fs + 2 * gw)
    f_ext = np.empty(ext_shape + (9,), dtype=float)
    solid_ext = fine_solid_mask_for_block((block.block_x, block.block_y), cfg, include_ghost=True)
    f_ext[gw : gw + fs, gw : gw + fs] = fine_snapshot[(block.block_x, block.block_y)]
    yy, xx = np.indices(ext_shape)
    interior = (xx >= gw) & (xx < gw + fs) & (yy >= gw) & (yy < gw + fs)
    ghost = ~interior
    x = block.block_x * cfg.block_size + (xx[ghost] - gw + 0.5) / rr
    y = block.block_y * cfg.block_size + (yy[ghost] - gw + 0.5) / rr

    filled = np.zeros(np.count_nonzero(ghost), dtype=bool)
    f_values = np.empty((np.count_nonzero(ghost), 9), dtype=float)
    for n, (xp, yp) in enumerate(zip(x, y)):
        copied = sample_fine_snapshot_at(float(xp), float(yp), fine_snapshot, cfg)
        if copied is not None:
            f_values[n] = copied
            filled[n] = True

    if np.any(~filled):
        xs = x[~filled]
        ys = y[~filled]
        rho = bilinear_sample_coarse(rho_c, xs, ys)
        rhoux = bilinear_sample_coarse(rhoux_c, xs, ys)
        rhouy = bilinear_sample_coarse(rhouy_c, xs, ys)
        fneq = project_nonequilibrium(bilinear_sample_coarse(fneq_c, xs, ys))
        u = np.stack((rhoux / rho, rhouy / rho), axis=-1)
        scale = cfg.omega_coarse / (cfg.refinement_ratio * cfg.omega_fine)
        f_values[~filled] = equilibrium(rho, u) + scale * fneq

    f_ext[ghost] = f_values
    if np.any(solid_ext):
        f_ext[solid_ext] = equilibrium(np.ones(np.count_nonzero(solid_ext)), np.zeros((np.count_nonzero(solid_ext), 2)))
    return f_ext, solid_ext


def sample_fine_snapshot_at(x: float, y: float, fine_snapshot: dict[BlockKey, Array], cfg: AMRConfig) -> Array | None:
    """如果物理坐标位于某个 FineBlock 内部，则直接复制其 fine 分布。"""
    if x < 0.0 or x >= cfg.nx_coarse:
        return None
    y_wrapped = y % cfg.ny_coarse
    bx = int(np.floor(x / cfg.block_size))
    by = int(np.floor(y_wrapped / cfg.block_size))
    key = (bx, by)
    f = fine_snapshot.get(key)
    if f is None:
        return None
    ix = int(np.floor((x - bx * cfg.block_size) * cfg.refinement_ratio))
    iy = int(np.floor((y_wrapped - by * cfg.block_size) * cfg.refinement_ratio))
    if 0 <= ix < cfg.fine_size and 0 <= iy < cfg.fine_size:
        return f[iy, ix].copy()
    return None


def advance_all_fine_blocks_one_substep(ghosted: dict[BlockKey, tuple[Array, Array]], cfg: AMRConfig) -> dict[BlockKey, Array]:
    """所有 FineBlock 同步推进一个细网格子步。"""
    new_states: dict[BlockKey, Array] = {}
    fs = cfg.fine_size
    gw = cfg.ghost_width
    for key, (f_ext, solid_ext) in ghosted.items():
        f_post = collide(f_ext, cfg.tau_fine, solid_ext)
        out = np.empty((fs, fs, 9), dtype=float)
        solid_int = solid_ext[gw : gw + fs, gw : gw + fs]
        for i, (cx, cy) in enumerate(C):
            y_dst = slice(gw, gw + fs)
            x_dst = slice(gw, gw + fs)
            y_src = slice(gw - cy, gw + fs - cy)
            x_src = slice(gw - cx, gw + fs - cx)
            source_solid = solid_ext[y_src, x_src]
            value = f_post[y_src, x_src, i].copy()
            bounce = source_solid & ~solid_int
            value[bounce] = f_post[y_dst, x_dst, OPPOSITE[i]][bounce]
            out[..., i] = value
        if np.any(solid_int):
            out[solid_int] = equilibrium(np.ones(np.count_nonzero(solid_int)), np.zeros((np.count_nonzero(solid_int), 2)))
        new_states[key] = out
    return new_states


def replace_all_fine_states_simultaneously(active_blocks: dict[BlockKey, FineBlock], new_states: dict[BlockKey, Array]) -> None:
    """同步替换所有细网格状态，避免逐块顺序依赖。"""
    for key, f in new_states.items():
        active_blocks[key].f = f


def restrict_all_fine_blocks_to_coarse(active_blocks: dict[BlockKey, FineBlock], coarse_pred: Array, cfg: AMRConfig) -> Array:
    """将所有 FineBlock 限制回 coarse_pred。"""
    coarse = coarse_pred.copy()
    rr = cfg.refinement_ratio
    for key, block in active_blocks.items():
        rho_f, u_f = macroscopic(block.f, block.solid_mask)
        feq_f = equilibrium(rho_f, u_f)
        fneq_f = block.f - feq_f
        for jc in range(cfg.block_size):
            for ic in range(cfg.block_size):
                ys = slice(jc * rr, (jc + 1) * rr)
                xs = slice(ic * rr, (ic + 1) * rr)
                cy = block.block_y * cfg.block_size + jc
                cx = block.block_x * cfg.block_size + ic
                solid_children = block.solid_mask[ys, xs]
                if np.all(solid_children):
                    continue
                fluid = ~solid_children
                rho_bar = float(np.mean(rho_f[ys, xs][fluid]))
                rhoux_bar = float(np.mean((rho_f[ys, xs] * u_f[ys, xs, 0])[fluid]))
                rhouy_bar = float(np.mean((rho_f[ys, xs] * u_f[ys, xs, 1])[fluid]))
                fneq_bar = np.mean(fneq_f[ys, xs][fluid], axis=0)
                fneq_bar = project_nonequilibrium(fneq_bar)
                u_bar = np.array([rhoux_bar / rho_bar, rhouy_bar / rho_bar])
                scale = cfg.refinement_ratio * cfg.omega_fine / cfg.omega_coarse
                coarse[cy, cx] = equilibrium(np.array(rho_bar), u_bar) + scale * fneq_bar
    return coarse


def copy_current_fine_states(active_blocks: dict[BlockKey, FineBlock]) -> dict[BlockKey, Array]:
    """复制当前所有 FineBlock 状态作为 ghost 填充 snapshot。"""
    return {key: block.f.copy() for key, block in active_blocks.items()}


def macro_and_fneq(f: Array) -> tuple[Array, Array, Array, Array]:
    """返回 rho、rho*ux、rho*uy 和 fneq。"""
    rho, u = macroscopic(f)
    feq = equilibrium(rho, u)
    return rho, rho * u[..., 0], rho * u[..., 1], f - feq


def compute_vorticity(velocity: Array) -> Array:
    """计算涡量，y 方向周期，x 边缘使用单边差分。"""
    u = velocity
    dvdx = np.empty(u.shape[:2], dtype=float)
    dvdx[:, 1:-1] = 0.5 * (u[:, 2:, 1] - u[:, :-2, 1])
    dvdx[:, 0] = u[:, 1, 1] - u[:, 0, 1]
    dvdx[:, -1] = u[:, -1, 1] - u[:, -2, 1]
    dudy = 0.5 * (np.roll(u[..., 0], -1, axis=0) - np.roll(u[..., 0], 1, axis=0))
    return dvdx - dudy


def compute_refinement_indicator(coarse_f: Array, solid_mask: Array, cfg: AMRConfig) -> Array:
    """基于涡量和非平衡强度计算无量纲细化指标 eta。"""
    if cfg.case is not None:
        raise RuntimeError("case-driven solver computes eta through case.hooks.refinement_indicator")
    rho, u = macroscopic(coarse_f, solid_mask)
    vort = compute_vorticity(u)
    fneq = coarse_f - equilibrium(rho, u)
    neq = np.sqrt(np.sum(fneq * fneq, axis=-1)) / np.maximum(rho, 1.0e-12)
    eta = np.abs(vort) * cfg.cylinder_diameter / cfg.u_in
    eta += 0.20 * neq / max(float(np.mean(neq[~solid_mask])), 1.0e-12)
    eta[solid_mask] = np.max(eta[~solid_mask]) if np.any(~solid_mask) else 0.0
    return smooth3x3(eta)


def smooth3x3(field: Array) -> Array:
    """一次 3x3 平滑，y 周期，x 方向 clamp。"""
    padded = np.pad(field, ((1, 1), (1, 1)), mode="edge")
    padded[0, 1:-1] = field[-1]
    padded[-1, 1:-1] = field[0]
    out = np.zeros_like(field)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy : dy + field.shape[0], dx : dx + field.shape[1]]
    return out / 9.0


def block_scores(eta: Array, cfg: AMRConfig) -> Array:
    """每个 coarse block 取块内 eta 最大值作为 score。"""
    scores = np.zeros((cfg.nblocks_y, cfg.nblocks_x), dtype=float)
    for by in range(cfg.nblocks_y):
        for bx in range(cfg.nblocks_x):
            y = slice(by * cfg.block_size, (by + 1) * cfg.block_size)
            x = slice(bx * cfg.block_size, (bx + 1) * cfg.block_size)
            scores[by, bx] = float(np.max(eta[y, x]))
    return scores


def select_blocks_to_refine(scores: Array, cfg: AMRConfig) -> tuple[set[BlockKey], set[BlockKey]]:
    """按阈值、圆柱强制细化和 buffer 选择目标细化块。"""
    desired: set[BlockKey] = set()
    mandatory: set[BlockKey] = set()
    for by in range(cfg.nblocks_y):
        for bx in range(cfg.nblocks_x):
            if is_forbidden_block(bx, cfg):
                continue
            key = (bx, by)
            if scores[by, bx] >= cfg.refine_threshold:
                desired.add(key)
            if block_is_mandatory(bx, by, cfg):
                desired.add(key)
                mandatory.add(key)

    buffered = set(desired)
    for bx, by in desired:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nbx = bx + dx
                nby = (by + dy) % cfg.nblocks_y
                if 0 <= nbx < cfg.nblocks_x and not is_forbidden_block(nbx, cfg):
                    buffered.add((nbx, nby))
    return buffered, mandatory


def is_forbidden_block(bx: int, cfg: AMRConfig) -> bool:
    """入口和出口附近保留粗网格缓冲区。"""
    return bx < cfg.inlet_block_buffer or bx >= cfg.nblocks_x - cfg.outlet_block_buffer


def block_is_mandatory(bx: int, by: int, cfg: AMRConfig) -> bool:
    """通过 case hook 或旧圆柱逻辑判断是否强制细化。"""
    if cfg.case is not None:
        x = (bx + 0.5) * cfg.block_size
        y = (by + 0.5) * cfg.block_size
        return bool(cfg.case.hooks.mandatory_refinement(x, y, 1))
    return block_is_near_cylinder(bx, by, cfg)


def block_is_near_cylinder(bx: int, by: int, cfg: AMRConfig) -> bool:
    """判断 coarse block 中心是否位于圆柱强制细化距离内。"""
    x = (bx + 0.5) * cfg.block_size
    y = (by + 0.5) * cfg.block_size
    dist = np.hypot(x - cfg.cylinder_center_x, y - cfg.cylinder_center_y)
    surface_distance = abs(dist - cfg.cylinder_radius)
    return surface_distance < cfg.mandatory_refine_distance_factor * cfg.cylinder_diameter


def limit_active_blocks(desired: set[BlockKey], mandatory: set[BlockKey], scores: Array, cfg: AMRConfig) -> set[BlockKey]:
    """超过 max_active_blocks 时优先保留圆柱强制块和高 score 块。"""
    if len(desired) <= cfg.max_active_blocks:
        return desired
    if len(mandatory) >= cfg.max_active_blocks:
        keep = set(sorted(mandatory, key=lambda k: scores[k[1], k[0]], reverse=True)[: cfg.max_active_blocks])
        print(f"[warning] mandatory block candidates exceeded limit; keeping {len(keep)} blocks")
        return keep
    remaining = sorted(desired - mandatory, key=lambda k: scores[k[1], k[0]], reverse=True)
    keep = set(mandatory)
    for key in remaining:
        if len(keep) >= cfg.max_active_blocks:
            break
        keep.add(key)
    print(f"[warning] active block candidates exceeded limit; keeping {len(keep)} blocks")
    return keep


def composite_mass(coarse_f: Array, coarse_solid: Array, active_blocks: dict[BlockKey, FineBlock], cfg: AMRConfig) -> float:
    """组合网格质量，覆盖区只统计 fine，solid 不参与统计。"""
    rho_c, _ = macroscopic(coarse_f, coarse_solid)
    covered = np.zeros(coarse_solid.shape, dtype=bool)
    for block in active_blocks.values():
        y = slice(block.block_y * cfg.block_size, (block.block_y + 1) * cfg.block_size)
        x = slice(block.block_x * cfg.block_size, (block.block_x + 1) * cfg.block_size)
        covered[y, x] = True
    coarse_fluid = (~coarse_solid) & (~covered)
    mass = float(np.sum(rho_c[coarse_fluid]))
    for block in active_blocks.values():
        rho_f, _ = macroscopic(block.f, block.solid_mask)
        mass += float(np.sum(rho_f[~block.solid_mask]) / cfg.refinement_ratio**2)
    return mass


def build_composite_render_field(
    coarse_f: Array,
    coarse_solid: Array,
    active_blocks: dict[BlockKey, FineBlock],
    cfg: AMRConfig,
) -> tuple[Array, Array]:
    """构建全局 fine 分辨率的组合涡量场和 solid mask。"""
    rr = cfg.refinement_ratio
    _, u_c = macroscopic(coarse_f, coarse_solid)
    render_u = np.repeat(np.repeat(u_c, rr, axis=0), rr, axis=1)
    render_solid = np.repeat(np.repeat(coarse_solid, rr, axis=0), rr, axis=1)
    for block in active_blocks.values():
        _, u_f = macroscopic(block.f, block.solid_mask)
        y0 = block.block_y * cfg.block_size * rr
        x0 = block.block_x * cfg.block_size * rr
        render_u[y0 : y0 + cfg.fine_size, x0 : x0 + cfg.fine_size] = u_f
        render_solid[y0 : y0 + cfg.fine_size, x0 : x0 + cfg.fine_size] = block.solid_mask
    vort = compute_vorticity(render_u) * rr
    vort[render_solid] = np.nan
    return vort, render_solid


def build_leaf_grid_line_segments(
    active_blocks: dict[BlockKey, FineBlock],
    cfg: AMRConfig,
    include_coarse: bool = True,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """生成 coarse 网格线和细化块叶子网格线段，用于 LineCollection。"""
    coarse_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    fine_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if include_coarse:
        for x in range(0, cfg.nx_coarse + 1, cfg.block_size):
            coarse_segments.append(((float(x), 0.0), (float(x), float(cfg.ny_coarse))))
        for y in range(0, cfg.ny_coarse + 1, cfg.block_size):
            coarse_segments.append(((0.0, float(y)), (float(cfg.nx_coarse), float(y))))

    dx = 1.0 / cfg.refinement_ratio
    for block in active_blocks.values():
        x0 = block.block_x * cfg.block_size
        y0 = block.block_y * cfg.block_size
        x1 = x0 + cfg.block_size
        y1 = y0 + cfg.block_size
        for k in range(cfg.fine_size + 1):
            x = x0 + k * dx
            y = y0 + k * dx
            fine_segments.append(((x, y0), (x, y1)))
            fine_segments.append(((x0, y), (x1, y)))
    return coarse_segments, fine_segments


def run_cylinder_demo(
    steps: int = 1000,
    live: bool = False,
    plot_interval: int = 10,
    regrid_interval: int = 20,
    save_final: str | Path | None = None,
    save_snapshots: bool = False,
    no_coarse_grid_lines: bool = False,
    max_active_blocks: int = 180,
) -> DynamicAMRSimulation:
    """运行动态 AMR 圆柱绕流 demo，可选实时窗口或无窗口保存最终图。"""
    cfg = AMRConfig(regrid_interval=regrid_interval, max_active_blocks=max_active_blocks)
    sim = DynamicAMRSimulation(cfg)
    if live:
        run_live_visualization(sim, steps, plot_interval, no_coarse_grid_lines, save_snapshots)
    else:
        for _ in range(steps):
            sim.step()
            if not np.isfinite(sim.coarse_f).all():
                raise FloatingPointError("coarse state contains NaN or Inf")
        if save_final:
            save_composite_figure(sim, save_final, no_coarse_grid_lines)
    return sim


def save_composite_figure(sim: DynamicAMRSimulation, path: str | Path, no_coarse_grid_lines: bool = False) -> None:
    """保存一张组合涡量、圆柱和动态网格线图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    cfg = sim.config
    vort, _ = build_composite_render_field(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
    fig, ax = plt.subplots(figsize=(11, 4), dpi=150)
    vmax = np.nanpercentile(np.abs(vort), 98)
    vmax = max(float(vmax), 1.0e-8)
    ax.imshow(vort, origin="lower", cmap="RdBu_r", extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse), vmin=-vmax, vmax=vmax)
    ax.add_patch(Circle((cfg.cylinder_center_x, cfg.cylinder_center_y), cfg.cylinder_radius, color="black", zorder=5))
    coarse, fine = build_leaf_grid_line_segments(sim.active_blocks, cfg, include_coarse=not no_coarse_grid_lines)
    if coarse:
        ax.add_collection(LineCollection(coarse, colors="black", linewidths=0.15, alpha=0.18))
    if fine:
        ax.add_collection(LineCollection(fine, colors="black", linewidths=0.25, alpha=0.45))
    ax.set_xlim(0, cfg.nx_coarse)
    ax.set_ylim(0, cfg.ny_coarse)
    ax.set_title(_title_for_sim(sim))
    ax.set_aspect("equal")
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def run_live_visualization(
    sim: DynamicAMRSimulation,
    steps: int,
    plot_interval: int,
    no_coarse_grid_lines: bool,
    save_snapshots: bool,
) -> None:
    """启动 matplotlib 实时窗口并持续刷新组合涡量和网格线。"""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    cfg = sim.config
    plt.ion()
    fig, ax = plt.subplots(figsize=(11, 4))
    should_stop = {"value": False}

    def on_key(event: object) -> None:
        key = getattr(event, "key", None)
        if key in {"q", "escape"}:
            should_stop["value"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    vort, _ = build_composite_render_field(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
    im = ax.imshow(vort, origin="lower", cmap="RdBu_r", extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse))
    ax.add_patch(Circle((cfg.cylinder_center_x, cfg.cylinder_center_y), cfg.cylinder_radius, color="black", zorder=5))
    coarse_lines = LineCollection([], colors="black", linewidths=0.15, alpha=0.18)
    fine_lines = LineCollection([], colors="black", linewidths=0.25, alpha=0.45)
    ax.add_collection(coarse_lines)
    ax.add_collection(fine_lines)
    ax.set_xlim(0, cfg.nx_coarse)
    ax.set_ylim(0, cfg.ny_coarse)
    ax.set_aspect("equal")
    update_grid_collections(coarse_lines, fine_lines, sim, no_coarse_grid_lines)

    for _ in range(steps):
        if should_stop["value"] or not plt.fignum_exists(fig.number):
            break
        sim.step()
        if sim.step_count % cfg.regrid_interval == 0:
            update_grid_collections(coarse_lines, fine_lines, sim, no_coarse_grid_lines)
        if sim.step_count % plot_interval == 0:
            vort, _ = build_composite_render_field(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
            vmax = max(float(np.nanpercentile(np.abs(vort), 98)), 1.0e-8)
            im.set_data(vort)
            im.set_clim(-vmax, vmax)
            ax.set_title(_title_for_sim(sim))
            fig.canvas.draw_idle()
            plt.pause(0.001)
            if save_snapshots:
                save_composite_figure(sim, Path("output") / f"snapshot_{sim.step_count:05d}.png", no_coarse_grid_lines)
    plt.ioff()


def update_grid_collections(coarse_lines: object, fine_lines: object, sim: DynamicAMRSimulation, no_coarse_grid_lines: bool) -> None:
    """只在 regrid 事件后更新 LineCollection 线段。"""
    coarse, fine = build_leaf_grid_line_segments(sim.active_blocks, sim.config, include_coarse=not no_coarse_grid_lines)
    coarse_lines.set_segments(coarse)
    fine_lines.set_segments(fine)


def _title_for_sim(sim: DynamicAMRSimulation) -> str:
    cfg = sim.config
    vort, _ = build_composite_render_field(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
    return (
        "Dynamic AMR-LBM Cylinder Wake | "
        f"step={sim.step_count} | blocks={len(sim.active_blocks)} | "
        f"leaf={leaf_cell_count(sim.active_blocks, cfg)} | "
        f"mass drift={sim.mass_drift():.2e} | "
        f"max |omega|={np.nanmax(np.abs(vort)):.3e}"
    )


def cylinder_solid_mask(nx: int, ny: int, cx: float, cy: float, radius: float) -> Array:
    """按 cell center 是否在圆内构造圆柱 solid mask。"""
    yy, xx = np.indices((ny, nx))
    x = xx + 0.5
    y = yy + 0.5
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius**2


def fine_solid_mask_for_block(key: BlockKey, cfg: AMRConfig, include_ghost: bool) -> Array:
    """构造 FineBlock 内部或 ghost 扩展区域的圆柱 solid mask。"""
    bx, by = key
    gw = cfg.ghost_width if include_ghost else 0
    fs = cfg.fine_size
    size = fs + 2 * gw
    yy, xx = np.indices((size, size))
    x = bx * cfg.block_size + (xx - gw + 0.5) / cfg.refinement_ratio
    y = by * cfg.block_size + (yy - gw + 0.5) / cfg.refinement_ratio
    y = y % cfg.ny_coarse
    if cfg.case is not None:
        return cfg.case.hooks.is_solid(x, y)
    return (x - cfg.cylinder_center_x) ** 2 + (y - cfg.cylinder_center_y) ** 2 <= cfg.cylinder_radius**2


def leaf_cell_count(active_blocks: dict[BlockKey, FineBlock], cfg: AMRConfig) -> int:
    """组合网格叶子单元数量。"""
    coarse_cells = cfg.nx_coarse * cfg.ny_coarse
    covered = len(active_blocks) * cfg.block_size * cfg.block_size
    fine_cells = len(active_blocks) * cfg.fine_size * cfg.fine_size
    return coarse_cells - covered + fine_cells


def refinement_saving_vs_full_fine(active_blocks: dict[BlockKey, FineBlock], cfg: AMRConfig) -> float:
    """相对全域 fine 网格的叶子单元比例，越小越省。"""
    return leaf_cell_count(active_blocks, cfg) / (cfg.nx_coarse * cfg.ny_coarse * cfg.refinement_ratio**2)


def artificial_gaussian_eta(nx: int, ny: int, center_x: float, center_y: float, sigma: float) -> Array:
    """测试用移动 Gaussian 指标场。"""
    yy, xx = np.indices((ny, nx))
    return np.exp(-((xx + 0.5 - center_x) ** 2 + (yy + 0.5 - center_y) ** 2) / (2.0 * sigma**2))


__all__ = [
    "AMRConfig",
    "FineBlock",
    "DynamicAMRSimulation",
    "C",
    "W",
    "OPPOSITE",
    "CS2",
    "equilibrium",
    "macroscopic",
    "project_nonequilibrium",
    "collide",
    "pull_stream_with_boundaries",
    "advance_coarse_one_step",
    "bilinear_sample_coarse",
    "initialize_fine_block_from_coarse",
    "fill_all_fine_ghost_cells",
    "advance_all_fine_blocks_one_substep",
    "restrict_all_fine_blocks_to_coarse",
    "compute_vorticity",
    "compute_refinement_indicator",
    "select_blocks_to_refine",
    "composite_mass",
    "build_composite_render_field",
    "build_leaf_grid_line_segments",
    "run_cylinder_demo",
    "artificial_gaussian_eta",
]
