"""动态 AMR 圆柱绕流 case。

用户修改算例时，优先编辑本文件，而不是修改 solver 核心。
"""

from __future__ import annotations

import numpy as np

from boundaries import TYPE_E, TYPE_F, TYPE_S
from config_models import (
    AMRConfig,
    CaseHooks,
    DomainConfig,
    PhysicsConfig,
    RenderConfig,
    RuntimeConfig,
    SimulationCase,
)


NX = 160
NY = 64

CYLINDER_DIAMETER =10.0
CYLINDER_RADIUS = CYLINDER_DIAMETER / 2.0
CYLINDER_CENTER_X = 30.0
CYLINDER_CENTER_Y = NY / 2.0

U_IN = 0.06
REYNOLDS = 100.0
RHO0 = 1.0

NU = U_IN * CYLINDER_DIAMETER / REYNOLDS
TAU_COARSE = 0.1 + 3.0 * NU


def is_solid(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """按物理 cell-center 坐标判断是否位于圆柱内。"""
    dx = x - CYLINDER_CENTER_X
    dy = y - CYLINDER_CENTER_Y
    return dx * dx + dy * dy <= CYLINDER_RADIUS * CYLINDER_RADIUS


def initialize_macroscopic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """初始化 rho、ux、uy。"""
    del y
    rho = np.full_like(x, RHO0, dtype=float)
    ux = np.full_like(x, U_IN, dtype=float)
    uy = np.zeros_like(x, dtype=float)
    return rho, ux, uy


def inlet_velocity(y: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
    """入口速度，加入很小横向扰动以打破完全对称尾流。"""
    del time
    ux = np.full_like(y, U_IN, dtype=float)
    uy = 1.0e-4 * np.sin(2.0 * np.pi * y / NY)
    return ux, uy


def configure_boundary_flags(
    x: np.ndarray,
    y: np.ndarray,
    flags: np.ndarray,
    rho_boundary: np.ndarray,
    ux_boundary: np.ndarray,
    uy_boundary: np.ndarray,
    rho_is_fixed: np.ndarray,
    velocity_is_fixed: np.ndarray,
    boundary_mode: str,
) -> None:
    """配置 TYPE_F、TYPE_S、TYPE_E；周期边界由 topology 控制。"""
    flags[...] = TYPE_F
    rho_boundary[...] = RHO0
    ux_boundary[...] = 0.0
    uy_boundary[...] = 0.0
    rho_is_fixed[...] = False
    velocity_is_fixed[...] = False

    solid = is_solid(x, y)
    flags[solid] = TYPE_S

    if boundary_mode == "periodic_force":
        return

    left = np.isclose(x, 0.5)
    right = np.isclose(x, NX - 0.5)

    inlet_ux, inlet_uy = inlet_velocity(y[left], time=0.0)
    flags[left] = TYPE_E
    velocity_is_fixed[left] = True
    ux_boundary[left] = inlet_ux
    uy_boundary[left] = inlet_uy

    flags[right] = TYPE_E
    rho_is_fixed[right] = True
    rho_boundary[right] = RHO0

    flags[solid] = TYPE_S


def smooth_periodic_y(field: np.ndarray) -> np.ndarray:
    """一次 3x3 平滑，y 方向周期。"""
    total = np.zeros_like(field, dtype=float)
    for dy in (-1, 0, 1):
        shifted_y = np.roll(field, shift=dy, axis=0)
        for dx in (-1, 0, 1):
            total += np.roll(shifted_y, shift=dx, axis=1)
    return total / 9.0


def refinement_indicator(solver, level: int) -> np.ndarray:
    """计算当前层的 cell-level AMR 指标。"""
    rho, ux, uy = solver.macroscopic_level(level)
    vorticity = solver.compute_vorticity_level(level, ux, uy)
    f = solver.distribution_level(level)
    feq = solver.equilibrium(rho, ux, uy)
    fneq = f - feq
    neq_strength = np.sqrt(np.sum(fneq * fneq, axis=-1)) / np.maximum(rho, 1.0e-12)

    eta = np.abs(vorticity) * CYLINDER_DIAMETER / U_IN
    neq_mean = max(float(np.mean(neq_strength)), 1.0e-12)
    eta += 0.20 * neq_strength / neq_mean
    return smooth_periodic_y(eta)


def mandatory_refinement(block_center_x: float, block_center_y: float, level: int) -> bool:
    """圆柱附近始终强制细化。"""
    del level
    distance_to_center = np.hypot(block_center_x - CYLINDER_CENTER_X, block_center_y - CYLINDER_CENTER_Y)
    distance_to_surface = distance_to_center - CYLINDER_RADIUS
    return distance_to_surface < 1.5 * CYLINDER_DIAMETER


CASE = SimulationCase(
    name="dynamic_amr_cylinder_wake",
    description="D2Q9 BGK cylinder wake with dynamic block AMR and case-driven hooks.",
    domain=DomainConfig(nx=NX, ny=NY, periodic_x=False, periodic_y=True),
    physics=PhysicsConfig(
        rho0=RHO0,
        u_in=U_IN,
        reynolds=REYNOLDS,
        reference_length=CYLINDER_DIAMETER,
        tau_coarse=TAU_COARSE,
        body_force_x=0.0,
        body_force_y=0.0,
    ),
    amr=AMRConfig(
        enabled=True,
        refinement_ratio=2,
        block_size=8,
        ghost_width=2,
        max_level=1,
        regrid_interval=20,
        refine_threshold=0.18,
        coarsen_threshold=0.08,
        coarsen_patience=3,
        buffer_blocks=1,
        boundary_exclusion_blocks=2,
        max_active_blocks=60,
        mandatory_refine_distance=1.5 * CYLINDER_DIAMETER,
        use_vorticity=True,
        use_nonequilibrium=True,
        nonequilibrium_weight=0.20,
    ),
    runtime=RuntimeConfig(
        steps=20_000,
        boundary_mode="cylinder_open",
        live=True,
        start_paused=False,
        plot_interval=1,
        fps_limit=30,
        save_final="output/cylinder_open.png",
        save_snapshots=False,
        snapshot_interval=200,
        output_dir="output",
    ),
    render=RenderConfig(
        field="vorticity",
        show_coarse_grid_lines=True,
        show_fine_grid_lines=True,
        show_block_outlines=True,
        show_created_removed_highlights=True,
        show_colorbar=True,
        colormap="RdBu_r",
        coarse_line_width=0.20,
        coarse_line_alpha=0.18,
        fine_line_width=0.28,
        fine_line_alpha=0.55,
        block_outline_width=0.80,
        block_outline_alpha=0.90,
        cylinder_color="black",
        figure_width=15.0,
        figure_height=6.0,
    ),
    hooks=CaseHooks(
        is_solid=is_solid,
        initialize_macroscopic=initialize_macroscopic,
        configure_boundary_flags=configure_boundary_flags,
        refinement_indicator=refinement_indicator,
        mandatory_refinement=mandatory_refinement,
    ),
)
