"""仿真 case 的配置 dataclass。

这些模型只描述配置形状，不包含任何具体算例数值。用户应在
`cases/*.py` 中创建 `SimulationCase` 实例。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal


@dataclass(frozen=True)
class DomainConfig:
    nx: int
    ny: int
    periodic_x: bool
    periodic_y: bool


@dataclass(frozen=True)
class PhysicsConfig:
    rho0: float
    u_in: float
    reynolds: float
    reference_length: float
    tau_coarse: float | None = None
    body_force_x: float = 0.0
    body_force_y: float = 0.0


@dataclass(frozen=True)
class AMRConfig:
    enabled: bool
    refinement_ratio: int
    block_size: int
    ghost_width: int
    max_level: int
    regrid_interval: int
    refine_threshold: float
    coarsen_threshold: float
    coarsen_patience: int
    buffer_blocks: int
    boundary_exclusion_blocks: int
    max_active_blocks: int
    mandatory_refine_distance: float
    use_vorticity: bool = True
    use_nonequilibrium: bool = True
    nonequilibrium_weight: float = 0.20


@dataclass(frozen=True)
class RuntimeConfig:
    steps: int
    boundary_mode: Literal["cylinder_open", "periodic_force"]
    live: bool
    start_paused: bool
    plot_interval: int
    fps_limit: int
    save_final: str | None
    save_snapshots: bool
    snapshot_interval: int
    output_dir: str


@dataclass(frozen=True)
class RenderConfig:
    field: Literal["vorticity", "speed", "density"]
    show_coarse_grid_lines: bool
    show_fine_grid_lines: bool
    show_block_outlines: bool
    show_created_removed_highlights: bool
    show_colorbar: bool
    colormap: str
    coarse_line_width: float
    coarse_line_alpha: float
    fine_line_width: float
    fine_line_alpha: float
    block_outline_width: float
    block_outline_alpha: float
    cylinder_color: str
    figure_width: float
    figure_height: float


@dataclass(frozen=True)
class CaseHooks:
    is_solid: Callable
    initialize_macroscopic: Callable
    configure_boundary_flags: Callable
    refinement_indicator: Callable
    mandatory_refinement: Callable


@dataclass(frozen=True)
class SimulationCase:
    name: str
    description: str
    domain: DomainConfig
    physics: PhysicsConfig
    amr: AMRConfig
    runtime: RuntimeConfig
    render: RenderConfig
    hooks: CaseHooks
