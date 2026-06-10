"""case-driven 后处理和静态绘图。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import dynamic_amr_lbm as lbm


Array = np.ndarray


def build_composite_render_field(solver) -> tuple[Array, Array]:
    """按 case.render.field 构建全域 fine 分辨率组合场。"""
    cfg = solver.config
    case = solver.case
    rr = cfg.refinement_ratio
    rho_c, u_c = lbm.macroscopic(solver.coarse_f, solver.coarse_solid)
    render_rho = np.repeat(np.repeat(rho_c, rr, axis=0), rr, axis=1)
    render_u = np.repeat(np.repeat(u_c, rr, axis=0), rr, axis=1)
    render_solid = np.repeat(np.repeat(solver.coarse_solid, rr, axis=0), rr, axis=1)

    for block in solver.active_blocks.values():
        rho_f, u_f = lbm.macroscopic(block.f, block.solid_mask)
        y0 = block.block_y * cfg.block_size * rr
        x0 = block.block_x * cfg.block_size * rr
        render_rho[y0 : y0 + cfg.fine_size, x0 : x0 + cfg.fine_size] = rho_f
        render_u[y0 : y0 + cfg.fine_size, x0 : x0 + cfg.fine_size] = u_f
        render_solid[y0 : y0 + cfg.fine_size, x0 : x0 + cfg.fine_size] = block.solid_mask

    field_name = case.render.field
    if field_name == "vorticity":
        field = lbm.compute_vorticity(render_u) * rr
    elif field_name == "speed":
        field = np.sqrt(np.sum(render_u * render_u, axis=-1))
    elif field_name == "density":
        field = render_rho - case.physics.rho0
    else:
        raise ValueError(f"unsupported render field: {field_name}")
    field = field.astype(float)
    field[render_solid] = np.nan
    return field, render_solid


def build_leaf_grid_line_segments(solver, include_coarse: bool | None = None):
    """完整生成全域 coarse 线、active FineBlock 内部 fine 线和 block 外框线。"""
    cfg = solver.config
    render = solver.case.render
    if include_coarse is None:
        include_coarse = render.show_coarse_grid_lines
    coarse_segments = []
    fine_segments = []
    block_segments = []

    if include_coarse:
        for x in range(0, cfg.nx_coarse + 1):
            coarse_segments.append(((float(x), 0.0), (float(x), float(cfg.ny_coarse))))
        for y in range(0, cfg.ny_coarse + 1):
            coarse_segments.append(((0.0, float(y)), (float(cfg.nx_coarse), float(y))))

    dx = 1.0 / cfg.refinement_ratio
    for block in solver.active_blocks.values():
        x0 = block.block_x * cfg.block_size
        y0 = block.block_y * cfg.block_size
        x1 = x0 + cfg.block_size
        y1 = y0 + cfg.block_size
        block_segments.extend([((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))])
        if render.show_fine_grid_lines:
            for k in range(cfg.fine_size + 1):
                x = x0 + k * dx
                y = y0 + k * dx
                fine_segments.append(((x, y0), (x, y1)))
                fine_segments.append(((x0, y), (x1, y)))
    return coarse_segments, fine_segments, block_segments


def save_composite_figure(solver, path: str | Path) -> None:
    """保存 composite 流场、solid 几何和网格线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    field, solid = build_composite_render_field(solver)
    render = solver.case.render
    cfg = solver.config

    fig, ax = plt.subplots(figsize=(render.figure_width, render.figure_height), dpi=140)
    finite = field[np.isfinite(field)]
    if finite.size:
        if render.field == "vorticity":
            vmax = max(float(np.nanpercentile(np.abs(finite), 98)), 1.0e-10)
            im = ax.imshow(field, origin="lower", cmap=render.colormap, extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse), vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(field, origin="lower", cmap=render.colormap, extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse))
    else:
        im = ax.imshow(field, origin="lower", cmap=render.colormap, extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse))

    _draw_overlay(ax, solver, solid)
    if render.show_colorbar:
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=render.field)
    ax.set_title(title_for_solver(solver, status="HEADLESS"))
    ax.set_xlim(0, cfg.nx_coarse)
    ax.set_ylim(0, cfg.ny_coarse)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_mesh_figure(solver, path: str | Path) -> None:
    """保存白色背景的完整 mesh 结构图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = solver.config
    fig, ax = plt.subplots(figsize=(solver.case.render.figure_width, solver.case.render.figure_height), dpi=140)
    ax.set_facecolor("white")
    solid = np.repeat(np.repeat(solver.coarse_solid, cfg.refinement_ratio, axis=0), cfg.refinement_ratio, axis=1)
    _draw_overlay(ax, solver, solid)
    ax.set_xlim(0, cfg.nx_coarse)
    ax.set_ylim(0, cfg.ny_coarse)
    ax.set_aspect("equal")
    ax.set_title(f"{solver.case.name} mesh | blocks={len(solver.active_blocks)}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _draw_overlay(ax, solver, render_solid: Array) -> None:
    """绘制 solid 区域和网格 LineCollection。"""
    from matplotlib.collections import LineCollection

    render = solver.case.render
    cfg = solver.config
    ax.contour(
        render_solid.astype(float),
        levels=[0.5],
        colors=render.cylinder_color,
        linewidths=1.2,
        origin="lower",
        extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse),
    )
    ax.contourf(
        render_solid.astype(float),
        levels=[0.5, 1.5],
        colors=[render.cylinder_color],
        origin="lower",
        extent=(0, cfg.nx_coarse, 0, cfg.ny_coarse),
        zorder=5,
    )
    coarse, fine, block = build_leaf_grid_line_segments(solver)
    if coarse:
        ax.add_collection(LineCollection(coarse, colors="black", linewidths=render.coarse_line_width, alpha=render.coarse_line_alpha))
    if fine:
        ax.add_collection(LineCollection(fine, colors="black", linewidths=render.fine_line_width, alpha=render.fine_line_alpha))
    if block and render.show_block_outlines:
        ax.add_collection(LineCollection(block, colors="black", linewidths=render.block_outline_width, alpha=render.block_outline_alpha))


def title_for_solver(solver, status: str) -> str:
    """生成统一实时/静态标题。"""
    field, _ = build_composite_render_field(solver)
    cfg = solver.config
    coarse_cells = cfg.nx_coarse * cfg.ny_coarse
    fine_cells = len(solver.active_blocks) * cfg.fine_size * cfg.fine_size
    composite = lbm.leaf_cell_count(solver.active_blocks, cfg)
    last = solver.regrid_history[-1] if solver.regrid_history else {}
    return (
        f"{solver.case.name} | step={solver.step_count} | t={solver.step_count:.1f} | {status} | "
        f"blocks={len(solver.active_blocks)} | created={int(last.get('created_blocks', 0))} | "
        f"removed={int(last.get('removed_blocks', 0))} | coarse={coarse_cells} | fine={fine_cells} | "
        f"composite={composite} | mass={solver.mass_drift():.2e} | "
        f"max|omega|={np.nanmax(np.abs(field)):.3e} | field={solver.case.render.field}"
    )
