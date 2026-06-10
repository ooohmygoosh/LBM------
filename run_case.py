"""case-driven 动态 AMR-LBM 命令行入口。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path

from config_models import SimulationCase
from dynamic_amr_lbm import DynamicAMRLBMSolver
from live_viewer import LiveAMRViewer
import postprocess


def load_case(case_path: str) -> SimulationCase:
    """动态加载指定 Python case 文件。"""
    path = Path(case_path)
    if not path.exists():
        raise FileNotFoundError(f"case file does not exist: {path}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load case file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CASE"):
        raise AttributeError(f"case file must expose CASE: {path}")
    case = module.CASE
    if not isinstance(case, SimulationCase):
        raise TypeError(f"CASE must be a SimulationCase, got {type(case)!r}")
    return case


def apply_overrides(case: SimulationCase, args: argparse.Namespace) -> SimulationCase:
    """用命令行参数创建运行时副本，不修改原始 CASE 对象。"""
    runtime = case.runtime
    render = case.render
    if args.steps is not None:
        runtime = replace(runtime, steps=args.steps)
    if args.live:
        runtime = replace(runtime, live=True)
    if args.headless:
        runtime = replace(runtime, live=False)
    if args.start_paused:
        runtime = replace(runtime, start_paused=True)
    if args.plot_interval is not None:
        runtime = replace(runtime, plot_interval=args.plot_interval)
    if args.fps_limit is not None:
        runtime = replace(runtime, fps_limit=args.fps_limit)
    if args.save_final is not None:
        runtime = replace(runtime, save_final=args.save_final)
    if args.output_dir is not None:
        runtime = replace(runtime, output_dir=args.output_dir)
    if args.field is not None:
        render = replace(render, field=args.field)
    return replace(case, runtime=runtime, render=render)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Python-defined AMR-LBM case")
    parser.add_argument("--case", required=True, help="case Python file path")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--plot-interval", type=int, default=None)
    parser.add_argument("--fps-limit", type=int, default=None)
    parser.add_argument("--field", choices=["vorticity", "speed", "density"], default=None)
    parser.add_argument("--save-final", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def mesh_path_for(final_path: str | Path) -> Path:
    """由最终图路径生成 mesh 图路径。"""
    path = Path(final_path)
    return path.with_name(f"{path.stem}_mesh{path.suffix}")


def main() -> None:
    args = parse_args()
    case = apply_overrides(load_case(args.case), args)
    solver = DynamicAMRLBMSolver(case)

    if case.runtime.live:
        LiveAMRViewer(solver).run()
        if case.runtime.save_final:
            postprocess.save_composite_figure(solver, case.runtime.save_final)
            postprocess.save_mesh_figure(solver, mesh_path_for(case.runtime.save_final))
    else:
        for _ in range(case.runtime.steps):
            solver.step()
            if not solver.coarse_f.size or not solver.coarse_f.dtype:
                raise RuntimeError("invalid solver state")
        if case.runtime.save_final:
            postprocess.save_composite_figure(solver, case.runtime.save_final)
            postprocess.save_mesh_figure(solver, mesh_path_for(case.runtime.save_final))

    print(
        f"[done] case={case.name} steps={solver.step_count} "
        f"active_blocks={len(solver.active_blocks)} mass_drift={solver.mass_drift():.6e} "
        f"regrid_events={len(solver.regrid_history)}"
    )


if __name__ == "__main__":
    main()
