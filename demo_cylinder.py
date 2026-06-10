"""动态 AMR-LBM 圆柱绕流演示入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from dynamic_amr_lbm import run_cylinder_demo


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="动态 AMR-LBM 圆柱绕流 demo")
    parser.add_argument("--steps", type=int, default=1000, help="运行的粗网格时间步数")
    parser.add_argument("--live", action="store_true", help="启动 matplotlib 实时窗口")
    parser.add_argument("--plot-interval", type=int, default=10, help="实时窗口刷新间隔")
    parser.add_argument("--regrid-interval", type=int, default=20, help="动态重网格间隔")
    parser.add_argument("--save-final", type=Path, default=None, help="无窗口或结束时保存最终图片路径")
    parser.add_argument("--save-snapshots", action="store_true", help="实时模式下保存快照")
    parser.add_argument("--no-coarse-grid-lines", action="store_true", help="不显示粗 block 网格线")
    parser.add_argument("--max-active-blocks", type=int, default=180, help="最大活跃 FineBlock 数量")
    return parser.parse_args()


def main() -> None:
    """运行 demo 并打印最终质量漂移。"""
    args = parse_args()
    sim = run_cylinder_demo(
        steps=args.steps,
        live=args.live,
        plot_interval=args.plot_interval,
        regrid_interval=args.regrid_interval,
        save_final=args.save_final,
        save_snapshots=args.save_snapshots,
        no_coarse_grid_lines=args.no_coarse_grid_lines,
        max_active_blocks=args.max_active_blocks,
    )
    print(
        f"[done] steps={sim.step_count} active_blocks={len(sim.active_blocks)} "
        f"mass_drift={sim.mass_drift():.6e} regrid_events={len(sim.regrid_history)}"
    )


if __name__ == "__main__":
    main()
