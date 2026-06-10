"""通用 AMR 实时窗口。"""

from __future__ import annotations

from dataclasses import replace
import time

import numpy as np

import postprocess


class LiveAMRViewer:
    """matplotlib 实时 viewer，不依赖具体圆柱 case。"""

    def __init__(self, solver):
        self.solver = solver
        self.paused = solver.case.runtime.start_paused
        self.quit_requested = False
        self.last_draw_time = 0.0

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def step_once(self) -> None:
        self.solver.step()

    def reset(self) -> None:
        self.solver.reset()

    def quit(self) -> None:
        self.quit_requested = True

    def set_field(self, field: str) -> None:
        self.solver.case = replace(self.solver.case, render=replace(self.solver.case.render, field=field))
        self.solver.config.case = self.solver.case

    def handle_key(self, key: str | None) -> None:
        """处理快捷键。"""
        if key == " ":
            self.toggle_pause()
        elif key in {"n", "N"}:
            self.step_once()
        elif key in {"r", "R"}:
            self.reset()
        elif key in {"q", "Q", "escape"}:
            self.quit()
        elif key in {"v", "V"}:
            self.set_field("vorticity")
        elif key in {"u", "U"}:
            self.set_field("speed")
        elif key in {"p", "P"}:
            self.set_field("density")

    def run(self) -> None:
        """启动实时窗口。"""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        case = self.solver.case
        plt.ion()
        fig, ax = plt.subplots(figsize=(case.render.figure_width, case.render.figure_height))
        plt.subplots_adjust(bottom=0.16)
        field, _ = postprocess.build_composite_render_field(self.solver)
        im = ax.imshow(field, origin="lower", cmap=case.render.colormap, extent=(0, self.solver.config.nx_coarse, 0, self.solver.config.ny_coarse))

        def on_key(event) -> None:
            self.handle_key(getattr(event, "key", None))

        fig.canvas.mpl_connect("key_press_event", on_key)

        buttons = []
        labels = [("Pause / Resume", self.toggle_pause), ("Step", self.step_once), ("Reset", self.reset), ("Quit", self.quit)]
        for i, (label, callback) in enumerate(labels):
            bax = fig.add_axes([0.08 + i * 0.16, 0.04, 0.13, 0.06])
            button = Button(bax, label)
            button.on_clicked(lambda _event, cb=callback: cb())
            buttons.append(button)

        steps = case.runtime.steps
        plot_interval = max(case.runtime.plot_interval, 1)
        frame_dt = 1.0 / max(case.runtime.fps_limit, 1)
        for _ in range(steps):
            if self.quit_requested or not plt.fignum_exists(fig.number):
                break
            if self.paused:
                ax.set_title(postprocess.title_for_solver(self.solver, status="PAUSED"))
                fig.canvas.draw_idle()
                plt.pause(0.03)
                continue
            self.solver.step()
            if self.solver.step_count % plot_interval == 0:
                now = time.perf_counter()
                if now - self.last_draw_time >= frame_dt:
                    field, _ = postprocess.build_composite_render_field(self.solver)
                    im.set_data(field)
                    finite = field[np.isfinite(field)]
                    if finite.size:
                        if self.solver.case.render.field == "vorticity":
                            vmax = max(float(np.nanpercentile(np.abs(finite), 98)), 1.0e-10)
                            im.set_clim(-vmax, vmax)
                        else:
                            im.set_clim(float(np.nanmin(finite)), float(np.nanmax(finite)))
                    ax.set_title(postprocess.title_for_solver(self.solver, status="RUNNING"))
                    fig.canvas.draw_idle()
                    self.last_draw_time = now
            plt.pause(0.001)
        plt.ioff()
