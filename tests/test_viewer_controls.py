from dataclasses import replace

import dynamic_amr_lbm as lbm
from cases.cylinder_amr_case import CASE
from live_viewer import LiveAMRViewer


def small_case():
    return replace(
        CASE,
        domain=replace(CASE.domain, nx=80, ny=40),
        runtime=replace(CASE.runtime, steps=5, live=False, start_paused=True),
        amr=replace(CASE.amr, max_active_blocks=40),
    )


def test_live_control_pause_resume_step_reset() -> None:
    solver = lbm.DynamicAMRLBMSolver(small_case())
    viewer = LiveAMRViewer(solver)
    assert viewer.paused
    viewer.resume()
    assert not viewer.paused
    viewer.pause()
    assert viewer.paused
    step0 = solver.step_count
    viewer.step_once()
    assert solver.step_count == step0 + 1
    viewer.handle_key("u")
    assert solver.case.render.field == "speed"
    viewer.reset()
    assert solver.step_count == 0
    viewer.handle_key("q")
    assert viewer.quit_requested
