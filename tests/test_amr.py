import numpy as np

import dynamic_amr_lbm as lbm
import postprocess
from cases.cylinder_amr_case import CASE


def test_solver_has_no_cylinder_constants() -> None:
    text = open("dynamic_amr_lbm.py", encoding="utf-8").read()
    assert "CYLINDER_RADIUS" not in text
    assert "CYLINDER_CENTER_X" not in text
    assert "CYLINDER_CENTER_Y" not in text


def test_case_hook_initialize_macroscopic() -> None:
    x = np.ones((2, 3))
    y = np.ones((2, 3))
    rho, ux, uy = CASE.hooks.initialize_macroscopic(x, y)
    assert rho.shape == x.shape
    assert ux.shape == x.shape
    assert uy.shape == x.shape
    assert np.allclose(rho, CASE.physics.rho0)


def test_case_hook_refinement_indicator() -> None:
    solver = lbm.DynamicAMRLBMSolver(CASE)
    eta = CASE.hooks.refinement_indicator(solver, 0)
    assert eta.shape == (CASE.domain.ny, CASE.domain.nx)
    assert np.isfinite(eta).all()


def test_dynamic_create_remove_preserves_mass_case_solver() -> None:
    solver = lbm.DynamicAMRLBMSolver(CASE)
    cfg = solver.config
    solver.active_blocks.clear()
    solver.initial_composite_mass = lbm.composite_mass(solver.coarse_f, solver.coarse_solid, solver.active_blocks, cfg)

    left = lbm.artificial_gaussian_eta(cfg.nx_coarse, cfg.ny_coarse, 60.0, 60.0, 6.0)
    solver.regrid(eta_override=left)
    assert solver.active_blocks
    before = lbm.composite_mass(solver.coarse_f, solver.coarse_solid, solver.active_blocks, cfg)
    low = np.zeros((cfg.ny_coarse, cfg.nx_coarse))
    for _ in range(cfg.coarsen_patience + 1):
        solver.regrid(eta_override=low)
    after = lbm.composite_mass(solver.coarse_f, solver.coarse_solid, solver.active_blocks, cfg)
    assert abs(after - before) < 1e-6


def test_complete_grid_segments_include_all_coarse_lines() -> None:
    solver = lbm.DynamicAMRLBMSolver(CASE)
    coarse, _, _ = postprocess.build_leaf_grid_line_segments(solver, include_coarse=True)
    expected = (CASE.domain.nx + 1) + (CASE.domain.ny + 1)
    assert len(coarse) == expected


def test_complete_grid_segments_include_fine_lines() -> None:
    solver = lbm.DynamicAMRLBMSolver(CASE)
    _, fine, block = postprocess.build_leaf_grid_line_segments(solver, include_coarse=True)
    assert fine
    assert block
