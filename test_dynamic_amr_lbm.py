from pathlib import Path

import numpy as np

import dynamic_amr_lbm as d


def small_config(**kwargs: object) -> d.AMRConfig:
    params = {
        "nx_coarse": 80,
        "ny_coarse": 40,
        "cylinder_center_x": 30.0,
        "cylinder_diameter": 10.0,
        "max_active_blocks": 80,
        "refine_threshold": 0.18,
        "coarsen_threshold": 0.08,
    }
    params.update(kwargs)
    return d.AMRConfig(**params)


def test_equilibrium_moments() -> None:
    rho = np.ones((4, 5)) * 1.2
    u = np.zeros((4, 5, 2))
    u[..., 0] = 0.03
    u[..., 1] = -0.01
    feq = d.equilibrium(rho, u)

    np.testing.assert_allclose(np.sum(feq, axis=-1), rho, atol=1e-14)
    np.testing.assert_allclose(np.tensordot(feq, d.C[:, 0], axes=([-1], [0])), rho * u[..., 0], atol=1e-14)
    np.testing.assert_allclose(np.tensordot(feq, d.C[:, 1], axes=([-1], [0])), rho * u[..., 1], atol=1e-14)


def test_project_nonequilibrium() -> None:
    rng = np.random.default_rng(42)
    fneq = rng.normal(size=(6, 4, 9))
    projected = d.project_nonequilibrium(fneq)

    np.testing.assert_allclose(np.sum(projected, axis=-1), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.tensordot(projected, d.C[:, 0], axes=([-1], [0])), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.tensordot(projected, d.C[:, 1], axes=([-1], [0])), 0.0, atol=1e-13)


def test_prolongation_parent_conservation() -> None:
    cfg = small_config(cylinder_center_x=200.0)
    yy, xx = np.indices((cfg.ny_coarse, cfg.nx_coarse))
    rho = 1.0 + 1.0e-3 * xx + 2.0e-3 * yy
    u = np.zeros((cfg.ny_coarse, cfg.nx_coarse, 2))
    u[..., 0] = 0.02 + 1.0e-4 * yy
    u[..., 1] = -0.01 + 1.0e-4 * xx
    coarse = d.equilibrium(rho, u)
    solid = np.zeros((cfg.ny_coarse, cfg.nx_coarse), dtype=bool)
    block = d.initialize_fine_block_from_coarse(coarse, solid, (2, 2), cfg)
    rho_f, u_f = d.macroscopic(block.f, block.solid_mask)

    for jc in range(cfg.block_size):
        for ic in range(cfg.block_size):
            ys = slice(2 * jc, 2 * jc + 2)
            xs = slice(2 * ic, 2 * ic + 2)
            cy = 2 * cfg.block_size + jc
            cx = 2 * cfg.block_size + ic
            np.testing.assert_allclose(np.mean(rho_f[ys, xs]), rho[cy, cx], atol=1e-12)
            np.testing.assert_allclose(np.mean(rho_f[ys, xs] * u_f[ys, xs, 0]), rho[cy, cx] * u[cy, cx, 0], atol=1e-12)
            np.testing.assert_allclose(np.mean(rho_f[ys, xs] * u_f[ys, xs, 1]), rho[cy, cx] * u[cy, cx, 1], atol=1e-12)


def test_restriction_roundtrip_uniform_flow() -> None:
    cfg = small_config(cylinder_center_x=200.0)
    rho = np.ones((cfg.ny_coarse, cfg.nx_coarse))
    u = np.zeros((cfg.ny_coarse, cfg.nx_coarse, 2))
    u[..., 0] = 0.03
    coarse = d.equilibrium(rho, u)
    solid = np.zeros((cfg.ny_coarse, cfg.nx_coarse), dtype=bool)
    block = d.initialize_fine_block_from_coarse(coarse, solid, (3, 2), cfg)
    restricted = d.restrict_all_fine_blocks_to_coarse({(3, 2): block}, coarse.copy(), cfg)

    np.testing.assert_allclose(restricted, coarse, atol=1e-13)


def test_dynamic_create_remove_preserves_mass() -> None:
    cfg = small_config(cylinder_center_x=200.0, coarsen_patience=2, max_active_blocks=30)
    sim = d.DynamicAMRSimulation(cfg)
    sim.active_blocks.clear()
    sim.initial_composite_mass = d.composite_mass(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)

    eta_left = d.artificial_gaussian_eta(cfg.nx_coarse, cfg.ny_coarse, 24.0, 20.0, 5.0)
    sim.regrid(eta_override=eta_left)
    left_keys = set(sim.active_blocks)
    assert left_keys

    eta_right = d.artificial_gaussian_eta(cfg.nx_coarse, cfg.ny_coarse, 56.0, 20.0, 5.0)
    sim.regrid(eta_override=eta_right)
    assert set(sim.active_blocks) - left_keys

    low = np.zeros((cfg.ny_coarse, cfg.nx_coarse))
    before = d.composite_mass(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
    sim.regrid(eta_override=low)
    sim.regrid(eta_override=low)
    after = d.composite_mass(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)
    assert abs(after - before) < 1.0e-8


def test_fine_neighbor_ghost_copy() -> None:
    cfg = small_config(cylinder_center_x=200.0)
    rho = np.ones((cfg.ny_coarse, cfg.nx_coarse))
    u = np.zeros((cfg.ny_coarse, cfg.nx_coarse, 2))
    coarse = d.equilibrium(rho, u)
    solid = np.zeros((cfg.ny_coarse, cfg.nx_coarse), dtype=bool)
    left = d.initialize_fine_block_from_coarse(coarse, solid, (2, 2), cfg)
    right = d.initialize_fine_block_from_coarse(coarse, solid, (3, 2), cfg)
    right.f[:] = np.arange(9, dtype=float)
    active = {(2, 2): left, (3, 2): right}
    snapshot = d.copy_current_fine_states(active)
    ghosted = d.fill_all_fine_ghost_cells(active, snapshot, coarse, coarse, cfg, 0.0)
    f_ext, _ = ghosted[(2, 2)]

    np.testing.assert_allclose(f_ext[cfg.ghost_width + 4, cfg.ghost_width + cfg.fine_size], np.arange(9, dtype=float))


def test_uniform_flow_dynamic_amr() -> None:
    cfg = small_config(cylinder_center_x=200.0, inlet_perturbation=0.0, regrid_interval=10, max_active_blocks=40)
    sim = d.DynamicAMRSimulation(cfg)
    sim.coarse_solid[:] = False
    rho = np.ones((cfg.ny_coarse, cfg.nx_coarse))
    u = np.zeros((cfg.ny_coarse, cfg.nx_coarse, 2))
    u[..., 0] = cfg.u_in
    sim.coarse_f = d.equilibrium(rho, u)
    sim.active_blocks.clear()
    sim.regrid(eta_override=d.artificial_gaussian_eta(cfg.nx_coarse, cfg.ny_coarse, 40.0, 20.0, 8.0))
    sim.initial_composite_mass = d.composite_mass(sim.coarse_f, sim.coarse_solid, sim.active_blocks, cfg)

    for _ in range(100):
        sim.step()

    rho_out, u_out = d.macroscopic(sim.coarse_f, sim.coarse_solid)
    assert np.isfinite(sim.coarse_f).all()
    assert np.max(np.abs(u_out[..., 0] - cfg.u_in)) < 5.0e-3
    assert sim.mass_drift() < 5.0e-3
    assert np.min(rho_out) > 0.9


def test_cylinder_smoke(tmp_path: Path) -> None:
    out = tmp_path / "cylinder_final.png"
    sim = d.run_cylinder_demo(steps=80, save_final=out, max_active_blocks=60)

    assert np.isfinite(sim.coarse_f).all()
    assert len(sim.active_blocks) > 0
    assert out.exists()
    assert sim.regrid_history
    mandatory = [key for key in sim.active_blocks if d.block_is_near_cylinder(key[0], key[1], sim.config)]
    assert mandatory
