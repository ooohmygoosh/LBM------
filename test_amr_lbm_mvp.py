import numpy as np

import amr_lbm_mvp as lbm


def test_equilibrium_macroscopic_roundtrip() -> None:
    rho = np.ones((5, 7))
    u = np.zeros((5, 7, 2))
    u[..., 0] = 0.02
    u[..., 1] = -0.01

    f = lbm.d2q9_equilibrium(rho, u)
    rho_out, u_out = lbm.macroscopic(f)

    np.testing.assert_allclose(rho_out, rho, atol=1e-15)
    np.testing.assert_allclose(u_out, u, atol=1e-15)


def test_project_nonequilibrium_zeroes_conserved_moments() -> None:
    rng = np.random.default_rng(1234)
    fneq = rng.normal(size=(4, 3, 9))

    projected = lbm.project_nonequilibrium(fneq)
    mass = np.sum(projected, axis=-1)
    mx = np.tensordot(projected, lbm.C[:, 0], axes=([-1], [0]))
    my = np.tensordot(projected, lbm.C[:, 1], axes=([-1], [0]))

    np.testing.assert_allclose(mass, 0.0, atol=1e-14)
    np.testing.assert_allclose(mx, 0.0, atol=1e-14)
    np.testing.assert_allclose(my, 0.0, atol=1e-14)


def test_bilinear_sample_periodic_cell_centers_and_wrap() -> None:
    field = np.arange(12, dtype=float).reshape(3, 4)

    samples = lbm.bilinear_sample_periodic(
        field,
        np.array([0.5, 3.5, 4.5, -0.5]),
        np.array([0.5, 2.5, 0.5, 2.5]),
    )

    np.testing.assert_allclose(samples, np.array([0.0, 11.0, 0.0, 11.0]))


def test_uniform_flow_is_preserved_for_required_1000_steps() -> None:
    result = lbm.run_uniform_flow_test()

    assert result["relative_mass_drift"] < 1e-10
    assert result["max_velocity_error"] < 1e-10
    assert result["max_density_error"] < 1e-10


def test_advected_vortex_amr_beats_coarse_reference_error() -> None:
    result = lbm.run_advected_vortex_test(make_plots=False)

    assert result["mass_drift_coarse"] < 1e-12
    assert result["mass_drift_fine"] < 1e-12
    assert result["l2_velocity_error_amr_vs_fine"] < result["l2_velocity_error_coarse_vs_fine"]
    assert result["effective_amr_cells"] < result["full_fine_cells"]


def test_cylinder_flow_runs_and_generates_finite_flow_metrics() -> None:
    result = lbm.run_cylinder_flow_test(
        num_steps=80,
        nx=96,
        ny=48,
        cylinder_radius=5,
        make_plots=False,
    )

    assert result["obstacle_cells"] > 0
    assert result["reynolds_number"] > 0
    assert result["mean_speed"] > 0
    assert result["max_speed"] > result["mean_speed"]
    assert result["max_abs_vorticity"] > 0
    assert np.isfinite(list(result.values())).all()
