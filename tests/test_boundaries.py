import numpy as np

import boundaries as b
import dynamic_amr_lbm as lbm
from cases.cylinder_amr_case import CASE


def test_periodic_streaming_y() -> None:
    boundary = b.create_boundary_arrays(4, 4, 1.0)
    f = np.zeros((4, 4, 9))
    f[0, 2, 2] = 7.0
    streamed = b.pull_stream_with_boundaries(f, boundary, lbm.C, lbm.OPPOSITE, periodic_x=False, periodic_y=True)
    assert streamed[1, 2, 2] == 7.0


def test_type_s_bounce_back() -> None:
    boundary = b.create_boundary_arrays(3, 3, 1.0)
    boundary.flags[1, 0] = b.TYPE_S
    f_post = np.zeros((3, 3, 9))
    f_post[1, 1, lbm.OPPOSITE[1]] = 5.0
    streamed = b.pull_stream_with_boundaries(f_post, boundary, lbm.C, lbm.OPPOSITE, periodic_x=False, periodic_y=True)
    assert streamed[1, 1, 1] == 5.0


def test_type_e_fixed_velocity() -> None:
    boundary = b.create_boundary_arrays(3, 3, 1.0)
    boundary.flags[:, 0] = b.TYPE_E
    boundary.velocity_is_fixed[:, 0] = True
    boundary.ux_boundary[:, 0] = 0.04
    f = lbm.equilibrium(np.ones((3, 3)), np.zeros((3, 3, 2)))
    out = b.apply_equilibrium_boundaries(f, boundary, lbm.equilibrium, lbm.macroscopic)
    _, u = lbm.macroscopic(out)
    np.testing.assert_allclose(u[:, 0, 0], 0.04, atol=1e-14)


def test_type_e_fixed_density() -> None:
    boundary = b.create_boundary_arrays(3, 3, 1.0)
    boundary.flags[:, -1] = b.TYPE_E
    boundary.rho_is_fixed[:, -1] = True
    boundary.rho_boundary[:, -1] = 1.1
    f = lbm.equilibrium(np.ones((3, 3)), np.zeros((3, 3, 2)))
    out = b.apply_equilibrium_boundaries(f, boundary, lbm.equilibrium, lbm.macroscopic)
    rho, _ = lbm.macroscopic(out)
    np.testing.assert_allclose(rho[:, -1], 1.1, atol=1e-14)


def test_case_hook_is_solid() -> None:
    assert bool(CASE.hooks.is_solid(np.array([60.0]), np.array([60.0]))[0])
    assert not bool(CASE.hooks.is_solid(np.array([10.0]), np.array([10.0]))[0])
