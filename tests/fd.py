from attrs import evolve
import numpy as np


def assert_gradient_matches_fd(mol, energy, grad, atol=1e-7, step=1e-4):
    """Check grad (..., natom, 3) of energy(mol) along a random unit displacement."""
    u = np.random.default_rng(42).normal(size=mol.geometry.shape)
    u /= np.linalg.norm(u)
    e = [energy(evolve(mol, geometry=mol.geometry + s * step * u)) for s in (1, -1)]
    np.testing.assert_allclose(
        np.sum(grad * u, axis=(-2, -1)), (e[0] - e[1]) / (2 * step), atol=atol, rtol=0
    )
