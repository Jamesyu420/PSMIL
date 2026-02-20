import numpy as np


def sample_locations_unit_disk(m, seed=None, radius=1.0):
    rng = np.random.default_rng(seed)
    rho = radius * np.sqrt(rng.random(m))
    angle = rng.random(m) * 2 * np.pi
    return np.stack((rho * np.cos(angle), rho * np.sin(angle)), axis=-1)

def kernel_exp(dist, phi):
    return np.exp(-dist / phi)


def pivoted_cholesky_kernel(locations, phi, rank=50, jitter=1e-8):
    # Exponential covariance yields short-range dependence and is alpha-mixing
    # for stationary Gaussian random fields with exponentially decaying covariance.
    diff = locations[:, None, :] - locations[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    kernel = kernel_exp(dist, phi)
    np.fill_diagonal(kernel, 1.0 + jitter)

    m = kernel.shape[0]
    diag = np.diag(kernel).copy()
    rank = min(rank, m)
    L = np.zeros((m, rank))

    for k in range(rank):
        pivot = np.argmax(diag)
        pivot_val = diag[pivot]
        if pivot_val <= jitter:
            L = L[:, :k]
            break

        if k == 0:
            cross = 0.0
        else:
            cross = L[:, :k] @ L[pivot, :k]
        L[:, k] = (kernel[:, pivot] - cross) / np.sqrt(pivot_val)

        diag -= L[:, k] ** 2
        diag[pivot] = 0.0

    r_diag = np.clip(diag, 0.0, None) + jitter
    return L, r_diag


def DataGenSpatialX(
    mu1,
    mu0,
    Sigma,
    N,
    M,
    alpha,
    pi,
    phi,
    rank=50,
    seed=0,
    locations=None,
    L=None,
    r_diag=None,
):
    rng = np.random.default_rng(seed)
    p = len(mu1)

    if locations is None:
        locations = sample_locations_unit_disk(M, seed=rng.integers(1_000_000_000))
    if L is None or r_diag is None:
        L, r_diag = pivoted_cholesky_kernel(locations, phi, rank=rank)

    Sigma_base = np.asarray(Sigma)
    Sigma_jitter = Sigma_base + 1e-10 * np.eye(p)
    chol = np.linalg.cholesky(Sigma_jitter)

    Y = rng.binomial(1, alpha, size=N)
    A = rng.binomial(1, pi, size=(N, M))
    A[Y == 0] = 0

    delta = np.asarray(mu1) - np.asarray(mu0)
    X = np.empty((N, M, p))

    for i in range(N):
        z1 = rng.standard_normal((L.shape[1], p))
        z2 = rng.standard_normal((M, p))
        U = L @ z1 + (np.sqrt(r_diag)[:, None] * z2)
        eps = U @ chol.T
        X[i] = eps + mu0 + A[i, :, None] * delta

    return {
        "pi": pi,
        "mu1": mu1,
        "mu0": mu0,
        "Sigma": Sigma_base,
        "X": X,
        "A": A,
        "Y": Y,
        "S": locations,
    }

