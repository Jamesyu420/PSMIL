import numpy as np
import time
import scipy.stats as stats


def L2norm(x1, x2):
    return np.sum((x1 - x2) ** 2)


def InsMLE(X, A, Y):
    """
    Input:
    X: Features, Y: Bag-level labels
    A: Instance-level labels
    """
    N, M, p = X.shape
    alpha = np.sum(Y) / N
    A_sum = np.sum(A)
    pi_hat = A_sum / (M * np.sum(Y))
    mu1 = np.sum(A[:, :, np.newaxis] * X, axis=(0, 1)) / A_sum
    mu0 = np.sum((1 - A)[:, :, np.newaxis] * X, axis=(0, 1)) / (M * N - A_sum)

    mu0_reshaped = mu0.reshape(1, 1, p)
    mu1_reshaped = mu1.reshape(1, 1, p)
    diff_mu0 = X - mu0_reshaped
    diff_mu1 = X - mu1_reshaped

    Sigma = np.einsum("ijk,ijl->kl", (1 - A)[:, :, np.newaxis] * diff_mu0, diff_mu0) \
          + np.einsum("ijk,ijl->kl", A[:, :, np.newaxis] * diff_mu1, diff_mu1)
    Sigma /= (M * N)

    return {
        "mu1": mu1,
        "mu0": mu0,
        "alpha": alpha,
        "pi": pi_hat,
        "Sigma": Sigma,
    }


def BagMLE(X, Y, mu1_ground, mu0_ground, Sigma_ground, pi_ground, iter=100, tol=1e-10):
    """
    Input:
    X: Features, Y: Bag-level labels
    mu1_ground: Initial mean vector for class 1
    mu0_ground: Initial mean vector for class 0
    Sigma_ground: Initial covariance matrix
    pi_ground: Initial mixing probability for positive instances on a positive bag
    """
    N, M, p = X.shape
    pi = pi_ground
    mu1 = np.array(mu1_ground)
    mu0 = np.array(mu0_ground)
    Sigma = Sigma_ground
    alpha = np.mean(Y)
    mu1_new = mu1.copy()
    mu0_new = mu0.copy()
    Sigma_new = Sigma.copy()
    pi_new = pi_ground

    for t in range(iter):
        if t == 0:
            Omega = np.linalg.inv(Sigma)
            aa = (mu0.T @ Omega @ mu0 - mu1.T @ Omega @ mu1) / 2 + np.log(pi_new / (1 - pi_new))
            delta = Omega @ (mu1 - mu0)
            pi_im = 1 - 1 / (1 + np.exp(X @ delta + aa))

            eps = np.finfo(np.float64).eps
            pi_im[pi_im < eps] = eps
            pi_im[pi_im > 1 - eps] = 1 - eps

        Y_reshape = Y[:, np.newaxis]
        Y_pi_im = Y_reshape * pi_im
        pi_new = np.sum(Y_pi_im) / (M * np.sum(Y))

        mu1_new = np.sum(X * Y_pi_im[:, :, np.newaxis], axis=(0, 1)) / np.sum(Y_pi_im)
        mu0_new = np.sum(X * (1 - Y_pi_im)[:, :, np.newaxis], axis=(0, 1)) / np.sum(1 - Y_pi_im)

        Y_expanded = Y[:, np.newaxis, np.newaxis]
        pi_im_expanded = pi_im[:, :, np.newaxis]

        diff_mu1_new = X - mu1_new
        diff_mu0_new = X - mu0_new

        Sigma_new = np.einsum("ijk,ijl->kl", Y_expanded * pi_im_expanded * diff_mu1_new, diff_mu1_new) \
                  + np.einsum("ijk,ijl->kl", (1 - Y_expanded * pi_im_expanded) * diff_mu0_new, diff_mu0_new)
        Sigma_new /= (N * M)

        Omega = np.linalg.inv(Sigma_new)
        aa = (mu0_new.T @ Omega @ mu0_new - mu1_new.T @ Omega @ mu1_new) / 2 + np.log(pi_new / (1 - pi_new))
        delta = Omega @ (mu1_new - mu0_new)
        pi_im = 1 - 1 / (1 + np.exp(X @ delta + aa))

        dist = L2norm(mu1, mu1_new) + L2norm(mu0, mu0_new) + L2norm(Sigma, Sigma_new) + L2norm(pi, pi_new)
        if dist < tol:
            break

        mu1 = mu1_new.copy()
        mu0 = mu0_new.copy()
        Sigma = Sigma_new.copy()
        pi = pi_new

    return {
        "mu1": mu1,
        "mu0": mu0,
        "alpha": alpha,
        "pi": pi,
        "Sigma": Sigma,
        "pi_im": pi_im,
        "iter": t,
    }


def SubMLE(X, Y, A, mu1_ground, mu0_ground, Sigma_ground, pi_ground, est,
           alpha_n=-4.5, iter=100, tol=1e-10, seed=0):
    """
    Input:
    X: Features, Y: Bag-level labels
    mu1_ground: Initial mean vector for class 1
    mu0_ground: Initial mean vector for class 0
    Sigma_ground: Initial covariance matrix
    pi_ground: Initial mixing probability for positive instances on a positive bag
    est: Bag-based MLE
    alpha_n: alpha_n is used to control the overall subsampling fraction
    """
    N, M, p = X.shape
    np.random.seed(seed)

    mu1_hat, mu0_hat, Sigma_hat, pi_hat = est["mu1"], est["mu0"], est["Sigma"], est["pi"]

    Sigma_hat = Sigma_hat + 1e-10 * np.eye(Sigma_hat.shape[0])
    beta_hat = np.linalg.solve(Sigma_hat, mu1_hat - mu0_hat)

    gamma_im = np.exp(alpha_n + np.sum(X * beta_hat, axis=2))
    gamma_im = gamma_im / (1 + gamma_im) * Y[:, np.newaxis]
    gamma = np.sum(gamma_im) / (M * np.sum(Y))

    s_im = np.random.binomial(1, gamma_im.flatten()).reshape(N, M)
    s_a1 = s_im * A

    alpha = np.mean(Y)
    pi_hat = pi_ground
    mu1 = mu1_ground
    mu0 = mu0_ground
    Sigma = Sigma_ground

    mu1_new, mu0_new, Sigma_new, pi_new = mu1.copy(), mu0.copy(), Sigma.copy(), pi_hat
    Y_expanded = Y[:, np.newaxis, np.newaxis]

    eps = np.finfo(np.float64).eps
    for t in range(iter):
        Sigma = Sigma + eps * np.eye(Sigma.shape[0])
        Omega = np.linalg.inv(Sigma)
        aa = (mu0.T @ Omega @ mu0 - mu1.T @ Omega @ mu1) / 2 + np.log(pi_new / (1 - pi_new))
        delta = Omega @ (mu1 - mu0)
        pi_im = 1 - 1 / (1 + np.exp(X @ delta + aa))

        pi_im[pi_im < eps] = eps
        pi_im[pi_im > 1 - eps] = 1 - eps

        s_pi_im = s_im * pi_im
        combined_term = Y_expanded * (pi_im[:, :, np.newaxis] + s_a1[:, :, np.newaxis] - s_pi_im[:, :, np.newaxis])

        pi_new = np.sum(combined_term) / (M * np.sum(Y))

        mu1_new = np.sum(combined_term * X, axis=(0, 1)) / np.sum(combined_term, axis=(0, 1))
        mu0_new = np.sum((1 - combined_term) * X, axis=(0, 1)) / np.sum(1 - combined_term, axis=(0, 1))

        diff_mu1 = X - mu1_new
        diff_mu0 = X - mu0_new
        term1 = combined_term * diff_mu1
        term2 = (1 - combined_term) * diff_mu0
        Sigma_new = np.einsum("ijk,ijl->kl", term1, diff_mu1) + np.einsum("ijk,ijl->kl", term2, diff_mu0)
        Sigma_new /= (N * M)

        Sigma_new = Sigma_new + eps * np.eye(Sigma_new.shape[0])
        Omega_new = np.linalg.inv(Sigma_new)
        aa = (mu0_new.T@Omega_new@mu0_new-mu1_new.T@Omega_new@mu1_new)/2+np.log(pi_new/(1-pi_new))
        delta = Omega_new @ (mu1_new - mu0_new)
        pi_im = 1 - 1 / (1 + np.exp(X @ delta + aa))

        pi_im[pi_im < eps] = eps
        pi_im[pi_im > 1 - eps] = 1 - eps

        dist = L2norm(mu1, mu1_new) + L2norm(mu0, mu0_new) + L2norm(Sigma, Sigma_new) + L2norm(pi_hat, pi_new)
        if dist < tol:
            break

        mu1, mu0, Sigma, pi_hat = mu1_new.copy(), mu0_new.copy(), Sigma_new.copy(), pi_new

    return {
        "mu1": mu1,
        "mu0": mu0,
        "alpha": alpha,
        "pi": pi_hat,
        "Sigma": Sigma,
        "pi_im": pi_im,
        "iter": t,
        "prop": gamma,
    }

