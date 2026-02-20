import os

NUM_CPU = len(os.sched_getaffinity(0))
print(f"Number of CPUs: {NUM_CPU}")
NUM_THREADS = 1
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(NUM_THREADS)
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)

NUM_PROCESS = int(NUM_CPU // NUM_THREADS)
print(f"Number of PROCESSs: {NUM_PROCESS}")

from estimation import *
from generation import *
import numpy as np  
import time 
import pickle  
import multiprocessing as mp 


Nlist = np.array([50, 100, 200, 500, 1000])
M = 1000
p = 50
rep = 500

phi = 0.3
rank = 50
alphaN = 0

np.random.seed(0)

with open("/mnt/PSMIL_REVISION/Simulation/para_est_KmeansInsInit.pkl", "rb") as file:
    data = pickle.load(file)

mu1 = data["ins"]["mu1"][:p]
mu0 = data["ins"]["mu0"][:p]
Sigma = data["ins"]["Sigma"][:p, :p]
pi0 = data["ins"]["pi"]
alpha0 = data["ins"]["alpha"]
Omega = np.linalg.inv(Sigma)


def simulation(r):
    ErrMu1_ins = []
    ErrMu1_bag = []
    ErrMu1_com = []
    ErrMu0_ins = []
    ErrMu0_bag = []
    ErrMu0_com = []
    ErrSigma_ins = []
    ErrSigma_bag = []
    ErrSigma_com = []
    ErrPi_ins = []
    ErrPi_bag = []
    ErrPi_com = []

    R = 0.03 * np.sqrt(M)
    locations = sample_locations_unit_disk(M, seed=r + 1000, radius=R)
    L, r_diag = pivoted_cholesky_kernel(locations, phi, rank=rank)

    for N in Nlist:
        data = DataGenSpatialX(
            mu1,
            mu0,
            Sigma,
            N,
            M,
            alpha0,
            pi0,
            phi,
            rank=rank,
            seed=r * 10000 + N,
            locations=locations,
            L=L,
            r_diag=r_diag,
        )
        X, Y, A = data["X"], data["Y"], data["A"]

        ins = InsMLE(X, A, Y)
        bag = BagMLE(X, Y, mu1, mu0, Sigma, pi_ground=pi0, iter=2000, tol=1e-6)
        com = SubMLE(X, Y, A, mu1, mu0, Sigma, pi0, bag, alpha_n=alphaN, iter=1000, tol=1e-6, seed=0)

        ErrMu1_ins.append(L2norm(mu1, ins["mu1"]) / p)
        ErrMu1_bag.append(L2norm(mu1, np.array(bag["mu1"])) / p)
        ErrMu1_com.append(L2norm(mu1, np.array(com["mu1"])) / p)

        ErrMu0_ins.append(L2norm(mu0, ins["mu0"]) / p)
        ErrMu0_bag.append(L2norm(mu0, np.array(bag["mu0"])) / p)
        ErrMu0_com.append(L2norm(mu0, np.array(com["mu0"])) / p)

        ErrSigma_ins.append(np.linalg.norm(Omega - np.linalg.inv(ins["Sigma"]), ord="fro") ** 2 / p ** 2)
        ErrSigma_bag.append(np.linalg.norm(Omega - np.linalg.inv(bag["Sigma"]), ord="fro") ** 2 / p ** 2)
        ErrSigma_com.append(np.linalg.norm(Omega - np.linalg.inv(com["Sigma"]), ord="fro") ** 2 / p ** 2)

        ErrPi_ins.append(L2norm(pi0, ins["pi"]))
        ErrPi_bag.append(L2norm(pi0, np.array(bag["pi"])))
        ErrPi_com.append(L2norm(pi0, np.array(com["pi"])))

    results = (
        ErrMu1_ins, ErrMu1_bag, ErrMu1_com,
        ErrMu0_ins, ErrMu0_bag, ErrMu0_com,
        ErrSigma_ins, ErrSigma_bag, ErrSigma_com,
        ErrPi_ins, ErrPi_bag, ErrPi_com,
    )
    print(r)
    return results


if __name__ == "__main__":
    s1 = time.time()
    with mp.Pool(NUM_PROCESS) as pool:
        B = pool.map(simulation, range(rep))
    s2 = time.time()
    print(s2 - s1)

    BB = np.array(B)
    save_dir = "/mnt/PSMIL_REVISION/Simulation/Spatial_X_Robustness/res/"
    os.makedirs(save_dir, exist_ok=True)

    np.savetxt(save_dir + "mu1_ins.csv", BB[:, 0, :], delimiter=",")
    np.savetxt(save_dir + "mu1_bag.csv", BB[:, 1, :], delimiter=",")
    np.savetxt(save_dir + "mu1_com.csv", BB[:, 2, :], delimiter=",")

    np.savetxt(save_dir + "mu0_ins.csv", BB[:, 3, :], delimiter=",")
    np.savetxt(save_dir + "mu0_bag.csv", BB[:, 4, :], delimiter=",")
    np.savetxt(save_dir + "mu0_com.csv", BB[:, 5, :], delimiter=",")

    np.savetxt(save_dir + "Sigma_ins.csv", BB[:, 6, :], delimiter=",")
    np.savetxt(save_dir + "Sigma_bag.csv", BB[:, 7, :], delimiter=",")
    np.savetxt(save_dir + "Sigma_com.csv", BB[:, 8, :], delimiter=",")

    np.savetxt(save_dir + "pi_ins.csv", BB[:, 9, :], delimiter=",")
    np.savetxt(save_dir + "pi_bag.csv", BB[:, 10, :], delimiter=",")
    np.savetxt(save_dir + "pi_com.csv", BB[:, 11, :], delimiter=",")

    with open(save_dir + "meta.txt", "w", encoding="utf-8") as f:
        f.write(f"Nlist={Nlist.tolist()}\n")
        f.write(f"M={M}\n")
        f.write(f"p={p}\n")
        f.write(f"rep={rep}\n")
        f.write(f"phi={phi}\n")
        f.write(f"rank={rank}\n")

