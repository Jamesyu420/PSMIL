# Code Review Note: PSMIL Repository vs. Journal Article

**Paper:** Yu, B., Li, X., Zhou, J., and Wang, H. "Detecting Breast Carcinoma Metastasis on Whole-Slide Images by Partially Subsampled Multiple Instance Learning." *Submitted to the Annals of Applied Statistics.*

**Reviewed Directories:** `Simulation/`, `Robustness/`, `RealDataAnalysis/`

---

## Summary of Findings

After a thorough line-by-line comparison of the code against every methodological detail in the paper, the following issues were identified. They are organized by severity.

---

## 1. CRITICAL BUG: Inconsistent Omega in SubMLE E-step (All Files)

**Affected files:** Every `estimation.py` across all directories:
- `Simulation/simucode_Study1/estimation.py` (line 210)
- `Simulation/simucode_Study2/estimation.py` (line 210)
- `Simulation/simucode_Study3/estimation.py` (line 210)
- `Simulation/simucode_Study4/estimation.py` (line 218, and also `SubMLEpure` at line 315)
- `Robustness/Study1_hetePi/estimation.py` (line 210)
- `Robustness/Study2_SpatialCorr_A/estimation.py` (line 210)
- `Robustness/Study3_SpatialCorr_X/estimation.py` (line 210)
- `Robustness/Study4_ConIndep/estimation.py` (line 210)
- `RealDataAnalysis/estimation.py` (line 218)

**Description:** In the `SubMLE` function, after the M-step computes new parameter estimates, the E-step re-computes the posterior probability `pi_im`. The intercept term `aa` is computed as:

```python
Omega_new = np.linalg.inv(Sigma_new)
aa = (mu0_new.T @ Omega_new @ mu0_new - mu1_new.T @ Omega @ mu1_new) / 2 + np.log(pi_new / (1 - pi_new))
```

Here, the first quadratic form uses `Omega_new` (the newly inverted precision matrix), but the second quadratic form uses `Omega` (from the **previous** iteration, defined earlier at the top of the loop). Both should use `Omega_new`:

```python
aa = (mu0_new.T @ Omega_new @ mu0_new - mu1_new.T @ Omega_new @ mu1_new) / 2 + np.log(pi_new / (1 - pi_new))
```

**Paper reference:** Equation (3) defines α₀ = (μ₀ᵀΩμ₀ − μ₁ᵀΩμ₁)/2 + log(π/(1−π)), where a single, consistent Ω is used throughout.

**Impact:** This causes the posterior probability to be computed with a hybrid of old and new precision matrices during each EM iteration. The `BagMLE` function does NOT have this bug — its E-step correctly uses the same `Omega = np.linalg.inv(Sigma_new)` for both terms (e.g., `Simulation/simucode_Study1/estimation.py`, lines 106–109). The bug is unique to `SubMLE` (and `SubMLEpure` in Study 4).

**Severity:** HIGH. This directly corrupts the EM iteration for the SMLE estimator. While the EM may still converge (since it updates iteratively), the convergence path and possibly the final estimates are affected.

---

## 2. CRITICAL: Robustness Study 3 (ConIndep) Does Not Generate Data per Equation (9)

**Affected file:** `Robustness/Study3_ConIndep/simu.py`

**Description:** The paper (Section 5.4) explicitly states:

> "We slightly modify the setting of simulation STUDY 3 again so that the conditional independence assumption about Aᵢₘ is violated. Specifically, we generate Aᵢₘs according to (9) so that ∑ₘAᵢₘ > 0 is always satisfied when Yᵢ = 1."

Equation (9) defines a **constrained** distribution:

P(Aᵢ = v | Yᵢ = 1) = {1 − (1 − π)ᴹ}⁻¹ ∏ₘ πᵛᵐ (1 − π)¹⁻ᵛᵐ,  where ∑ₘ vₘ > 0

This introduces **conditional dependence** among Aᵢₘs within the same bag.

However, the code uses the standard **independent** Bernoulli generation (equation (8)):

```python
def DataGen(mu1, mu0, Sigma, N, M, lambda0=0.5, pi0=0.05, seed=0):
    ...
    for i in range(N):
        if Y[i] == 0:
            A[i, :] = 0
        else:
            A[i, :] = stats.bernoulli.rvs(pi0, size=M)
```

The code instead uses a small M = 100 (instead of M = 1000 used in Simulation Study 3), so that some positive bags naturally end up with all Aᵢₘ = 0 (probability ≈ (1−0.06)¹⁰⁰ ≈ 0.2%). The code then counts these violations:

```python
Violated.append(np.sum((np.sum(A, axis=1) > 0) != Y))
```

**Key difference:** The paper's equation (9) generates **conditionally dependent** Aᵢₘs with a guaranteed constraint (∑Aᵢₘ > 0), while the code generates **conditionally independent** Aᵢₘs that merely happen to sometimes violate the bag constraint. These are fundamentally different data-generating processes. The paper's theoretical analysis in Section 5.4 specifically addresses the dependence structure introduced by equation (9), not the occasional violation from independent sampling.

**Severity:** HIGH. The robustness claim against conditional independence violation is not properly tested by the code.

---

## 3. CRITICAL: Missing Code for Robustness Section 5.3 (Spatial Dependence of Xᵢₘ)

**Description:** The paper discusses four robustness scenarios in Section 5:
- Section 5.1: Heterogeneous mixing probability πᵢ → `Robustness/Study1_hetePi/` ✓
- Section 5.2: Spatial independence assumption for Aᵢₘ → `Robustness/Study2_SpatialCorr/` ✓
- **Section 5.3: Spatial independence assumption for Xᵢₘ** → **NO CODE** ✗
- Section 5.4: Conditional independence assumption about Aᵢₘ → `Robustness/Study3_ConIndep/` (with issue #2)

Section 5.3 describes generating Xᵢₘ from a spatially dependent Gaussian random field with correlation cov(ϵᵢ(s₁), ϵᵢ(s₂)) = exp(−‖s₁ − s₂‖/ϕ)Σ, where locations Rᵢₘ are on a disk with radius r = c√M and correlation range ϕ = 0.3.

The paper claims (Theorem 4) that the BMLE remains √(NM)-consistent under this spatial dependence and presents results in the "middle right panel of Figure 6". However, there is no code implementing this data-generating process with spatially correlated features.

**Severity:** HIGH. One of the four robustness studies shown in the paper has no corresponding code in the repository.

---

## 4. Parameter Discrepancy: Feature Dimension p in Simulation Studies 1–3

**Affected files:**
- `Simulation/simucode_Study1/simu.py` (line 20: `p = 20`)
- `Simulation/simucode_Study2/simu.py` (line 45: `p = 20`)
- `Simulation/simucode_Study3/simu.py` (line 21: `p = 20`)

**Description:** The paper (Section 4) states:

> "For computational simplicity, only the first 50 dimensions of the feature vector are used."

The code for Simulation Studies 1–3 uses `p = 20`, not `p = 50`. In contrast:
- `Simulation/simucode_Study4/simu.py` correctly uses `p = 50` (line 24)
- All `Robustness/` studies correctly use `p = 50`

**Severity:** MEDIUM. The simulations were run with 20 dimensions rather than the 50 stated in the paper. While the qualitative conclusions likely hold, the exact numerical results (MSE values) shown in Figures 3–5 cannot be reproduced with this code.

---

## 5. Subsampling Fraction γ Computed Over All Bags (Studies 1–3)

**Affected files:**
- `Simulation/simucode_Study1/estimation.py` (lines 156–158)
- `Simulation/simucode_Study2/estimation.py` (lines 156–158)
- `Simulation/simucode_Study3/estimation.py` (lines 156–158)
- `Robustness/Study1_hetePi/estimation.py` (lines 156–158)
- `Robustness/Study2_SpatialCorr/estimation.py` (lines 156–158)
- `Robustness/Study3_ConIndep/estimation.py` (lines 156–158)

**Description:** The paper defines the subsampling fraction γ (Section 3.3) as:

γ = (M ∑ᵢ Yᵢ)⁻¹ ∑ᵢ ∑ₘ Yᵢ γᵢₘ

This averages only over instances in **positive bags**. The code in the above files computes:

```python
gamma_im = np.exp(alpha_n + np.sum(X * beta_hat, axis=2))
gamma_im = gamma_im / (1 + gamma_im)
gamma = np.sum(gamma_im) / (M * N)        # ← averages over ALL bags
```

Meanwhile, `Simulation/simucode_Study4/estimation.py` and `RealDataAnalysis/estimation.py` correctly compute γ as:

```python
gamma_im = gamma_im / (1 + gamma_im) * Y[:, np.newaxis]   # ← zero out negative bags
gamma = np.sum(gamma_im) / (M * np.sum(Y))                  # ← averages over positive bags
```

**Impact on estimation:** The estimation algorithm itself is NOT affected, because the combined_term in the M-step is always multiplied by Y, which zeroes out negative-bag contributions regardless. However:
1. The **reported** subsampling fraction `gamma` is incorrect (lower than the true fraction among positive bags), which affects the x-axis labels in Figure 4.
2. Subsampling indicators `s_im` are also generated for negative bags (where the paper requires Sᵢₘ = 0 for Yᵢ = 0). While these don't affect estimation (masked out by Y in the M-step), this violates the paper's definition.

**Severity:** LOW-MEDIUM. Does not affect estimation correctness, but the reported subsampling fraction is systematically lower than what the paper defines, making the x-axis of Figure 4 potentially inaccurate.

---

## 6. Robustness Study 3 Uses M = 100 Instead of M = 1000

**Affected file:** `Robustness/Study3_ConIndep/simu.py` (line 59: `M = 100`)

**Description:** The paper states (Section 5.4):

> "We slightly modify the setting of simulation STUDY 3 again..."

Simulation Study 3 uses M = 1000. The robustness study code uses M = 100 with the comment `# M not too large`. The paper does not mention reducing M for this study. This reduction was likely done to increase the probability that positive bags have all negative instances (enabling the "violation" scenario), but this departs from the paper's stated experimental design.

**Severity:** LOW-MEDIUM. The paper implies M = 1000 should be used (matching Study 3), but M = 100 was chosen to make violations observable. This is not explicitly stated in the paper.

---

## 7. Minor: Study 1 R Plotting Code Uses Dummy Parameters

**Affected file:** `Simulation/simucode_Study1/plot_snr_new.R` (lines 10–17)

**Description:** The R code defines dummy parameters for SNR computation:

```r
p = 50; replication = 500
mu1.true <- rep(1, p); mu0.true <- rep(-1, p)
sigma2List <- c(0.5, 1, 4, 9)
for (sigma2 in sigma2List) {
    Sigma = diag(sigma2, p)
    SNR <- c(SNR, t(mu1.true - mu0.true) %*% solve(Sigma) %*% (mu1.true - mu0.true))
}
```

These dummy values (`mu1 = 1`, `mu0 = -1`, diagonal Σ) do not match the actual simulation parameters (loaded from `para_est_KmeansInsInit.pkl`). Also, `p = 50` in R but `p = 20` in the Python simulation. The SNR values are computed but never actually used in the plots.

**Severity:** LOW. The SNR calculation is vestigial code and does not affect the actual plotting results.

---

## 8. Minor: Double Normalization is Not an Issue But Worth Noting

**Affected files:** `RealDataAnalysis/gentrain.py`, `RealDataAnalysis/sin_gentest.py`

**Description:** The feature extraction pipeline normalizes images twice: first to [0, 1] by dividing by 255, and then applies ImageNet normalization `transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`. This is actually the standard pipeline for Vision Transformers expecting ImageNet-normalized inputs, so both steps are correct and intentional. The same procedure is applied consistently to both training (`gentrain.py`) and testing (`sin_gentest.py`).

**Severity:** NONE. Correct implementation, consistent across train/test.

---

## 9. Minor: Real Data Bag Probability Computed Over Tissue Instances Only

**Affected file:** `RealDataAnalysis/pred.py` (lines 114, 117)

**Description:** The paper (Section 6.3) defines the bag-level prediction as:

Ŷᵢ = 1 − ∏ₘ (1 − π̂ᵢₘ)

which takes the product over all M instances. The code zeros out non-tissue instances:

```python
probest_new[mask_tissue_new == 0] = 0
result = probest_new
eval_cont[method]['bag_prob'].append(1 - np.exp(np.sum(np.log(1 - result))))
```

When `probest_new = 0`, we have `log(1 - 0) = 0`, so non-tissue instances contribute a factor of 1 to the product. This effectively computes the product only over tissue instances. Since non-tissue instances (paraffin wax background) carry no diagnostic information, this is arguably more sensible than the paper's formula, but it differs from the stated methodology.

**Severity:** LOW. This is a reasonable practical choice that doesn't misrepresent the method, but it differs from the paper's formula.

---

## 10. Minor: Instance-Level Prediction Threshold

**Affected file:** `RealDataAnalysis/pred.py` (lines 129–131)

**Description:** For computing instance-level Precision, Recall, and F1, the code uses the mean of predicted probabilities as the decision threshold:

```python
eval_cont[method]['ins_Prec'].append(precision_score(ins_true, ins_pred > np.mean(ins_pred)))
```

The paper does not specify what threshold is used for these metrics. This mean-based threshold is a common practice but is not explicitly described in the paper.

**Severity:** LOW. This does not affect AUC or AUPRC (which are threshold-free).

---

## Verification: Items Confirmed Correct

The following key aspects of the code were verified to be correctly implemented:

1. **IMLE (InsMLE):** Closed-form estimators for π̂, μ̂₁, μ̂₀, Σ̂ match the paper's formulas exactly.
2. **BagMLE EM algorithm:** The E-step posterior π_im = exp(α₀ + Xᵀβ)/(1 + exp(α₀ + Xᵀβ)) and M-step updates for π, μ₁, μ₀, Σ are all correct and consistent with the paper's equations (2)–(3).
3. **SubMLE combined weights:** The EM combined weight w_im = Yi × [π_im(1−Sim) + Aim × Sim] correctly handles the three scenarios (negative bags, non-subsampled instances, and subsampled instances).
4. **Subsampling probability:** β̂ = Σ̂⁻¹(μ̂₁ − μ̂₀) and γ_im = exp(αₙ + Xᵀβ̂)/(1 + exp(αₙ + Xᵀβ̂)) match the paper's equation (4).
5. **Prediction formula:** The instance-level π̂_im and bag-level Ŷ_i computations in `pred.py` match the paper's Section 6.3.
6. **Data generation:** Standard DataGen function correctly implements the model: Y ~ Bernoulli(α), Aim ~ Bernoulli(π) for Yi=1, Xim ~ N(μ_Aim, Σ).
7. **MSE computation:** MSE(μ̂₁) = p⁻¹ ‖μ̂₁ − μ₁‖² and MSE(Ω̂) = p⁻² ‖Ω̂ − Ω‖_F² are computed correctly.
8. **Robustness Study 1 (hetePi):** Heterogeneous πᵢ are correctly sampled from empirical distribution of CAMELYON16 positive instance proportions.
9. **Robustness Study 2 (SpatialCorr):** Spatially varying πᵢ(r) = πᵢ × p(r) with p(r) = sin(r₁)sin(r₂) normalized to [0.8, 1] matches the paper.
10. **Study 4:** Pilot sample fraction experiment is correctly implemented with sub-sampling of training data for β̂ estimation.

---

## Summary Table

| # | Issue | Severity | Files Affected |
|---|-------|----------|----------------|
| 1 | SubMLE uses mixed `Omega_new`/`Omega` in E-step | **CRITICAL** | All `estimation.py` (8 files) |
| 2 | Robustness Study 3 data generation does not match equation (9) | **CRITICAL** | `Robustness/Study3_ConIndep/simu.py` |
| 3 | Missing code for Section 5.3 (spatial dependence of Xᵢₘ) | **CRITICAL** | `Robustness/` (missing directory) |
| 4 | Simulation Studies 1–3 use p=20, paper says p=50 | MEDIUM | 3 `simu.py` files |
| 5 | Subsampling fraction γ computed over all bags | LOW-MEDIUM | 6 `estimation.py` files |
| 6 | Robustness Study 3 uses M=100 instead of M=1000 | LOW-MEDIUM | `Robustness/Study3_ConIndep/simu.py` |
| 7 | R code uses dummy parameters for unused SNR | LOW | `plot_snr_new.R` |
| 8 | Bag probability over tissue instances only | LOW | `RealDataAnalysis/pred.py` |
| 9 | Ad-hoc threshold for instance P/R/F1 | LOW | `RealDataAnalysis/pred.py` |

---

*Note: No code files were modified during this review. This document is for reference only.*
