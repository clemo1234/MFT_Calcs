# Review notes on `core/` mean-field code

These are issues found while reading `core/main.py`, `core/utils/` and `core/group_files/groups.json` and re-running parts of the calculation with an independent solver. Each item has a severity, the evidence, and a suggested fix. Items marked **question** may be deliberate conventions that need confirming.

Notation: F(h,k; β,γ) is the free energy built in `main.py`, with c = ln Σ |C| exp(h Re χ_F/n_F + k Re χ_A/n_A), t = ∂c/∂h, u = ∂c/∂k, d = 4.

## Summary

| # | Severity | Where | Issue |
|---|---|---|---|
| 1 | **High: wrong results** | `main.py:52` | Search box (h,k) ∈ [0,50]² excludes k < 0. For γ < 0 the true minimum often has k < 0. |
| 2 | **High (if used for these groups)** | `utils/expansion.py:10` | The fundamental character is always divided by 4. This is correct only for the SU(4) subgroups. |
| 3 | **High (if used for these groups)** | `groups.json`, `utils/__init__.py:62-66` | BT, BO, BI and S108–S1080 have no `ADJOINT_DIMS`, so the adjoint is silently normalised by 1. |
| 4 | Medium: crash | `utils/__init__.py:60-61` | `2_A7` and `G6` have `MULT_ADJOINT: false` but a nested `ADJOINT_REP`, so a 2-D array reaches `mft_expansion`. |
| 5 | Medium: data loss | `Data_Files/` | 10 of 57 result files are truncated JSON and do not load. |
| 6 | Low: interpretation | `crits_hk` output | Where t or u saturates, F is flat in h or k, so the stored (h,k) is arbitrary there. |
| 7 | Low | `main.py:52` | Upper bound 50 is below the true h ≈ 2(d−1)β t³ → 6β once β > 8.3. It appears benign because F is flat there (see 6). |
| 8 | Low | `utils/__init__.py:30-45` | Importing `utils` increments `temp.json`'s run counter, and `NUM_RUNS` is undefined if `temp.json` is missing. |
| 9 | Low | `mft_fullcode.py:18` | `Gauge_Group(3)` is missing the `group_elements` argument, so the script raises `TypeError`. |
| 10 | Note | `reference_file.py` | Uses different conventions: /3, Re χ² as the adjoint, and μ = 1 − 2u + t². Results from it are not comparable with `core/`. |
| 11 | Performance | `main.py:50-58` | `differential_evolution` with popsize 250 and tol 1e-14 takes ~8 s and ~50k evaluations per (β,γ). A 63×400 scan costs ~55 CPU-hours. |

## Details

### 1. k ≥ 0 bound gives wrong minima for γ < 0
The gradient of F is ∇F = d·S·r, where S is the covariance matrix of (Re χ_F/n_F, Re χ_A/n_A) and is positive definite, and r = (h − 2(d−1)β t³, k − 2(d−1)γ u³). Stationary points are therefore exactly h = 2(d−1)β t³ and k = 2(d−1)γ u³. For γ < 0 and u > 0 this requires **k < 0**, which lies outside `bounds=[(0, 50), (0, 50)]`. Differential evolution then returns the disordered point (0,0) or a point on the k = 0 edge.

Evidence: I re-ran `A5_trialNum142` (β ∈ [7.8, 9.5] × 63, γ ∈ [−11.8, 3.8] × 400, `3^{(0)}` adjoint) on the identical grid without the bound.
- The order parameter differs by more than 1e-3 at **7.4% of the 25,200 points**. Every one has γ < 0, and every one has k < 0 at the true minimum. Elsewhere the two agree to within ~1e-3.
- Example: at β = 8.321, γ = −5.740 the true minimum is (h,k) = (35.26, −21.48) with F = −16.5687, an ordered phase. The code returns (0,0) with F = −16.3774.
- I spot-checked BT at 4 points and the bound happened not to matter there. Other groups' γ < 0 regions should be re-checked.

Fix: allow k < 0 (and h < 0 for groups without centre symmetry), e.g. `bounds=[(-60, 60), (-60, 60)]`.

### 2. Fundamental normalisation hard-coded to 4 (**question**)
`expansion.py` uses `h*sp.re(expr_f)/4` for every group. χ_F(identity) is 4 for the SU(4) subgroups (A5, C4_A5, 2_A7, G6, …), so those are fine. It is 2 for BT, BO and BI and 3 for S108–S1080. The `FUNDAMENTAL_DIM` key exists in `groups.json` but is never read.
Suggested: divide by `FUNDAMENTAL_REP[0]`, i.e. χ_F(identity).

### 3. Adjoint normalisation missing for the SU(2) and SU(3) subgroups (**question**)
BT, BO, BI and S108–S1080 have no `ADJOINT_DIMS`, so `adjoint_dim = 1` with only a printed warning. Then u reaches 3 (BT) or 8 (S1080) instead of 1, which rescales γ.
Suggested: default to `ADJOINT_REP[0]`, i.e. χ_A(identity). This equals `ADJOINT_DIMS` for every group that has it.

### 4. `2_A7`, `G6` crash
With `MULT_ADJOINT: false`, `ADJOINT_REP = np.array([[...]])` has shape (1, n). `zip(...)` in `mft_expansion` then yields one row and `sp.re` receives a list. Reproducing that loop raises `AttributeError: 'list' object has no attribute 'is_extended_real'`.
Suggested: unwrap a single nested list regardless of `MULT_ADJOINT`.

### 5. Truncated result files
These end mid-file (e.g. `A5_trialNum103` stops at `"adjoint_dim":`):
`A5_trialNum103, 104, 105, 137` and `BO_trialNum4, 6, 7, 8, 9, 10`.
They were likely interrupted while writing. Consider writing to a temp file and renaming, or saving `.npz`.

### 6. Stored (h,k) arbitrary in saturated regions
When u → 1, ∂F/∂k → 0 over a wide range of k. Example: BT at β = 4, γ = 0.2 gives k = 49.73 and k = 22.32 with identical F. Here t, u and F are meaningful but `crits_hk` is not. Solving r = 0 directly gives the canonical k = 2(d−1)γu³.

### 11. Performance (see proposal)
F is linear in the couplings: F = A(h,k) − β B(h,k) − γ C(h,k). Tabulating A, B and C once on an (h,k) grid, keeping only the lower convex hull of (B, C, A), taking a batched argmin, and then running a vectorised Newton solve on r = 0 reproduces DE to within ~1e-10 in F.
- Full 63×400 A5 scan: ~8 s on one core, versus ~55 CPU-hours.
- Phase boundaries can be bisected on ΔF between branches to ~1e-14 in γ. A 63×50 grid plus tracing reproduces the 63×400 boundaries exactly in under 2 s.
