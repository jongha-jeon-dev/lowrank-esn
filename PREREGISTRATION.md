# Protocol: low-rank reservoir re-experiment (written 2026-12-01)

> This is an English translation of the protocol and its change log. The original was written in Korean on the dates
> given below, before the corresponding runs; the translation was made on 2026-12-03 and changes no content.
> The protocol was not deposited in a public registry. Notes in square brackets were added in translation.
> Statement numbers refer to the internal theory note of the time; in the manuscript, "Proposition 1" is the latent
> recursion, "Proposition 3" the closed-loop reduction, and "Proposition 5" corresponds to the corollary on the dimension
> of generated signals together with the necessary rank. The quantity called "core" in the original, the r x r matrix
> V^T U and the state z = V^T x, is called "latent matrix" and "latent state" here and in the manuscript.

Fixed before the experiments are run. Any later change to this document is recorded, with its reason, in the change log
at the end.

## 0. What had already been seen (stated openly)
- The old result tables [of an earlier manuscript; not in this repository] were recomputed. With the best setting chosen
  for each method, low rank was ahead by 15-28% on Logistic and Lorenz and behind by about 30% on NARMA10. The old
  experiments, however, selected settings on test-segment scores, and their code no longer exists.
- With the new code, one setting (leak 0.6, sr 0.8, input 0.5, seed 0) was run once on Henon, Lorenz and NARMA10 (smoke test).
- A memory-capacity simulation (N = 300) was run once: with linear units MC is about r; with tanh units MC is near r and
  below that of a sparse reservoir.

## 1. Questions
- Q1. A low-rank reservoir W = U V^T decomposes exactly into a closed recursion for the r-dimensional latent state
  z = V^T x and an N-dimensional feature expansion on top of it (theory). Is this structure confirmed numerically?
- Q2. At equal N, how much does the rank r limit the memory capacity?
- Q3. With settings selected fairly, does low rank predict better or worse than the full-rank baselines (sparse, dense,
  orthogonal)? On which tasks?
- Q4. Does a low-rank reservoir perform like a "small reservoir with r neurons", or does the N-dimensional feature
  expansion help?

## 2. Tasks (eight)
Defined in `lrrc/systems.py`. All are deterministic functions of the seed.
- Autonomous prediction (next-value prediction; free run possible): Henon (a 1.4, b 0.3, x only), Logistic (r 3.9),
  Lorenz (dt 0.02, three variables), Rossler (dt 0.1, three variables), Mackey-Glass (tau 17, sampling interval 1),
  Lorenz-96 (D 8, F 8, dt 0.05).
- Input-driven: NARMA10.
- Stochastic process: two-regime Markov-switching AR(1) (phi = 0.9 and -0.7, persistence 0.98). Only one-step prediction is scored.
- Lengths: washout 200, training 3000, validation 1000, test 2000. Inputs and targets are standardised with the mean and
  standard deviation of the training segment.

## 3. Models
- State equation: x[t+1] = (1-a) x[t] + a tanh(sr W x[t] + Win [1; u[t]]). The readout is a ridge regression on [1, x].
- N = 500. Fifteen structural variants:
  - Low rank: r in {2, 5, 10, 20, 50, 100, 200}. U and V independent standard normal, normalised by the spectral radius of V^T U.
  - Sparse: density in {0.01, 0.05, 0.2}. Dense (Gaussian). Orthogonal (QR).
  - Control "small": dense reservoirs reduced to N in {20, 50, 100} (for Q4).
- Common grid of 27 settings: leak in {0.3, 0.6, 1.0} x sr in {0.4, 0.8, 1.2} x input_scale in {0.1, 0.5, 1.0}.
  Ridge beta in {1e-10, 1e-8, 1e-6, 1e-4, 1e-2}.

## 4. Procedure
1. **Selection stage**: seeds 0-4. For each (task, variant), choose the (leak, sr, input_scale, beta) with the best
   seed-averaged validation score.
   - Track A: smallest validation one-step NRMSE.
   - Track B (the six autonomous tasks): largest mean validation valid prediction time (VPT); ties broken by smaller NRMSE.
   - Family representatives: r for low rank and the density for sparse are chosen by the same validation criterion.
2. **Evaluation stage**: seeds 100-129 (thirty; new data and new reservoirs not used in selection). Test-segment scores
   are measured with the selected settings. Test scores are not used for any selection.

## 5. Scores
- One-step NRMSE: RMSE with respect to the standardised target (mean over all dimensions).
- VPT: in a closed-loop prediction started from a teacher-forced state, the number of steps until the normalised error
  ||y_hat - y|| / sqrt(d) first exceeds 0.4. Capped at 600 steps. Starting points: 5 in validation, 10 in test (equally
  spaced); the mean is used. The share of runs hitting the cap is reported as well.

## 6. Confirmatory analysis (Q3)
- Comparison: low rank (family representative) against {sparse representative, dense, orthogonal}.
- Track A: 8 tasks x 3 baselines = 24 comparisons. Two-sided Wilcoxon signed-rank test paired by seed, on the difference
  of log NRMSE. Holm correction over all 24.
- Track B: 6 tasks x 3 = 18 comparisons. Difference of VPT, same test, Holm over 18.
- Effect sizes: geometric-mean ratio of NRMSE and mean difference of VPT, both with 95% bootstrap intervals over seeds.
- Prediction with a stated direction: **on NARMA10 low rank is worse than all three baselines.** No direction is predicted
  for the other tasks (two-sided).
- Non-significant results and results in which low rank loses are all reported in the tables.

## 7. Secondary analyses (exploratory, not confirmatory)
- Test score against r (each r at its own best setting).
- Comparison of the "small" control with low rank (equal r).
- Run time per step (by N, r and density).

## 8. Checks of the theory (Q1, Q2) - `theory_checks.py`
- T1. The recursion for z = V^T x agrees with the full simulation up to numerical error.
- T2. In the Lyapunov spectrum of the driven reservoir, N - r exponents equal log(1 - a) (a < 1).
- T3. With a linear activation, memory capacity MC <= r + 1. With tanh, MC is measured as a function of r and compared
  with full rank (exploratory).

## 9. What is not done
- The numbers of the old manuscript (its Tables 2-4) are not a reproduction target. Without the code and the data
  generation rules the same conditions cannot be recreated. All numbers of the new manuscript are outputs of this code.
- Real observational data, variation of N, and trained U and V are outside the present scope.

## Change log
- 2026-12-01 21:00, after the selection stage and before seeing results of the evaluation stage: a control "none"
  (no recurrence, W = 0; 3 leak values x 3 input scales) is added. Reason: in the selection stage the best recurrence
  strength for Henon, Logistic, Lorenz and Rossler piled up at the lower edge of the grid (0.4). This control is an
  exploratory analysis and is not part of the confirmatory comparisons of Section 6.
- 2026-12-01 21:20: the NARMA10 recursion diverged for evaluation seeds 107 and 111 and the evaluation run stopped. The
  generator was changed to discard a diverging input and redraw it from the next random stream of the same seed. The data
  of selection seeds 0-4 and of the other evaluation seeds are unchanged.
- 2026-12-01 22:00, added after seeing the main results: **exploratory experiment E1 (partial observation)**. In the main
  results the control without recurrence was best on the fully observed tasks. To test directly the reading that the rank
  controls memory, Lorenz (`lorenz_x`) and Rossler (`rossler_x`) with only the first coordinate observed and predicted are
  added. Structures: low rank r in {1, 2, 3, 5, 10, 20, 50, 100, 200}, sparse 0.05, dense, orthogonal, no recurrence.
  Procedure and scores as in the main experiment (selection seeds 0-4, evaluation seeds 100-129). Expectations written
  before the run: (i) no recurrence and r = 1 have a large one-step error (the closed loop is (r + 1)-dimensional, so
  below three dimensions it cannot hold the attractor; Proposition 3), (ii) the error decreases with r and approaches the
  full-rank level. Already seen in one smoke test (lorenz_x, seed 0, one setting): no recurrence 0.18, r = 1 0.020,
  r = 5 0.0002, dense 0.00001.
- Observation at the same time: the ridge beta was also mostly selected at the lower edge of the grid (1e-10). The grid
  is not changed; this is reported as a limitation.
- 2026-12-01 23:10, **exploratory experiment E2 (shaping the latent matrix)**. By Proposition 1 the memory is set by the
  r x r latent matrix V^T U. Low-rank structures with a directly designed latent matrix, W = Q A Q^T (Q: N x r with
  orthonormal columns; A a random orthogonal matrix, `lowrank_orth`, or a cyclic shift, `lowrank_cycle`), are added.
  r in {5, 10, 20, 50, 100, 200}. Tasks: Mackey-Glass, NARMA10, `lorenz_x`, `rossler_x`. Grid, selection and evaluation
  as in the main experiment. The comparison models (low rank with a random latent matrix; sparse, dense, orthogonal) are
  the existing runs of the main experiment and of E1 (same seeds, same data). Already seen: in a pilot on memory capacity
  (`pilot/latent_design_mc.py`, N = 500, sr 0.9, three seeds) the MC of the designed latent matrix at r = 50 was about 48,
  that of the random one about 21, and that of a full-rank orthogonal reservoir about 54. Expectations written before the
  run: (i) on Mackey-Glass and NARMA10, for r >= 20, the one-step NRMSE of the designed latent matrix is below that of the
  random one at equal r, (ii) the gap between the family representative of the designed latent matrix and the full-rank
  baselines is smaller than for the random one. No direction is expected for the two partially observed tasks. Test: at
  equal r, designed against random, Wilcoxon paired by seed (log NRMSE), Holm correction within this experiment.
- One smoke test just before running E2 (NARMA10, r = 50, leak 1.0, sr 0.8, input 0.1, seed 0, validation NRMSE):
  random 0.185, orthogonal 0.139, cyclic 0.158 had already been seen.
- 2026-12-02, **exploratory experiment E3 (further baselines for the shaped latent matrix)**. A survey of earlier work
  [internal note, not in this repository] showed that deterministic and structured reservoirs are already known to beat
  random ones, and that the shaped latent matrix can be read as "a small memory plus a large random feature expansion".
  Baselines are therefore added on the same four tasks with the same procedure as E2. (a) Cycle reservoir `cycle`
  (cyclic-shift topology, unit weights, input weights random as in the main experiment): sizes 50, 100, 200, 500, common
  grid of 27. (b) Time-delay ELM `tdelm`: 500 random tanh features of a delay line of the last k inputs (weights uniform
  (-1, 1) x input_scale / sqrt(k)), k in {5, 10, 20, 50, 100, 200}, grid of 3 leak values x 3 input scales. (c) NVAR /
  next-generation reservoir `ngrc2` (k in {2, 5, 10, 20, 50}, monomials up to degree 2) and `ngrc3` (k in {2, 5, 10, 20},
  up to degree 3), no grid (ridge only). The Reservoir Memory Network is not implemented (recorded as a limitation).
  **Decision rule fixed in advance**: if, on the one-step NRMSE of Mackey-Glass and NARMA10, the designed latent matrix
  (orthogonal or cyclic, chosen on validation) is not significantly worse than the validation representative of each new
  baseline family (Wilcoxon paired by seed, Holm within this experiment), the construction keeps a section of its own in
  the manuscript. If it loses significantly to some baseline family on both tasks, it is reduced to one paragraph, as an
  illustration of the theory. Seen before the run: only smoke tests of the code (recorded below).
- One smoke test just before running E3 (Mackey-Glass, seed 0, leak 1.0, sr 0.8, input 0.5, smallest validation NRMSE):
  cycle N = 200 2.8e-4, tdelm k = 20 8.7e-5, ngrc2 k = 10 5.8e-4 had already been seen.
- 2026-12-02, **pilot (graded rank, `pilot/graded_rank.py`)**. A low-rank reservoir in which five groups of neurons
  receive 0, 5, 20, 80 and 200 latent coordinates (`lowrank_graded`) was run on the validation segment of selection seeds
  0-4 only (no test segment, no evaluation seeds). Result: the lowest validation NRMSE on Lorenz-96 (0.00335), but much
  worse on Mackey-Glass (3.2e-4 against 1.05e-4 for random low rank) and NARMA10 (0.267 against 0.173). Since the
  structure does not serve both sides, it is not promoted to a full experiment.
- 2026-12-02, **exploratory experiment E5 (rank and attractor dimension)**. Question: what rank does a closed-loop
  autonomous model need to reproduce an attractor? The leak is fixed at a = 1 (the closed loop is then exactly an
  (r + d)-dimensional map; Proposition 3). Tasks: Henon (x only, d = 1, attractor dimension about 1.26), `lorenz_x`
  (about 2.06), `rossler_x` (about 2.01). Structures: random low rank r in {1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50}, dense,
  no recurrence (r = 0). Grid: 3 sr values x 3 input scales (no recurrence: 3 input scales), 5 ridge values. Selection by
  validation VPT (track B), evaluation on seeds 100-129. Additional scores (test stage, a free run of 3000 steps from the
  state at the end of training): largest Lyapunov exponent of the closed loop (per unit time), Kaplan-Yorke dimension
  (from the top min(r + d, 8) exponents), whether the run diverged, standard deviation of the output (true value 1).
  Reference values of the largest exponent: Henon 0.419, Lorenz 0.906, Rossler 0.071.
  - Expectation P1 (a consequence of Proposition 5): if r + d is below the attractor dimension, reproduction is
    impossible. That is, for r = 0 on Henon and r <= 1 on Lorenz and Rossler, the Kaplan-Yorke dimension of the closed loop
    stays below the true value and the VPT is much shorter than for the dense reservoir.
  - Hypothesis P2 (a rule of thumb that may be wrong): at r + d = ceil(2D + 1) (r = 3 for Henon, r = 5 for Lorenz and
    Rossler) the mean VPT is at least 90% of the dense one and the median largest exponent is within +-20% of the true
    value. The rule is stated to hold only if this is the case on all three tasks.
  - Seen before the run: the rank curves of E1 (VPT at r = 1, 2, 3, 5, 10, ...; leak selected on the grid) and one smoke
    test (lorenz_x, seed 0, sr 0.8, input 0.5, beta 1e-10: a check that the scores are computed).
- 2026-12-02, **results of E5 and the follow-up E5b**. Results of E5: P1 held on all three tasks (below the necessary
  rank the closed loop is not chaotic or lacks dimension). P2 was **rejected** by the criterion fixed in advance: at
  r = ceil(2D + 1) - d the VPT was 84% (Henon), 63% (Lorenz) and 67% (Rossler) of the dense one, and for Lorenz and
  Rossler the largest exponent did not match either. However, because the leak was fixed at 1, the dense reference itself
  was poor on the flows (only 53-63% of its runs chaotic; half the VPT of E1, where the leak was selected). Proposition 5
  holds for any leak rate, so fixing the leak was an unnecessary design choice. **E5b** therefore repeats the experiment
  once, with the same tasks, structures, scores and criteria, and the leak in the grid (0.3, 0.6, 1.0). If P2 fails the
  criterion in E5b as well, the "sufficient rank rule" is dropped and only the necessary condition (P1) is kept. E5b is an
  experiment made after seeing the results of E5.
- 2026-12-02, **results of E5b**. P2 was rejected by the criterion fixed in advance on all three tasks. Henon r = 3: VPT
  84% of dense (exponent matches). Lorenz r = 5: VPT 68% (median largest exponent 0.83, within +-20%). Rossler r = 5: VPT
  119% of dense, but the median largest exponent 0.004 does not match the true value 0.071. The rule "r = ceil(2D + 1) - d
  is sufficient" is therefore dropped. Caveat: only 33% of the dense reservoirs pass the criterion on the largest exponent
  for Rossler, so with estimates of this length (2500 steps) the criterion itself was too demanding. Descriptive
  observation (not confirmatory): for Lorenz and Rossler the share of chaotic runs and the Kaplan-Yorke dimension change
  abruptly between r = 2 and r = 3 (median dimension 1.0 -> 2.05 and 1.0 -> 1.91), and the VPT flattens at r = 4-5. The
  necessary condition (r >= 2) is loose by one.
