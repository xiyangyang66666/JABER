# K=2 horizon-sensitivity diagnostic

Purpose: test whether the direct value of preserving posterior dependence grows
when an episode permits more sequential observations. This is a small matched
synthetic diagnostic motivated by the absence of Joint--Factorized gains in
short external episodes.

Frozen design:

- Scenario: `dual_channel_alias`.
- Loss: existing `risk_sensitive` profile.
- Methods: exact Joint-FH and Factorized-Memory-FH.
- `b0 in {0.50, 0.60, 0.70}`.
- `Tmax in {1, 2, 3, 4, 5, 6}`.
- Keep `Cmax=8` and every other action, likelihood, prior, cue, and tie parameter
  unchanged.
- Add a no-bias control at `b0=0.60` for every horizon.

Report P0, false accept, unresolved rate, action cost, continuing steps, initial
actions, and policy divergence. Horizon 6 must reproduce the existing frozen
Factorized-Memory endpoint. Exact Joint risk may not exceed Factorized risk in a
matched model beyond numerical tolerance.

This is explanatory, not a new confirmatory primary result. Non-monotonicity is
reported rather than tuned away. It does not establish that real episodes have
the required persistence or justify the risk-sensitive loss profile.

