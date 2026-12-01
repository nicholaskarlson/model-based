# Model-Based Reasoning with Statistics

Ordinary numerical companion by Nicholas Elliott Karlson. All people and
findings are fictional. This v0.10.0 working review contains ten implemented bounded
cases, Units 1, 2, 3, 4, 5, 6, 7, 8, 9 and 10, with independent NumPy, scalar Python and actual base-R routes.
The full book, later cases and final public release remain in development.

Open index.html for browser-only navigation. Start with the target and
observation contract before looking at checking references.

## Reproduce the complete current catalog

Use Python 3.10-3.12, NumPy 1.26.4 and Rscript on PATH. No add-on R packages,
book renderer, private repository or World access is needed.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install --require-virtualenv -r requirements-numeric.txt
    python scripts/verify_companion.py --boundary-only
    python scripts/verify_companion.py --base-r --outdir build/all-first

The complete current catalog is unit01 through unit10. Use --case unit09 for
a single family case with a fresh output path; --case accepts every catalog ID.
Use --numeric for the two Python routes only; it does not claim paths=3.
Never overwrite a failed run. Retain logs and choose a fresh directory.

The report lists the actual routes, exit status, logs and output hashes.
The people, college and ordinal group tables expose the computation behind the summaries.
Raw inputs/specifications/primitives are copied to an analyzer root without
expected answers. The checker loads references after fitting.

## Scientific limits

Cumulative recorded counts and aggregate enrollment-time rates are separate
targets. Full actual-visit ascertainment after consent is not established.
Row HC1 does not account for arbitrary college dependence. The Neyman normal
interval is approximate; the two permutation calculations state different
sharp nulls and report MCSE. Numerical agreement proves none of the
observation, assignment, causal or transport premises.

19,999 fixed assignment masks preserve within-college offer totals.
Their domain and construction are documented in primitives; they are new
analysis inputs and do not redraw Tonmick.

## Version and publication

The public repository is https://github.com/nicholaskarlson/model-based
and the intended Pages root is https://nicholaskarlson.github.io/model-based/ .
This ten-unit working review is tagged v0.10.0-review.1. Verify the hosted
status, exact public commit and release assets on GitHub before citing it.
The complete twelve-unit book remains in development.

The paid book, principal exercise solutions, private audits and hidden
benchmarks are excluded. Read LICENSES.md and retain exact source hashes
and the matching version when citing or adapting this companion.

Unit 5 keeps cumulative-logit direction, nested shape/additivity checks, selected observations and full-roster bounds explicit. It does not identify latent-stress or total-offer effects.

Unit 10 is a separate hypothetical planning experiment. Its known-law
performance is not hidden Tonmick truth or a real recruitment requirement.
Each route independently generates MRG32k3a substreams, Gamma/Poisson samples,
all attempted study analyses and failure-aware rates. First 1000 vectors and
tiny full datasets are checked alongside 12000 replicate records. Read null
rejection, Monte Carlo uncertainty and unavailable grid decisions together.

Unit 2 compares binomial likelihood intervals and nuisance profiles while
keeping the eleven canonical unknowns blank. Inspect its selection ridge and
exact coverage checks; a nominal 95% label is not exact small-sample coverage.

Unit 3 uses 1,116 available GPA12 records and preserves all 1,219 baseline respondent rows in an audit. It compares observational part-time status and prior-grade projections, not mentoring uptake or a causal attendance effect. Classical/HC0/HC1 covariances, residual bins, all declared fits and exact hypothetical bias/variance/pseudo-target examples are checked in three routes. Missing grades remain blank. Row sandwiches do not repair selection or college dependence.

Unit 4 adds three known-label logistic fits, joint fixed-roster delta inference,
conditional versus marginal odds, an exact nonconfounded hypothetical table,
scale-specific interaction, mixed-profile finite-MLE certificates and complete/
quasi separation refusals. Eleven canonical labels remain unknown. Row HC1,
standardization and convergence do not supply a causal observation link or
college-respecting uncertainty. Units 8 and 9 now examine dependence and multiple questions.

Unit6 extends the count foundation with adjusted Poisson/quasi/NB2, full joint
size/mean information, shared-roster common-exposure projections, individual
zero/tail diagnostics and an inconclusive exposure check. An exact heterogeneous-
Poisson law and a Poisson-boundary fixture keep the limits visible. Actual-visit
capture, postassignment exposure and college dependence remain unresolved.

Unit9 adds the six-question family, Holm/Bonferroni/BH/BY, simultaneous intervals
and exact p-value laws. Keep all six results and endpoint-specific blanks.
BH conditions, approximate marginal tests and selected-record observation remain
limits. FDR does not quantify a selected null's truth probability.
