Experiment files for the tests. The tests read only these, never experiments/ (which changes
as settings are tuned); tests/conftest.py points every lookup by name (bench.experiment.path_of)
here. The one exception is tests/test_real_experiments.py, which checks only that every real
experiment and sweep file loads, names files that exist, and reports its TODO placeholders.

- Top level: small experiments on the generated nova-bf fixture data (tests/fixtures/novabf,
  made by its make_fixtures.py), runnable on a CPU with `bench run --dev`. Data paths are
  relative to the benchmarks root. The nb_*.yaml nova-bf configs mirror
  experiments/novabf/*.yaml (same ${NOVABF_*} variables, params verbatim) except k and the CPU
  multivector kernel.
- dense/ sparse/ multivector/ filtered/ novabf/: copies of experiments/ at one point in time,
  for tests that need an experiment of the full shape (they are never run, only planned). They
  belong to the tests: a test that depends on one of their values reads it here, so refreshing
  them from experiments/ may mean updating such a test.
- sweeps/: a few sweep files on those copies.
