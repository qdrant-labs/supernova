"""Loading an experiment by name: under the test conftest, the copy in tests/fixtures/experiments/."""

import os

from bench import experiment as E
from bench import runner


CB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(CB, "tests", "fixtures", "experiments")


def _exp(name="dense_coyo", sets=()):
    path = E.path_of(name)
    raw = runner._set(E.load_raw(path), list(sets))
    return E.finish(raw, path)
