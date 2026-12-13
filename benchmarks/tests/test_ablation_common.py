"""experiments/ablation/ablation_common.py helpers that guard where the ablation and profile
drivers may write."""

import hashlib
import os
import subprocess
import sys

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CB, "experiments", "ablation"))
import ablation_common as ac  # noqa: E402


def test_write_is_safe(monkeypatch):
    monkeypatch.setattr(ac, "SAFE_SEGMENT_SHA256", hashlib.sha256(b"ok-seg").hexdigest())
    assert ac.write_is_safe("/tmp/out")                       # local: always allowed
    assert ac.write_is_safe("res/out")
    assert ac.write_is_safe("s3://bkt/ok-seg/run")
    assert ac.write_is_safe("s3://bkt/ok-seg/run?region=us-east-1")
    assert ac.write_is_safe("s3://bkt/ok-seg?region=us-east-1")
    assert not ac.write_is_safe("s3://bkt/other/run")
    assert not ac.write_is_safe("s3://bkt/ok-seg-not/run")    # whole segments only
    assert not ac.write_is_safe("s3://bkt/xok-seg/run")
    assert not ac.write_is_safe("s3://ok-seg/run")             # the bucket, not the key
    assert not ac.write_is_safe("s3://bkt/other/ok-seg/run")   # nested under another prefix
    assert not ac.write_is_safe("s3://bkt")


def test_the_safe_digest_is_one_of_the_forbidden_words():
    """The digest names a word the private-paths check forbids, so the word itself is never
    committed."""
    from test_no_private_paths import FORBIDDEN_SHA256
    assert ac.SAFE_SEGMENT_SHA256 in FORBIDDEN_SHA256


def _profile(tmp_path, write, *extra):
    env = dict(os.environ, BENCH_READ="s3://bkt-r/x", BENCH_WRITE=write)
    return subprocess.run(
        [sys.executable, os.path.join(CB, "experiments", "profile", "sparse_blockskip_profile.py"),
         "--out", str(tmp_path / "o"), "--dry-run", "--steps", "timed_on", *extra],
        env=env, capture_output=True, text=True, timeout=120)


def test_profile_driver_refuses_an_unsafe_write_and_driver_overrides(tmp_path):
    p = _profile(tmp_path, "s3://bkt-w/elsewhere")
    assert p.returncode != 0 and "not under the safe S3 prefix" in p.stderr
    local = str(tmp_path / "w")                                # a local output is allowed
    p = _profile(tmp_path, local)
    assert p.returncode == 0, p.stderr
    p = _profile(tmp_path, local, "--set-env", "NOVABF_OUT=s3://bkt-w/elsewhere")
    assert p.returncode != 0 and "NOVABF_OUT" in p.stderr
    p = _profile(tmp_path, local, "--set-env", "NOVA_BF_SOME_KNOB=1")
    assert p.returncode == 0, p.stderr
