import pytest


def _key(row):
    return tuple(round(v, 2) if isinstance(v, float) else str(v) for v in row)


def assert_same_rows(a, b, rel=1e-9):
    """Same rows, ignoring order; floats compared with a tolerance (parallel sums may differ in the last bits)."""
    ra, rb = sorted(a, key=_key), sorted(b, key=_key)
    assert len(ra) == len(rb), (len(ra), len(rb))
    for x, y in zip(ra, rb):
        assert len(x) == len(y)
        for u, v in zip(x, y):
            if isinstance(u, float) or isinstance(v, float):
                assert u == pytest.approx(v, rel=rel)
            else:
                assert u == v
