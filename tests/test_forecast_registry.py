import pytest

from metricmind.errors import CatalogError
from metricmind.forecast import ModelRegistry


def write(p):
    p.write_text("weights")


def test_save_promote_and_list(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    assert reg.versions() == [] and reg.current_version() is None
    v1 = reg.save(write, {"window": 56}, version="v1")
    v2 = reg.save(write, {"window": 56}, version="v2", promote=False)
    assert reg.versions() == ["v1", "v2"] and reg.current_version() == v1
    reg.promote(v2)
    assert reg.current_version() == "v2" and reg.meta("v2")["version"] == "v2"
    assert (reg.path("v1") / "model.pt").read_text() == "weights"


def test_invalid_and_duplicate_versions(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.save(write, {}, version="v1")
    with pytest.raises(CatalogError):
        reg.save(write, {}, version="v1")
    for bad in ("../x", "a b", ""):
        with pytest.raises(CatalogError):
            reg.path(bad)
    with pytest.raises(CatalogError):
        reg.promote("nope")


def test_a_corrupt_pointer_means_no_current_model(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.save(write, {}, version="v1")
    (tmp_path / "current").write_text("../../etc")
    assert reg.current_version() is None
    (tmp_path / "current").write_text("v9")
    assert reg.current_version() is None
