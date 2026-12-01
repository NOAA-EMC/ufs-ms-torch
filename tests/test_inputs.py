"""Runtime-folder inputs: the packaged tables and the checks on user files."""
import hashlib

import pytest
import torch

from noahmp_land_surface_torch.tables import TABLE_PATH
from rrtmgp_radiation_torch.tables import TABLE_FILES, load_rrtmgp_tables
from ufs_mpas_ccpp import native_case


def test_rrtmgp_table_list_names_four_files_with_hashes():
    assert set(TABLE_FILES) == {"lw_gas", "sw_gas", "lw_cloud", "sw_cloud"}
    for role, name, sha256 in TABLE_FILES.values():
        assert name.endswith(".nc") and len(sha256) == 64


def test_rrtmgp_tables_must_be_present(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rrtmgp_tables(table_dir=tmp_path)


def test_rrtmgp_tables_must_match_their_hash(tmp_path):
    for _, name, _ in TABLE_FILES.values():
        (tmp_path / name).write_bytes(b"not a coefficient file")
    with pytest.raises(ValueError):
        load_rrtmgp_tables(table_dir=tmp_path)


def test_packaged_noahmp_table_gives_the_soil_parameters():
    soil = native_case.load_soil_parameters(TABLE_PATH)
    assert soil.bexp.shape == (30,)
    assert bool(torch.isfinite(soil.bexp[:19]).all()) and bool((soil.bexp[19:] == -1.0e36).all())
    land = native_case.load_land_initialization_tables(TABLE_PATH)
    assert land.laim.shape[1] == 12


def test_tempo_tables_are_required(tmp_path, monkeypatch):
    monkeypatch.delenv("TEMPO_TABLE_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="TEMPO"):
        native_case.tempo_table_dir(tmp_path)
    for name in native_case.TEMPO_TABLE_FILES:
        (tmp_path / name).touch()
    assert native_case.tempo_table_dir(tmp_path) == tmp_path


def test_ozone_file_must_be_the_supported_one(tmp_path):
    path = tmp_path / "global_o3prdlos.f77"
    path.write_bytes(b"\x00" * 64)
    assert hashlib.sha256(path.read_bytes()).hexdigest() != native_case.OZONE_SHA256
    with pytest.raises(ValueError, match="SHA256"):
        native_case.load_ozone_table(path, expected_sha256=native_case.OZONE_SHA256)


@pytest.mark.parametrize("fhswr, dt, steps", [(3600.0, 300.0, 12), (3600.0, 1200.0, 3),
                                              (3600.0, 1440.0, 3), (3600.0, 7200.0, 1)])
def test_radiation_is_called_every_whole_number_of_steps(fhswr, dt, steps):
    assert native_case.radiation_interval_steps(fhswr, dt) == steps


def test_rrtmgp_tables_come_from_rrtmgp_then_the_folder_then_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("RRTMGP_TABLE_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="RRTMGP_TABLE_DIR"):
        native_case.rrtmgp_table_dir(tmp_path)
    monkeypatch.setenv("RRTMGP_TABLE_DIR", str(tmp_path / "elsewhere"))
    assert native_case.rrtmgp_table_dir(tmp_path) == tmp_path / "elsewhere"
    for _, name, _ in TABLE_FILES.values():
        (tmp_path / name).touch()
    assert native_case.rrtmgp_table_dir(tmp_path) == tmp_path
    (tmp_path / "rrtmgp").mkdir()
    assert native_case.rrtmgp_table_dir(tmp_path) == tmp_path / "rrtmgp"


@pytest.mark.parametrize("entries, hours", [
    ({"fhzero": 1.0, "fhzero_array": [1.0, 0.0]}, 1.0),
    ({"fhzero": 6.0, "fhzero_array": [3.0, 3.0]}, 3.0),
    ({"fhzero": 6.0, "fhzero_array": 3.0}, 3.0),  # f90nml reads one value as a scalar
    ({"fhzero": 6.0}, 6.0),
    ({"fhzero": 6.0, "fhzero_array": [0.0, 0.0]}, 6.0),
])
def test_bucket_length_follows_the_ufs_atmosphere(entries, hours):
    assert native_case.bucket_hours(entries) == hours


@pytest.mark.parametrize("entries, error", [
    ({"fhzero": 6.0, "fhzero_array": [3.0, 6.0]}, NotImplementedError),
    ({"fhzero_array": [0.0, 0.0]}, ValueError),
    ({}, ValueError),
])
def test_unsupported_bucket_length_is_refused(entries, error):
    with pytest.raises(error, match="fhzero"):
        native_case.bucket_hours(entries)


def _case_tool():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "case.py"
    spec = importlib.util.spec_from_file_location("case_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_twelve_aerosol_months_have_a_public_source():
    months = _case_tool().aerosol_months()
    assert sorted(f["path"] for f in months) == [f"aeroclim.m{m:02d}.nc" for m in range(1, 13)]
    assert all(f["url"].startswith("https://") and len(f["sha256"]) == 64 for f in months)


def test_fetch_adds_the_aerosol_months_only_when_asked(tmp_path, monkeypatch):
    tool = _case_tool()
    (tmp_path / "input.nml").write_text("&x\n/\n")
    (tmp_path / "aer.nc").write_bytes(b"month")
    entry = {"path": "aeroclim.m02.nc", "bytes": 5, "sha256": hashlib.sha256(b"month").hexdigest(), "local": "aer.nc"}
    monkeypatch.setattr(tool, "aerosol_months", lambda: [entry])
    nml = tmp_path / "input.nml"
    manifest = tmp_path / "case.toml"
    manifest.write_text(f'[case]\nid = "t"\n\n[[file]]\npath = "input.nml"\nbytes = {nml.stat().st_size}\n'
                        f'sha256 = "{hashlib.sha256(nml.read_bytes()).hexdigest()}"\nrole = "input.nml"\n'
                        'local = "input.nml"\n')
    for flag, present in ((False, False), (True, True)):
        dest = tmp_path / f"run{int(flag)}"
        assert tool.fetch(manifest, dest, base_url=None, urls=None, jobs=1, all_aerosol_months=flag) == 0
        assert (dest / "aeroclim.m02.nc").exists() == present
