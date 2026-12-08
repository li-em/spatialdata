from __future__ import annotations

from pathlib import Path

import pytest
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from spatialdata import SpatialData, read_zarr
from spatialdata.testing import assert_spatial_data_objects_are_identical


def _copy_keys(directory: Path, store: zarr.storage.MemoryStore) -> None:
    """Copy every file below `directory` to the store key of its relative path, `zarr.json` files first."""
    files = sorted((p for p in directory.rglob("*") if p.is_file()), key=lambda p: (p.name != "zarr.json", str(p)))
    for file in files:
        buffer = default_buffer_prototype().buffer.from_bytes(file.read_bytes())
        sync(store.set(file.relative_to(directory).as_posix(), buffer))


def _memory_store_of(sdata: SpatialData, path: Path) -> zarr.storage.MemoryStore:
    sdata.write(path)
    store = zarr.storage.MemoryStore()
    _copy_keys(path, store)
    return store


def test_rasters_and_tables_read_from_a_memory_store(full_sdata, tmp_path):
    store = _memory_store_of(full_sdata, tmp_path / "a.zarr")
    got = read_zarr(store, selection=("images", "labels", "tables"))
    names = [*full_sdata.images, *full_sdata.labels, *full_sdata.tables]
    assert_spatial_data_objects_are_identical(got, full_sdata.subset(names, include_orphan_tables=True))
    assert got.path is None


def test_parquet_points_from_a_memory_store_raise(full_sdata, tmp_path):
    store = _memory_store_of(full_sdata, tmp_path / "a.zarr")
    with pytest.raises(ValueError, match="Parquet element needs a local store"):
        read_zarr(store, selection=("points",))


@pytest.mark.parametrize("form", ["store", "group", "upath"])
def test_tables_read_from_an_fsspec_store(full_sdata, tmp_path, form):
    fsspec = pytest.importorskip("fsspec")
    upath = pytest.importorskip("upath")
    url = "memory://store-seam/a.zarr"
    full_sdata.write(tmp_path / "a.zarr")
    try:
        _copy_keys(tmp_path / "a.zarr", zarr.storage.FsspecStore.from_url(url))
        store = zarr.storage.FsspecStore.from_url(url, read_only=True)
        source = {"store": store, "group": zarr.open_group(store, mode="r"), "upath": upath.UPath(url)}[form]
        got = read_zarr(source, selection=("tables",))
        assert_spatial_data_objects_are_identical(
            got, full_sdata.subset([*full_sdata.tables], include_orphan_tables=True)
        )
    finally:
        fsspec.filesystem("memory").rm("/store-seam", recursive=True)


def test_raster_from_a_memory_store_has_no_backing_files_and_overwrites_a_path(full_sdata, tmp_path):
    from spatialdata import get_dask_backing_files

    store = _memory_store_of(full_sdata, tmp_path / "a.zarr")
    got = read_zarr(store, selection=("images",))
    assert get_dask_backing_files(got) == []
    full_sdata.write(tmp_path / "b.zarr")
    got.write(tmp_path / "b.zarr", overwrite=True)
    assert set(read_zarr(tmp_path / "b.zarr").images) == set(full_sdata.images)
