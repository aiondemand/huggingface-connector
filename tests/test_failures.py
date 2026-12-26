from pathlib import Path
from http import HTTPStatus

import pytest
import requests

from connector import SyncStats, _get_distribution_data, read_failed_datasets


class DummyDataset:
    def __init__(self, dataset_id: str):
        self.id = dataset_id


def test_sync_stats_records_failed_datasets(tmp_path: Path):
    stats = SyncStats(failed_datasets_file=tmp_path / "failed_datasets.txt")

    stats.record("ok/dataset", HTTPStatus.OK)
    stats.record("bad/dataset", HTTPStatus.INTERNAL_SERVER_ERROR)
    stats.record("bad/dataset", -1)

    assert stats.processed == 3
    assert stats.failed_ids == ["bad/dataset"]
    assert read_failed_datasets(tmp_path / "failed_datasets.txt") == ["bad/dataset"]


def test_sync_stats_stops_when_failure_rate_is_too_high(tmp_path: Path):
    stats = SyncStats(
        failed_datasets_file=tmp_path / "failed_datasets.txt",
        failure_rate_threshold=0.5,
        min_datasets_for_failure_check=4,
    )

    stats.record("a", HTTPStatus.OK)
    stats.record("b", HTTPStatus.OK)
    stats.record("c", HTTPStatus.BAD_GATEWAY)
    with pytest.raises(RuntimeError, match="Stopping because"):
        stats.record("d", HTTPStatus.BAD_GATEWAY)


def test_read_failed_datasets_requires_existing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_failed_datasets(tmp_path / "missing.txt")


def test_parquet_timeout_returns_no_distributions(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.Timeout("timed out")

    monkeypatch.setattr("connector.requests.get", raise_timeout)

    assert _get_distribution_data(DummyDataset("example/dataset")) == []
