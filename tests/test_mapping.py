from datetime import datetime, timezone
from types import SimpleNamespace

from connector import _convert_dataset_to_aiod, _distribution_from_parquet_file, _unique_keywords


class DummyResponse:
    def __init__(self, payload, ok=True):
        self._payload = payload
        self.ok = ok
        self.content = b""

    def json(self):
        return self._payload


def test_unique_keywords_drops_empty_and_duplicate_tags():
    assert _unique_keywords(["vision", "", "vision", "nlp", None]) == ["vision", "nlp"]
    assert _unique_keywords(None) == []


def test_distribution_from_parquet_file_maps_config_and_split():
    distribution = _distribution_from_parquet_file(
        "example/dataset",
        {
            "filename": "train.parquet",
            "dataset": "example/dataset",
            "config": "default",
            "split": "train",
            "url": "https://example.com/train.parquet",
            "size": 1500,
        },
    )

    assert distribution == {
        "name": "train.parquet",
        "description": "example/dataset. Config: default. Split: train",
        "content_url": "https://example.com/train.parquet",
        "content_size_kb": 2,
    }


def test_distribution_from_parquet_file_skips_incomplete_records():
    assert _distribution_from_parquet_file("example/dataset", {"filename": "train.parquet"}) is None


def test_convert_dataset_keeps_one_dataset_with_split_distributions(monkeypatch):
    dataset = SimpleNamespace(
        id="example/dataset",
        _id="abc123",
        description="A short description.",
        created_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
        private=False,
        tags=["vision", "vision", "nlp"],
        card_data={"license": ["mit", "apache-2.0"]},
    )

    def fake_get(*args, **kwargs):
        return DummyResponse(
            {
                "parquet_files": [
                    {
                        "filename": "train.parquet",
                        "dataset": "example/dataset",
                        "config": "default",
                        "split": "train",
                        "url": "https://example.com/train.parquet",
                        "size": 1000,
                    },
                    {
                        "filename": "test.parquet",
                        "dataset": "example/dataset",
                        "config": "default",
                        "split": "test",
                        "url": "https://example.com/test.parquet",
                        "size": 500,
                    },
                    {"filename": "broken.parquet"},
                ]
            }
        )

    monkeypatch.setattr("connector.requests.get", fake_get)

    converted = _convert_dataset_to_aiod(dataset)

    assert converted["name"] == "example/dataset"
    assert converted["platform_resource_identifier"] == "abc123"
    assert converted["license"] == "mit"
    assert converted["keyword"] == ["vision", "nlp"]
    assert converted["is_accessible_for_free"] is True
    assert [item["name"] for item in converted["distribution"]] == ["train.parquet", "test.parquet"]
