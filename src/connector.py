import datetime as dt
import time
from datetime import datetime
from json import JSONDecodeError

import huggingface_hub
import math
import os
from argparse import ArgumentParser
from http import HTTPStatus
from pathlib import Path
import logging
from enum import StrEnum, auto

import aiod
from aiod.authentication import set_token, Token
from huggingface_hub import list_datasets, DatasetInfo, dataset_info
from dotenv import load_dotenv
import requests


class Modes(StrEnum):
    ALL = auto()
    SINCE = auto()
    ID = auto()
    RETRY = auto()
    # DELETE = auto()


logger = logging.getLogger(__name__)
HUGGING_FACE_PARQUET_URL = "https://datasets-server.huggingface.co/parquet"
REQUEST_TIMEOUT = 10
MAX_TEXT = 65535
PLATFORM_NAME = "huggingface"
HUGGING_FACE_API_KEY = None
STOP_ON_UNEXPECTED_ERROR = False
PER_DATASET_DELAY = None
FAILED_DATASETS_FILE = Path("failed_datasets.txt")
FAILURE_RATE_THRESHOLD = 0.5
MIN_DATASETS_FOR_FAILURE_CHECK = 20


class SyncStats:
    def __init__(
        self,
        failed_datasets_file: Path = FAILED_DATASETS_FILE,
        failure_rate_threshold: float = FAILURE_RATE_THRESHOLD,
        min_datasets_for_failure_check: int = MIN_DATASETS_FOR_FAILURE_CHECK,
    ):
        self.failed_datasets_file = failed_datasets_file
        self.failure_rate_threshold = failure_rate_threshold
        self.min_datasets_for_failure_check = min_datasets_for_failure_check
        self.processed = 0
        self.failed_ids: list[str] = []

    def record(self, dataset_id: str, status_code: int) -> None:
        self.processed += 1
        if status_code != HTTPStatus.OK:
            if dataset_id not in self.failed_ids:
                self.failed_ids.append(dataset_id)
            logger.warning(f"Recording failed dataset '{dataset_id}' with status {status_code}.")
        self.write_failed_datasets()
        self.stop_if_failure_rate_too_high()

    def write_failed_datasets(self) -> None:
        self.failed_datasets_file.write_text(
            "".join(f"{dataset_id}\n" for dataset_id in self.failed_ids)
        )

    def stop_if_failure_rate_too_high(self) -> None:
        if self.processed < self.min_datasets_for_failure_check:
            return
        failure_rate = len(self.failed_ids) / self.processed
        if failure_rate >= self.failure_rate_threshold:
            raise RuntimeError(
                f"Stopping because {len(self.failed_ids)} of {self.processed} datasets failed "
                f"({failure_rate:.0%}), which meets the {self.failure_rate_threshold:.0%} threshold."
            )


def read_failed_datasets(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Failed dataset file not found: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _convert_dataset_to_aiod(dataset: DatasetInfo) -> dict:
    distributions = _get_distribution_data(dataset)

    ds_license = None
    if (card := dataset.card_data) and (license_ := card.get("license")):
        if isinstance(license_, str):
            ds_license = license_
        elif isinstance(license_, list):
            ds_license = license_[0]
            if len(license_) > 1:
                logger.warning(f"Multiple licenses for dataset {dataset.id}: {license_}")
        else:
            logger.warning(f"Cannot parse license data for {dataset.id}: {license_!r}")

    description = getattr(dataset, "description", None)
    if description and len(description) > MAX_TEXT:
        text_break = " [...]"
        description = description[: MAX_TEXT - len(text_break)] + text_break

    # Related Resources?
    return dict(
        platform=PLATFORM_NAME,
        platform_resource_identifier=dataset._id,  # See REST API #385, #392
        name=dataset.id,
        same_as=f"https://huggingface.co/datasets/{dataset.id}",
        description=dict(plain=description),
        date_published=dataset.created_at.isoformat() if hasattr(dataset, "created_at") else None,
        license=ds_license,
        distribution=distributions,
        is_accessible_for_free=not dataset.private,
        keyword=dataset.tags,
    )


def _get_distribution_data(dataset: DatasetInfo) -> list[dict]:
    try:
        response = requests.get(
            HUGGING_FACE_PARQUET_URL,
            params={"dataset": dataset.id},
            timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        logger.warning(f"Unable to retrieve parquet info for dataset '{dataset.id}': '{e}'")
        return []
    if not response.ok:
        try:
            msg = response.json()["error"]
        except JSONDecodeError:
            msg = response.content
        except KeyError:
            msg = response.json()
        logger.warning(f"Unable to retrieve parquet info for dataset '{dataset.id}': '{msg}'")
        return []
    return [
        dict(
            name=pq_file["filename"],
            description=f"{pq_file['dataset']}. Config: {pq_file['config']}. Split: "
                        f"{pq_file['split']}",
            content_url=pq_file["url"],
            content_size_kb=math.ceil(pq_file["size"] / 1000),
        )
        for pq_file in response.json()["parquet_files"]
    ]


def delete_removed_assets() -> None:
    """Removes assets from the AI-on-Demand catalogue if they are removed from Hugging Face."""

    def aiod_datasets(batch_size: int | None = None):
        if batch_size is None:
            batch_size = BATCH_SIZE

        offset = 0
        datasets = aiod.datasets.get_list(offset=offset, limit=batch_size, platform=PLATFORM_NAME)
        while datasets:
            yield from datasets
            offset += BATCH_SIZE
            datasets = aiod.datasets.get_list(offset=offset, limit=batch_size, platform=PLATFORM_NAME)

    for dataset in aiod_datasets():
        if not dataset_info(dataset.name):
            logger.info(
                f"Dataset {dataset.name} ({dataset.platform_resource_identifier}) "
                f"no longer on Hugging Face. Removing asset from AI-on-Demand"
            )
            aiod.datasets.delete(dataset['identifier'])


def upsert_dataset(dataset: DatasetInfo) -> int:
    try:
        local_dataset = _convert_dataset_to_aiod(dataset)

        try:
            aiod_dataset = aiod.datasets.get_asset_from_platform(
                platform=PLATFORM_NAME,
                platform_identifier=dataset._id,
                data_format="json",
            )
        except KeyError:
            response = aiod.datasets.register(metadata=local_dataset)
            if isinstance(response, str):
                logger.debug(f"Indexed dataset {dataset.id}({dataset._id}): {response}")
                return HTTPStatus.OK
            elif isinstance(response, requests.Response):
                logger.warning(f"Error uploading dataset ({response.status_code}: {response.content}")
                return response.status_code
            raise

        if "identifier" not in aiod_dataset:
            raise RuntimeError(
                f"Unexpected server response retrieving Hugging Face dataset "
                f"{dataset.id} ({dataset._id}) from AI-on-Demand: {aiod_dataset}"
            )

        response = aiod.datasets.replace(identifier=aiod_dataset['identifier'], metadata=local_dataset)
        if response.status_code == HTTPStatus.OK:
            logger.debug(f"Updated dataset {dataset.id}({dataset._id}): {aiod_dataset['identifier']}")
        else:
            logger.warning(f"Could not update {aiod_dataset['identifier']} for repository {dataset.id} ({response.status_code}): {response.content}")
    except Exception as e:
        logger.exception(
            msg=f"Exception encountered when upserting dataset {dataset.id} ({dataset._id}.",
            exc_info=e,
        )
        if STOP_ON_UNEXPECTED_ERROR:
            raise
        return -1
    return response.status_code


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=list(Modes),
    )
    parser.add_argument(
        "--value",
        default=None,
        required=False,
        type=str,
        help=(
            "For mode 'ID' this must be a Hugging Face identifier. "
            "For mode 'SINCE' this must be a valid timestamp in ISO-8601 format, "
            "assuming an UTC timezone. For mode 'RETRY' this is an optional path to "
            "the failed dataset file. Cannot be set with mode 'ALL'."
        )
    )
    log_levels = [level.lower() for level in logging.getLevelNamesMapping()]
    parser.add_argument(
        "--app-log-level",
        choices=log_levels,
        default='info',
        help="Emit all log messages generated of at least this level by the app."
    )
    parser.add_argument(
        '--root-log-level',
        choices=log_levels,
        default='error',
        help="Emit all log messages generated of at least this level by the app's dependencies."
    )
    args = parser.parse_args()
    if args.mode == Modes.ALL and args.value:
        logger.error("Cannot run mode 'all' when a value is supplied.")
        quit(code=1)

    return args


def configure_connector():
    global BATCH_SIZE, PLATFORM_NAME, HUGGING_FACE_API_KEY, STOP_ON_UNEXPECTED_ERROR, PER_DATASET_DELAY
    global FAILED_DATASETS_FILE, FAILURE_RATE_THRESHOLD, MIN_DATASETS_FOR_FAILURE_CHECK

    dot_file = Path("~/.aiod/huggingface/.env").expanduser()
    if dot_file.exists() and load_dotenv(dot_file):
        logger.info(f"Loaded variables from {dot_file}")
    else:
        reason = "unknown reason" if dot_file else "file does not exist"
        logger.info(f"No environment variables loaded from {dot_file}: {reason}.")

    BATCH_SIZE = os.getenv("AIOD_BATCH_SIZE", 25)
    PLATFORM_NAME = os.getenv("PLATFORM_NAME", PLATFORM_NAME)
    HUGGING_FACE_API_KEY = key if (key := os.getenv("AIOD_HF_API_KEY")) else None
    PER_DATASET_DELAY = float(delay) if (delay := os.getenv("PER_DATASET_DELAY")) else None
    STOP_ON_UNEXPECTED_ERROR = os.getenv("STOP_ON_UNEXPECTED_ERROR", STOP_ON_UNEXPECTED_ERROR)
    FAILED_DATASETS_FILE = Path(os.getenv("FAILED_DATASETS_FILE", str(FAILED_DATASETS_FILE)))
    FAILURE_RATE_THRESHOLD = float(os.getenv("FAILURE_RATE_THRESHOLD", FAILURE_RATE_THRESHOLD))
    MIN_DATASETS_FOR_FAILURE_CHECK = int(
        os.getenv("MIN_DATASETS_FOR_FAILURE_CHECK", MIN_DATASETS_FOR_FAILURE_CHECK)
    )

    token = os.getenv("CLIENT_SECRET")
    assert token, "CLIENT_SECRET environment variable not set"

    masked_token = '*' * (len(token) + 4) + token[-4:]
    logger.info(f"{'aiondemand version:':25} {aiod.version}")
    logger.info(f"{'hugging face hub version:':25} {huggingface_hub.__version__}")
    logger.info(f"{'STOP_ON_UNEXPECTED_ERROR:':25} {STOP_ON_UNEXPECTED_ERROR}")
    logger.info(f"{'PER_DATASET_DELAY:':25} {PER_DATASET_DELAY}")
    logger.info(f"{'FAILED_DATASETS_FILE:':25} {FAILED_DATASETS_FILE}")
    logger.info(f"{'FAILURE_RATE_THRESHOLD:':25} {FAILURE_RATE_THRESHOLD}")
    logger.info(f"{'AI-on-Demand API server:':25} {aiod.config.api_server}")
    logger.info(f"{'Platform Name:':25} {PLATFORM_NAME}")
    if HUGGING_FACE_API_KEY:
        masked_hf_key = '*' * (len(HUGGING_FACE_API_KEY) + 4) + HUGGING_FACE_API_KEY[-4:] if HUGGING_FACE_API_KEY else 'not set'
    else:
        masked_hf_key = 'not set'
    logger.info(f"{'Hugging Face API key:':25} {masked_hf_key}")
    logger.info(f"{'Authentication server:':25} {aiod.config.auth_server}")
    logger.info(f"{'Client ID:':25} {aiod.config.client_id}")
    logger.info(f"{'Using secret:':25} {masked_token}")

    set_token(Token(client_secret=token))
    user = aiod.get_current_user()

    required_role = f"platform_{PLATFORM_NAME}"
    wrong_platform_msg = (
        f"Client roles {user.roles} do not include required {required_role!r} role."
        "Please make sure the `PLATFORM_NAME` environment variable is configured correctly, "
        "or contact your Keycloak administrator."
    )
    assert required_role in user.roles, wrong_platform_msg

    logger.info("Successfully authenticated and connected to AI-on-Demand.")


def main():
    args = parse_args()
    logging.basicConfig(level=args.root_log_level.upper())
    logger.setLevel(args.app_log_level.upper())
    configure_connector()

    stats = SyncStats(
        failed_datasets_file=Path(args.value) if args.mode == Modes.RETRY and args.value else FAILED_DATASETS_FILE
    )

    def sync_dataset(dataset: DatasetInfo) -> None:
        status_code = upsert_dataset(dataset)
        stats.record(dataset.id, status_code)
        if PER_DATASET_DELAY:
            time.sleep(PER_DATASET_DELAY)

    match (args.mode, args.value):
        case Modes.ID, id_:
            dataset = dataset_info(id_)
            sync_dataset(dataset)
        case Modes.SINCE, timestamp:
            parsed_time = datetime.fromisoformat(timestamp).replace(tzinfo=dt.UTC)
            for dataset in list_datasets(full=True, sort="last_modified", direction=-1, token=HUGGING_FACE_API_KEY):
                if dataset.last_modified < parsed_time:
                    break
                sync_dataset(dataset)
        case Modes.ALL, None:
            for dataset in list_datasets(full=True, token=HUGGING_FACE_API_KEY):
                sync_dataset(dataset)
        case Modes.RETRY, _:
            failed_ids = read_failed_datasets(stats.failed_datasets_file)
            logger.info(f"Retrying {len(failed_ids)} previously failed datasets.")
            for dataset_id in failed_ids:
                try:
                    sync_dataset(dataset_info(dataset_id))
                except Exception as e:
                    logger.exception(
                        msg=f"Exception encountered when retrying dataset {dataset_id}.",
                        exc_info=e,
                    )
                    stats.record(dataset_id, -1)
        case _:
            raise NotImplemented(f"Unexpected arguments: {args}")

    if stats.failed_ids:
        logger.warning(
            f"{len(stats.failed_ids)} datasets failed. Re-run with --mode retry to index them again."
        )
    elif stats.failed_datasets_file.exists():
        stats.failed_datasets_file.unlink()


if __name__ == '__main__':
    main()
