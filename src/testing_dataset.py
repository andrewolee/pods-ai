#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Testing dataset version metadata helpers."""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Dataset tags intentionally use the narrow, repository-facing form rather than
# accepting arbitrary semantic-version extensions.
_DATASET_TAG = re.compile(
    r"^TestingDataset\.v(?P<version>"
    r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r")$"
)
_ALLOWED_SIDECAR_FIELDS = {"git_tag"}
DEFAULT_DATASET_METADATA_FILENAME = "dataset.metadata.json"


@dataclass(frozen=True)
class TestingDatasetMetadata:
    """Version metadata for an evaluation dataset."""

    dataset_version: str = "unversioned"
    git_tag: str | None = None
    warnings: tuple[str, ...] = ()


def _tag_version(tag: Any) -> str | None:
    """Extract the normalized version from a dataset tag."""
    if not isinstance(tag, str):
        return None
    match = _DATASET_TAG.fullmatch(tag.strip())
    if not match:
        return None
    return f"v{match.group('version')}"


def _read_json_metadata(path: Path) -> dict[str, Any]:
    """Read and validate the JSON sidecar object."""
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read dataset metadata {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - invalid sidecar content is a ValueError
            f"dataset metadata {path} must contain a JSON object"
        )
    unsupported = sorted(set(data) - _ALLOWED_SIDECAR_FIELDS)
    if unsupported:
        fields = ", ".join(repr(field) for field in unsupported)
        raise ValueError(f"unsupported dataset metadata field(s): {fields}")
    if "git_tag" not in data:
        raise ValueError(
            f"dataset metadata {path} must contain a valid 'git_tag' field"
        )
    tag = data["git_tag"]
    if _tag_version(tag) is None:
        raise ValueError(
            f"invalid dataset git_tag {tag!r}; expected TestingDataset.vMAJOR.MINOR.PATCH"
        )
    return data


def _tag_at_head(repo_path: Path | None) -> str | None:
    """Return the unique valid testing dataset tag attached to repository HEAD."""
    command = ["git"]
    if repo_path is not None:
        command.extend(("-C", str(repo_path)))
    command.extend(("tag", "--points-at", "HEAD"))
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    tags = [
        tag.strip()
        for tag in result.stdout.splitlines()
        if _tag_version(tag.strip()) is not None
    ]
    return tags[0] if len(tags) == 1 else None


def load_testing_dataset_metadata(
    metadata_path: Path | None = None,
    repo_path: Path | None = None,
    allow_head_tag: bool = True,
) -> TestingDatasetMetadata:
    """Load dataset version metadata from a sidecar or the repository HEAD.

    A present JSON sidecar is authoritative and must contain only the supported
    ``git_tag`` field. The version exposed to callers is derived from that tag.
    CSV manifests are sample lists and are deliberately not consulted for
    version information.

    Args:
        metadata_path: Optional JSON sidecar path.
        repo_path: Repository path used to inspect tags at the current commit.
        allow_head_tag: Whether to use an exact dataset tag on the current commit.

    Returns:
        Parsed metadata, using ``unversioned`` when no sidecar or HEAD tag exists.

    Raises:
        ValueError: If a present sidecar is malformed or invalid.
    """
    if metadata_path is not None and metadata_path.exists():
        metadata = _read_json_metadata(metadata_path)
        tag = str(metadata["git_tag"]).strip()
        return TestingDatasetMetadata(
            dataset_version=_tag_version(tag) or "unversioned",
            git_tag=tag,
        )

    tag = _tag_at_head(repo_path) if allow_head_tag else None
    return TestingDatasetMetadata(
        dataset_version=_tag_version(tag) or "unversioned",
        git_tag=tag,
    )
