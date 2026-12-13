#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Tests for testing dataset version metadata parsing."""

import json
import subprocess

import pytest

from testing_dataset import load_testing_dataset_metadata


def _write_sidecar(tmp_path, value):
    """Write a JSON sidecar and return its path."""
    path = tmp_path / "dataset.metadata.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_sidecar_git_tag_derives_dataset_version(tmp_path):
    """Derive the normalized version from the sole version field."""
    metadata = load_testing_dataset_metadata(
        metadata_path=_write_sidecar(tmp_path, {"git_tag": "TestingDataset.v1.0.0"}),
        allow_head_tag=False,
    )

    assert metadata.git_tag == "TestingDataset.v1.0.0"
    assert metadata.dataset_version == "v1.0.0"
    assert metadata.warnings == ()


def test_sidecar_requires_git_tag(tmp_path):
    """Reject a present sidecar that omits the required tag."""
    with pytest.raises(ValueError, match="valid 'git_tag'"):
        load_testing_dataset_metadata(
            metadata_path=_write_sidecar(tmp_path, {}),
            allow_head_tag=False,
        )


@pytest.mark.parametrize(
    "value",
    ["TestingDataset.v1.2", "TestingDataset.v1.2.3-beta", "not-a-tag", 42, None],
)
def test_sidecar_rejects_invalid_git_tag(tmp_path, value):
    """Reject tags outside the TestingDataset.vMAJOR.MINOR.PATCH format."""
    with pytest.raises(ValueError, match="invalid dataset git_tag"):
        load_testing_dataset_metadata(
            metadata_path=_write_sidecar(tmp_path, {"git_tag": value}),
            allow_head_tag=False,
        )


@pytest.mark.parametrize("field", ["dataset_version", "version", "manifest_tag"])
def test_sidecar_rejects_unsupported_version_fields(tmp_path, field):
    """Reject legacy or unknown fields instead of accepting duplicate inputs."""
    with pytest.raises(ValueError, match="unsupported dataset metadata field"):
        load_testing_dataset_metadata(
            metadata_path=_write_sidecar(
                tmp_path, {field: "v1.0.0", "git_tag": "TestingDataset.v1.0.0"}
            ),
            allow_head_tag=False,
        )


def test_sidecar_rejects_unknown_fields(tmp_path):
    """Reject arbitrary sidecar fields so the schema remains explicit."""
    with pytest.raises(ValueError, match="unsupported dataset metadata field"):
        load_testing_dataset_metadata(
            metadata_path=_write_sidecar(
                tmp_path,
                {"git_tag": "TestingDataset.v1.0.0", "unexpected": True},
            ),
            allow_head_tag=False,
        )


def test_malformed_sidecar_raises_value_error(tmp_path):
    """Report malformed JSON as a clear value error."""
    path = tmp_path / "dataset.metadata.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(ValueError, match="could not read dataset metadata"):
        load_testing_dataset_metadata(metadata_path=path, allow_head_tag=False)


def test_tag_at_checked_out_commit_supplies_version(tmp_path, monkeypatch):
    """Use a unique valid dataset tag attached to repository HEAD."""

    def fake_run(command, **kwargs):
        """Return a synthetic tag listing for the checked-out commit."""
        assert command[-3:] == ["tag", "--points-at", "HEAD"]
        return subprocess.CompletedProcess(
            command, 0, stdout="TestingDataset.v3.4.5\nother-tag\n", stderr=""
        )

    monkeypatch.setattr("testing_dataset.subprocess.run", fake_run)

    metadata = load_testing_dataset_metadata(repo_path=tmp_path)

    assert metadata.dataset_version == "v3.4.5"
    assert metadata.git_tag == "TestingDataset.v3.4.5"


def test_head_tag_fallback_is_unversioned_when_no_matching_tag(tmp_path, monkeypatch):
    """Fall back to unversioned when HEAD has no matching dataset tag."""

    def fake_run(command, **kwargs):
        """Return only unrelated tags for the checked-out commit."""
        return subprocess.CompletedProcess(command, 0, stdout="v1.0.0\n", stderr="")

    monkeypatch.setattr("testing_dataset.subprocess.run", fake_run)

    metadata = load_testing_dataset_metadata(repo_path=tmp_path)

    assert metadata.dataset_version == "unversioned"
    assert metadata.git_tag is None


def test_multiple_head_dataset_tags_fall_back_to_unversioned(tmp_path, monkeypatch):
    """Avoid choosing arbitrarily when HEAD has multiple dataset tags."""

    def fake_run(command, **kwargs):
        """Return two valid dataset tags for the checked-out commit."""
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="TestingDataset.v1.0.0\nTestingDataset.v2.0.0\n",
            stderr="",
        )

    monkeypatch.setattr("testing_dataset.subprocess.run", fake_run)

    metadata = load_testing_dataset_metadata(repo_path=tmp_path)

    assert metadata.dataset_version == "unversioned"
    assert metadata.git_tag is None


def test_head_tag_is_not_used_when_disabled(tmp_path, monkeypatch):
    """Keep custom datasets unversioned when HEAD fallback is disabled."""

    def fail_if_called(*args, **kwargs):
        """Fail if HEAD probing is attempted."""
        raise AssertionError("HEAD tag lookup should be disabled")

    monkeypatch.setattr("testing_dataset.subprocess.run", fail_if_called)

    metadata = load_testing_dataset_metadata(repo_path=tmp_path, allow_head_tag=False)

    assert metadata.dataset_version == "unversioned"
    assert metadata.git_tag is None


def test_missing_sidecar_falls_back_to_unversioned_without_head_tag(tmp_path):
    """A missing sidecar remains a valid unversioned dataset."""
    metadata = load_testing_dataset_metadata(
        metadata_path=tmp_path / "missing.json",
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert metadata.git_tag is None
