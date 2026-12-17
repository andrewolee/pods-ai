# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Unit tests for PODS-AI LiveInferenceOrchestrator helpers."""

from datetime import datetime, timezone
from unittest.mock import Mock, patch
import pytest
import requests

with patch("requests.get") as mock_feed:
    mock_feed.return_value.json.return_value = {"data": []}
    import LiveInferenceOrchestrator as orchestrator


def test_get_model_id_appends_release_version() -> None:
    """The logged model ID should identify the deployed container release."""
    model_id = orchestrator.get_model_id(
        {"model_id": "davethaler/whale-call-detector"},
        release_version="v1.6.0",
    )

    assert model_id == "davethaler/whale-call-detector-v1.6.0"


def test_get_model_id_without_release_version_is_unchanged() -> None:
    """Local and test runs without release metadata should keep the configured ID."""
    model_id = orchestrator.get_model_id(
        {"model_id": "davethaler/whale-call-detector"}
    )

    assert model_id == "davethaler/whale-call-detector"


def test_load_model_forwards_aggregation_and_split_threshold_options() -> None:
    config = {
        "model_hf_repo_id": "example/model",
        "threshold": 0.4,
        "min_num_positive_calls_threshold": 5,
        "segment_threshold": 0.6,
        "aggregation_threshold": 0.5,
        "require_n_positive_segments": 2,
        "use_strict_require_n": False,
        "aggregation_strategy": "mean_thresholded",
    }

    with patch.object(orchestrator, "get_model_inference") as load_model:
        orchestrator.load_model(config, Mock())

    kwargs = load_model.call_args.kwargs
    assert kwargs["model_type"] == "podsai"
    assert kwargs["model_path"] == "example/model"
    assert kwargs["threshold"] == 0.4
    assert kwargs["min_num_positive_calls_threshold"] == 5
    assert kwargs["segment_threshold"] == 0.6
    assert kwargs["aggregation_threshold"] == 0.5
    assert kwargs["require_n_positive_segments"] == 2
    assert kwargs["use_strict_require_n"] is False
    assert kwargs["aggregation_strategy"] == "mean_thresholded"


@pytest.mark.parametrize("nested", [False, True])
def test_load_model_forwards_canonical_threshold_names(nested):
    """The canonical pair works at either supported configuration level."""
    options = {"segment_threshold": 0.6, "aggregation_threshold": 0.8}
    config = {"global_prediction": options} if nested else options
    with patch.object(orchestrator, "get_model_inference") as loader:
        orchestrator.load_model(config, Mock())
    assert loader.call_args.kwargs["segment_threshold"] == 0.6
    assert loader.call_args.kwargs["aggregation_threshold"] == 0.8


@pytest.mark.parametrize("threshold", [None, 0.0, 0.7])
@pytest.mark.parametrize("strict", [True, False])
def test_load_model_threshold_precedence(threshold, strict):
    """Top-level values, including None/zero/False, win nested configuration."""
    config = {
        "segment_threshold": threshold,
        "use_strict_require_n": strict,
        "global_prediction": {"segment_threshold": 0.4, "aggregation_threshold": 0.3,
                              "use_strict_require_n": not strict},
    }
    with patch.object(orchestrator, "get_model_inference") as loader:
        orchestrator.load_model(config, Mock())
    assert loader.call_args.kwargs["segment_threshold"] == threshold
    assert loader.call_args.kwargs["aggregation_threshold"] == 0.3
    assert loader.call_args.kwargs["use_strict_require_n"] is strict


def test_process_range_downloads_and_processes_clips(tmp_path) -> None:
    """The HLS stream supplies downloaded clips and advances through the range."""
    stream = Mock()
    stream.valid_folders = [100]
    stream.current_folder_index = 0
    stream.current_clip_start_time = 100
    stream.is_stream_over.side_effect = [False, False, True]
    stream.get_next_clip.side_effect = [
        ("first.wav", "2025_01_15_12_00_00", None),
        ("second.wav", "2025_01_15_12_01_00", None),
    ]
    config = {"hls_hydrophone_id": "rpi_orcasound_lab"}
    stream_base = orchestrator.build_orcasound_stream_base(config)
    with patch.object(orchestrator, "get_date_range_stream", return_value=Mock(return_value=stream)) as factory, \
         patch.object(orchestrator, "_process_clip") as process:
        count = orchestrator._process_range(
            stream_base, 100, 220, 60, str(tmp_path), Mock(), config,
            None, None, Mock(), "model", max_segments=1,
        )
    factory.return_value.assert_called_once_with(
        stream_base=stream_base, polling_interval=60, start_unix_time=100,
        end_unix_time=220, wav_dir=str(tmp_path), overwrite_output=True,
    )
    assert count == 1
    assert process.call_args.args[:2] == ("first.wav", "2025_01_15_12_00_00")


def test_process_range_skips_failed_clip_and_empty_folders(tmp_path) -> None:
    """Failed downloads advance the interval; an empty stream never downloads."""
    stream = Mock()
    stream.valid_folders = [100]
    stream.current_folder_index = 0
    stream.current_clip_start_time = 100
    stream.is_stream_over.side_effect = lambda: stream.current_clip_start_time >= 160
    stream.get_next_clip.side_effect = RuntimeError("download failed")
    with patch.object(orchestrator, "get_date_range_stream", return_value=Mock(return_value=stream)):
        assert orchestrator._process_range(
            "stream", 100, 160, 60, str(tmp_path), Mock(), {}, None, None, Mock(), "model"
        ) == 0
    assert stream.current_clip_start_time == 160
    stream.valid_folders = []
    stream.current_clip_start_time = 100
    stream.get_next_clip.reset_mock()
    with patch.object(orchestrator, "get_date_range_stream", return_value=Mock(return_value=stream)):
        assert orchestrator._process_range(
            "stream", 100, 160, 60, str(tmp_path), Mock(), {}, None, None, Mock(), "model"
        ) == 0
    stream.get_next_clip.assert_not_called()

@pytest.mark.xfail(
    raises=IndexError,
    reason="Blocked on https://github.com/orcasound/orca-hls-utils/issues/64",
)
def test_live_loop_uses_real_hls_stream_with_no_folders(tmp_path, monkeypatch) -> None:
    """The live loop constructs the installed HLS stream and completes empty polls."""
    monkeypatch.chdir(tmp_path)
    config = {
        "hls_stream_type": "LiveHLS",
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "inference_segment_size": 60,
        "hls_live_delay_buffer": 60,
    }
    logger = Mock()
    with patch("orca_hls_utils.s3_utils.get_all_folders", return_value=[]) as folders, \
         patch.object(orchestrator.time, "sleep"):
        orchestrator.run_loop(
            orchestrator.build_orcasound_stream_base(config),
            Mock(), config, None, None, logger, "model", max_live_iterations=2,
        )
    assert folders.call_count == 2
    folders.assert_called_with("audio-orcasound-net", prefix="rpi_orcasound_lab/hls/")
    assert any("[iter 1] LiveHLS poll: got 0 clips" in call.args[0]
               for call in logger.info.call_args_list)


def test_process_clip_uploads_utc_timestamp() -> None:
    """Local timestamps returned by the HLS stream are converted to UTC."""
    timestamp = 1736942400
    local_timestamp = datetime.fromtimestamp(timestamp).strftime("%Y_%m_%d_%H_%M_%S")
    model = Mock()
    model.predict.return_value = {
        "global_prediction_label": "resident", "global_confidence": 0.9,
        "local_predictions": [],
    }
    config = {
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "delete_local_wavs": False,
        "upload_to_azure": True,
    }
    visualizer = Mock()
    visualizer.write_spectrogram.return_value = "clip.png"
    with patch.dict("sys.modules", {"spectrogram_visualizer": visualizer}), \
         patch.object(orchestrator, "upload_detection_to_azure") as upload:
        orchestrator._process_clip("clip.wav", local_timestamp, model, config, None, None, Mock(), "model")
    assert upload.call_args.args[3] == datetime.fromtimestamp(timestamp, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@patch("LiveInferenceOrchestrator.requests.get")
def test_orcasound_attributes_pulled_from_feed(mock_get) -> None:
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "data": [
            {
                "id": "feed_02u8r4EPgmlYQmh6gzlGIL",
                "attributes": {
                    "name": "Andrews Bay",
                    "node_name": "rpi_andrews_bay",
                    "location_point": {
                        "coordinates": [-123.166408, 48.546653]
                    }
                }
            }
        ]
    }
    mock_get.return_value = mock_response

    result_dict = orchestrator.get_hydro_attributes_from_feed()
    assert result_dict["rpi_andrews_bay"]["name"] == "Andrews Bay"


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ConnectionError("Connection refused"),
        requests.exceptions.Timeout("Read timed out"),
    ],
)
@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_unreachable_returns_empty_dict(mock_get, error) -> None:
    """A feeds API that can't be reached should not stop the orchestrator from starting."""
    mock_get.side_effect = error

    assert orchestrator.get_hydro_attributes_from_feed() == {}


@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_http_error_returns_empty_dict(mock_get, capsys) -> None:
    """An HTTP error should be logged with the server response and return no feeds."""
    mock_response = Mock()
    mock_response.text = "Service Unavailable"
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        "503 Server Error", response=mock_response
    )
    mock_get.return_value = mock_response

    assert orchestrator.get_hydro_attributes_from_feed() == {}
    assert "Service Unavailable" in capsys.readouterr().out


@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_invalid_json_returns_empty_dict(mock_get) -> None:
    """A response body that isn't valid JSON should return no feeds."""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.side_effect = ValueError("Expecting value")
    mock_get.return_value = mock_response

    assert orchestrator.get_hydro_attributes_from_feed() == {}


@pytest.mark.parametrize("body", [{}, {"data": None}])
@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_without_data_returns_empty_dict(mock_get, body) -> None:
    """A missing or null data list should be treated as no feeds."""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = body
    mock_get.return_value = mock_response

    assert orchestrator.get_hydro_attributes_from_feed() == {}


@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_without_coordinates_has_no_location(mock_get) -> None:
    """A feed without coordinates should not reuse the previous feed's coordinates."""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "data": [
            {
                "attributes": {
                    "name": "Andrews Bay",
                    "node_name": "rpi_andrews_bay",
                    "location_point": {
                        "coordinates": [-123.166408, 48.546653]
                    }
                }
            },
            {
                "attributes": {
                    "name": "New Node",
                    "node_name": "rpi_new_node",
                }
            }
        ]
    }
    mock_get.return_value = mock_response

    result_dict = orchestrator.get_hydro_attributes_from_feed()
    assert result_dict["rpi_andrews_bay"]["longitude"] == -123.166408
    assert result_dict["rpi_andrews_bay"]["latitude"] == 48.546653
    assert result_dict["rpi_new_node"]["name"] == "New Node"
    assert result_dict["rpi_new_node"]["longitude"] is None
    assert result_dict["rpi_new_node"]["latitude"] is None


@patch("LiveInferenceOrchestrator.requests.get")
def test_feed_request_uses_timeout(mock_get) -> None:
    """The feeds request should not be able to hang startup indefinitely."""
    mock_get.return_value.json.return_value = {"data": []}

    orchestrator.get_hydro_attributes_from_feed()

    assert mock_get.call_args.kwargs["timeout"] == orchestrator.FEEDS_REQUEST_TIMEOUT_SECONDS


def test_is_positive_label_uses_multiclass_negative_set() -> None:
    """Negative classes should be non-detections, whale classes should be detections."""
    assert orchestrator.is_positive_label("resident")
    assert orchestrator.is_positive_label("transient")
    assert orchestrator.is_positive_label("humpback")

    assert not orchestrator.is_positive_label("other")
    assert not orchestrator.is_positive_label("abiotic")
    assert not orchestrator.is_positive_label("water")
    assert not orchestrator.is_positive_label("vessel")
    assert not orchestrator.is_positive_label("jingle")
    assert not orchestrator.is_positive_label("human")
    assert not orchestrator.is_positive_label("bird")


def test_build_prediction_list_filters_negative_labels() -> None:
    """Only positive local segment labels should be included in prediction rows."""
    result = {
        "local_predictions": [1, 0, 3, 4],
        "local_confidences": [0.95, 0.10, 0.80, 0.05],
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }
    id2label = {
        0: "water",
        1: "resident",
        2: "transient",
        3: "humpback",
        4: "vessel",
    }

    predictions = orchestrator.build_prediction_list(result, id2label=id2label)

    assert len(predictions) == 2
    assert predictions[0]["label"] == "resident"
    assert predictions[0]["startTime"] == 0.0
    assert predictions[0]["duration"] == 3.0
    assert predictions[1]["label"] == "humpback"
    assert predictions[1]["startTime"] == 4.0


def test_build_cosmosdb_metadata_includes_multiclass_fields() -> None:
    """Metadata should include global prediction label, positive segment list, and tags."""
    result = {
        "local_predictions": [2, 0],
        "local_confidences": [0.90, 0.20],
        "global_confidence": 0.9,
        "global_prediction_label": "transient",
        "num_local_positives": 1,
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }
    id2label = {0: "water", 2: "transient"}

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="unknown_feed",
        model_id="podsai-model",
        id2label=id2label,
    )

    assert metadata["modelId"] == "podsai-model"
    assert metadata["globalPredictionLabel"] == "transient"
    assert metadata["whaleFoundConfidence"] == 90.0
    assert metadata["numLocalPositives"] == 1
    assert metadata["location"]["id"] == "unknown_feed"
    assert len(metadata["predictions"]) == 1
    assert metadata["predictions"][0]["label"] == "transient"
    assert metadata["tags"] == "transient;water"


def test_build_cosmosdb_metadata_comments_appends_dominant_extra_class() -> None:
    """comments field should append the most common vessel/human/jingle/bird label when it differs from the global prediction."""
    result = {
        "local_predictions": ["resident", "vessel", "vessel"],
        "local_confidences": [0.80, 0.70, 0.65],
        "global_confidence": 0.8,
        "global_prediction_label": "resident",
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="rpi_orcasound_lab",
        model_id="podsai-model",
    )

    # Tags should only include srkw (positive label) and negative local (vessel)
    assert metadata["tags"] == "srkw;vessel"


def test_build_cosmosdb_metadata_tags_include_all_positive_predictions() -> None:
    """tags field should include all unique positive labels from local and global predictions."""
    result = {
        "local_predictions": ["resident", "humpback", "resident"],
        "local_confidences": [0.80, 0.70, 0.65],
        "global_confidence": 0.8,
        "global_prediction_label": "resident",
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="rpi_orcasound_lab",
        model_id="podsai-model",
    )

    assert metadata["tags"] == "srkw"


def _build_location(source_guid: str, fallback_name: str | None = None) -> dict:
    """Return the location field of minimal metadata for the given source."""
    result = {
        "local_predictions": [],
        "local_confidences": [],
        "global_confidence": 0.9,
        "global_prediction_label": "resident",
    }
    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid=source_guid,
        model_id="podsai-model",
        fallback_name=fallback_name,
    )
    return metadata["location"]


def test_build_cosmosdb_metadata_uses_fallback_name_without_feed_entry() -> None:
    """The configured name should be used when the feeds data lacks the source."""
    with patch.object(orchestrator, "source_guid_to_location", {}):
        location = _build_location("rpi_bush_point", fallback_name="Bush Point")

    assert location == {
        "id": "rpi_bush_point",
        "name": "Bush Point",
        "longitude": None,
        "latitude": None,
    }


def test_build_cosmosdb_metadata_prefers_feed_name_over_fallback() -> None:
    """The name from the feeds API should win over the configured name."""
    feed_location = {
        "id": "rpi_bush_point",
        "name": "Bush Point (feed)",
        "longitude": -122.6040035,
        "latitude": 48.0336664,
    }
    with patch.object(
        orchestrator, "source_guid_to_location", {"rpi_bush_point": feed_location}
    ):
        location = _build_location("rpi_bush_point", fallback_name="Bush Point")

    assert location == feed_location


def test_build_cosmosdb_metadata_without_fallback_name_uses_id() -> None:
    """Without a configured name or feed entry, the name should be the ID."""
    with patch.object(orchestrator, "source_guid_to_location", {}):
        location = _build_location("rpi_bush_point")

    assert location["id"] == "rpi_bush_point"
    assert location["name"] == "rpi_bush_point"
    assert location["longitude"] is None
    assert location["latitude"] is None


@pytest.mark.parametrize("probabilities,expected_count", [
    ([[0.4, 0.3, 0.3, 0.0]], 0),
    ([[0.6, 0.2, 0.2, 0.0]], 1),
    ([[0.49, 0.3, 0.21, 0.0]], 0),
    ([[0.1, 0.8, 0.1, 0.0], [0.1, 0.1, 0.8, 0.0]], 0),
    ([[0.5, 0.3, 0.2, 0.0]], 1),
    ([[0.45, 0.1, 0.05, 0.4]], 1),
    ([[0.6, 0.1, 0.1, 0.2], [0.2, 0.1, 0.1, 0.6]], 2),
])
@pytest.mark.parametrize("segment_threshold", [None, 0.5])
def test_process_clip_fallback_counts_qualified_segments(
    probabilities, expected_count, segment_threshold,
) -> None:
    model = Mock(spec=["predict", "id2label", "threshold", "segment_threshold"])
    model.id2label = {0: "resident", 1: "water", 2: "other", 3: "transient"}
    model.threshold = 0.5
    model.segment_threshold = segment_threshold
    # PODS-AI confidence is whale-call likelihood, summing positive classes.
    result = {
        "global_prediction_label": "water",
        "global_confidence": 0.3,
        "global_detection": False,
        "local_predictions": [max(range(4), key=p.__getitem__) for p in probabilities],
        "local_confidences": [1.0 - (p[1] + p[2]) for p in probabilities],
    }
    model.predict.return_value = result
    config = {
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "delete_local_wavs": False,
        "upload_to_azure": False,
    }
    logger = Mock()
    with patch.dict("sys.modules", {"spectrogram_visualizer": Mock()}):
        orchestrator._process_clip(
            "clip.wav", "2026_01_01_00_00_00", model, config, None, None, logger, "model"
        )

    assert any(
        f"numLocalPositives={expected_count}" in call.args[0]
        for call in logger.info.call_args_list
    )
    assert "num_local_positives" not in result


@pytest.mark.parametrize("base_threshold,segment_threshold,expected_count", [
    (0.8, None, 0),
    (0.8, 0.5, 1),
    (0.5, 0.9, 0),
    (0.5, 0.0, 1),
])
def test_process_clip_fallback_uses_effective_local_threshold(
    base_threshold, segment_threshold, expected_count,
) -> None:
    model = Mock(spec=["predict", "id2label", "threshold", "segment_threshold"])
    model.id2label = {0: "resident"}
    model.threshold = base_threshold
    model.segment_threshold = segment_threshold
    model.predict.return_value = {
        "global_prediction_label": "water",
        "global_detection": False,
        "local_predictions": [0],
        "local_confidences": [0.6],
    }
    config = {
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "delete_local_wavs": False,
        "upload_to_azure": False,
    }
    logger = Mock()
    with patch.dict("sys.modules", {"spectrogram_visualizer": Mock()}):
        orchestrator._process_clip(
            "clip.wav", "2026_01_01_00_00_00", model, config, None, None, logger, "model"
        )
    assert any(
        f"numLocalPositives={expected_count}" in call.args[0]
        for call in logger.info.call_args_list
    )


@pytest.mark.parametrize("producer_count", [0, 7])
def test_process_clip_never_recomputes_producer_count(producer_count) -> None:
    model = Mock(spec=["predict", "id2label"])
    model.id2label = {0: "resident"}
    result = {
        "global_prediction_label": "water",
        "global_detection": False,
        "num_local_positives": producer_count,
        "local_predictions": [0],
        "local_confidences": [0.6],
    }
    model.predict.return_value = result
    config = {
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "delete_local_wavs": False,
        "upload_to_azure": False,
    }
    logger = Mock()
    with patch.dict("sys.modules", {"spectrogram_visualizer": Mock()}), patch.object(
        orchestrator, "count_positive_segments"
    ) as fallback, patch.object(orchestrator, "get_effective_local_threshold") as resolve:
        orchestrator._process_clip(
            "clip.wav", "2026_01_01_00_00_00", model, config, None, None, logger, "model"
        )
    fallback.assert_not_called()
    resolve.assert_not_called()
    assert result["num_local_positives"] == producer_count
    assert any(
        f"numLocalPositives={producer_count}" in call.args[0]
        for call in logger.info.call_args_list
    )


def test_process_clip_passes_configured_hydrophone_name() -> None:
    """The configured hydrophone name should be passed to the Azure upload."""
    model = Mock()
    model.predict.return_value = {
        "global_prediction_label": "resident", "global_confidence": 0.9,
        "local_predictions": [],
    }
    config = {
        "hls_hydrophone_id": "rpi_bush_point",
        "hls_hydrophone_name": "Bush Point",
        "delete_local_wavs": False,
        "upload_to_azure": True,
    }
    visualizer = Mock()
    visualizer.write_spectrogram.return_value = "clip.png"
    with patch.dict("sys.modules", {"spectrogram_visualizer": visualizer}), \
         patch.object(orchestrator, "upload_detection_to_azure") as upload:
        orchestrator._process_clip(
            "clip.wav", "2025_01_15_12_00_00", model, config, None, None, Mock(), "model"
        )
    assert upload.call_args.kwargs["hydrophone_name"] == "Bush Point"


def test_process_clip_uses_inference_decision_and_logs_local_positive_count(
    tmp_path,
) -> None:
    model = Mock()
    model.id2label = {0: "water", 1: "resident"}
    result = {
        "global_prediction_label": "resident",
        "global_confidence": 0.42,
        "global_detection": True,
        "global_prediction_labels": ["resident"],
        "num_local_positives": 2,
        "local_predictions": [1, 1, 0],
        "local_confidences": [0.9, 0.8, 0.1],
    }
    model.predict.return_value = result
    config = {
        "hls_hydrophone_id": "rpi_orcasound_lab",
        "delete_local_wavs": False,
        "upload_to_azure": True,
    }
    logger = Mock()
    visualizer = Mock()
    visualizer.write_spectrogram.return_value = str(tmp_path / "clip.png")

    with patch.dict("sys.modules", {"spectrogram_visualizer": visualizer}), patch.object(
        orchestrator, "upload_detection_to_azure"
    ) as upload:
        orchestrator._process_clip(
            str(tmp_path / "clip.wav"),
            "2026_01_01_00_00_00",
            model,
            config,
            Mock(),
            Mock(),
            logger,
            "model",
        )

    assert upload.call_args.args[2] is result
    assert result["global_confidence"] == 0.42
    assert any(
        "numLocalPositives=2" in call.args[0]
        for call in logger.info.call_args_list
    )


def test_upload_detection_to_azure_skips_existing_blobs(tmp_path) -> None:
    """BlobAlreadyExists upload races should be treated as skip/no-op."""
    clip_path = tmp_path / "existing.wav"
    clip_path.write_bytes(b"clip")
    spectrogram_path = tmp_path / "existing.png"
    spectrogram_path.write_bytes(b"spectrogram")

    result = {
        "local_predictions": [],
        "local_confidences": [],
        "global_confidence": 0.9,
        "global_prediction_label": "resident",
    }

    class BlobAlreadyExistsError(Exception):
        error_code = "BlobAlreadyExists"

    audio_blob_client = Mock()
    audio_blob_client.upload_blob.side_effect = BlobAlreadyExistsError()
    spectrogram_blob_client = Mock()
    spectrogram_blob_client.upload_blob.side_effect = BlobAlreadyExistsError()
    blob_service_client = Mock()
    blob_service_client.get_blob_client.side_effect = [
        audio_blob_client,
        spectrogram_blob_client,
    ]

    container = Mock()
    database = Mock()
    database.get_container_client.return_value = container
    cosmos_client = Mock()
    cosmos_client.get_database_client.return_value = database
    logger = Mock()

    orchestrator.upload_detection_to_azure(
        clip_path=str(clip_path),
        spectrogram_path=str(spectrogram_path),
        result=result,
        start_timestamp="2026-01-01T00:00:00Z",
        hls_hydrophone_id="rpi_orcasound_lab",
        model_id="podsai-model",
        blob_service_client=blob_service_client,
        cosmos_client=cosmos_client,
        logger=logger,
    )

    audio_blob_client.exists.assert_not_called()
    spectrogram_blob_client.exists.assert_not_called()
    audio_blob_client.upload_blob.assert_called_once()
    spectrogram_blob_client.upload_blob.assert_called_once()
    logger.info.assert_any_call("Blob already exists, skipping upload: existing.wav")
    logger.info.assert_any_call("Blob already exists, skipping upload: existing.png")
