#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf


def test_factory_rejects_removed_model_type():
    """The model factory rejects model types that are no longer supported."""
    from model_inference import get_model_inference

    with pytest.raises(ValueError, match="Unknown model type"):
        get_model_inference(model_type="fastai")


def test_onnx_factory_treats_unset_aggregation_options_as_omitted():
    """Explicit None defaults must not leak unsupported kwargs into ONNX."""
    from model_inference import get_model_inference

    with patch("podsai_onnx_inference.get_podsai_onnx_inference") as factory:
        result = get_model_inference(
            model_path="model.onnx", model_type="podsai", threshold=0.7,
            aggregation_strategy=None, mean_top_k=None, segment_threshold=None,
            aggregation_threshold=None, require_n_positive_segments=None,
            use_strict_require_n=None,
        )
    factory.assert_called_once_with("model.onnx", feature_extractor=None, threshold=0.7)
    assert result is factory.return_value


def test_orcahello_factory_forwards_model_revision():
    """The generic model factory forwards revisions to the OrcaHello loader."""
    from model_inference import get_model_inference

    revision = "0123456789abcdef0123456789abcdef01234567"
    with patch("orcahello_inference.get_orcahello_srkw_inference") as factory:
        get_model_inference(
            model_path="orcasound/orcahello-srkw-detector-v1",
            model_type="orcahello",
            model_revision=revision,
        )

    factory.assert_called_once_with(
        "orcasound/orcahello-srkw-detector-v1", model_revision=revision
    )


def test_onnx_factory_forwards_extractor_and_revision():
    """The ONNX backend receives the extractor and HF revision options."""
    from model_inference import get_model_inference

    factory = MagicMock()
    with patch.dict(
        "sys.modules",
        {"podsai_onnx_inference": SimpleNamespace(
            get_podsai_onnx_inference=factory
        )},
    ):
        get_model_inference(
            model_path="model.onnx",
            model_type="podsai",
            feature_extractor="example/model",
            model_revision="0123456789abcdef",
        )

    factory.assert_called_once_with(
        "model.onnx",
        feature_extractor="example/model",
        model_revision="0123456789abcdef",
    )


@pytest.mark.parametrize("option,value", [
    ("aggregation_strategy", "mean_thresholded"),
    ("mean_top_k", 2),
    ("segment_threshold", 0.5),
    ("aggregation_threshold", 0.5),
    ("require_n_positive_segments", 2),
    ("use_strict_require_n", False),
])
def test_onnx_factory_rejects_unsupported_aggregation_options(option, value):
    """Unsupported options must fail before an ONNX model can be loaded."""
    from model_inference import get_model_inference

    with pytest.raises(ValueError, match=option):
        get_model_inference("model.onnx", **{option: value})


def test_orcahello_loader_passes_revision_only_for_hub_models(tmp_path):
    """Only Hub model loads receive a requested revision."""
    from orcahello_inference import OrcaHelloSRKWInference

    calls = []

    class FakeDetector:
        """Minimal detector stub for testing model loading arguments."""

        _device = "cpu"
        _dtype = "float32"

        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            calls.append((model_path, kwargs))
            return cls()

        def eval(self):
            return self

    class FakeConfig:
        """Minimal inference configuration stub."""

        @classmethod
        def from_dict(cls, values):
            return SimpleNamespace(as_dict=lambda: values)

    revision = "0123456789abcdef0123456789abcdef01234567"
    with patch(
        "orcahello_inference._get_orcahello_classes",
        return_value=(FakeDetector, FakeConfig),
    ):
        OrcaHelloSRKWInference("orcasound/model", model_revision=revision)

        local_model = tmp_path / "local-model"
        local_model.mkdir()
        OrcaHelloSRKWInference(str(local_model), model_revision=revision)
        OrcaHelloSRKWInference("orcasound/model")

    assert calls[0] == ("orcasound/model", {"config": {}, "revision": revision})
    assert calls[1] == (str(local_model), {"config": {}})
    assert calls[2] == ("orcasound/model", {"config": {}})

def test_orcahello_passes_aggregation_config_to_detector():
    from orcahello_inference import (OrcaHelloSRKWInference, _get_orcahello_classes)

    _, OrcaHelloConfig = _get_orcahello_classes()

    captured = {}

    class FakeDetector:
        _device = "cpu"
        _dtype = "float32"
    
        @classmethod
        def from_pretrained(cls, model_path, config, **kwargs):
            return cls()

        def eval(self):
            return self

        def detect_srkw_from_file(self, wav_path, config):
            captured["config"] = config

            return SimpleNamespace(
                local_predictions=[1, 1, 0, 0],
                local_confidences=[0.9, 0.6, 0.4, 0.2],
                global_prediction=1,
                global_confidence=0.75,
            )

    with patch(
        "orcahello_inference._get_orcahello_classes",
        return_value=(FakeDetector, OrcaHelloConfig),
    ):
        model = OrcaHelloSRKWInference(
            model_path="fake-model",
            config={
                "global_prediction": {
                    "aggregation_strategy": "mean_thresholded",
                }
            },
        )

        result = model.predict("fake.wav")

        assert (
             captured["config"].global_prediction.aggregation_strategy
            == "mean_thresholded"
        )
        assert result["global_confidence"] == 0.75

def test_export_wave_file_closes_output_before_decoding(tmp_path):
    """An exported segment is fully readable before the next pipeline stage."""
    from model_inference import export_wave_file
    from pydub import AudioSegment

    source = tmp_path / "source.wav"
    destination = tmp_path / "segment.wav"
    sf.write(source, np.zeros(16000, dtype=np.float32), 16000)

    export_wave_file(AudioSegment.from_wav(source), 0, 1, destination)
    samples, sample_rate = sf.read(destination)

    assert sample_rate == 16000
    assert len(samples) == 16000
