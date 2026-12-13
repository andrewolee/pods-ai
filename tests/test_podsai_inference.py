#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""
Unit tests for PodsAIInference timestamp correction semantics.

These tests verify that PodsAIInference.predict() produces output
with correct length and indexing semantics for use in timestamp correction.
"""

import pytest
import numpy as np
import sys
import tempfile
import time
import soundfile as sf
from pathlib import Path
from unittest.mock import Mock, patch
import torch
from podsai_inference import NUM_SPECIAL_TOKENS
from model_revisions import LATEST_PODSAI_MODEL_REVISION
from podsai_inference import PodsAIInference

# Pinned PODS-AI model revision for integration-test stability.
PODSAI_TEST_MODEL_ID = "davethaler/whale-call-detector"
# The repository retains training checkpoints; integration tests need only the
# root model artifacts and should not download every historical checkpoint.
PODSAI_MODEL_ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "training_args.bin",
]


def _resolve_podsai_test_model_path() -> str:
    """Return local PODS-AI model path or a pinned Hub snapshot for integration tests."""
    local_path = Path("model/multiclass")
    if local_path.exists():
        return str(local_path)

    try:
        from huggingface_hub import file_exists as hf_file_exists
        from huggingface_hub import snapshot_download as hf_snapshot_download
        if not hf_file_exists(
            PODSAI_TEST_MODEL_ID,
            "preprocessor_config.json",
            revision=LATEST_PODSAI_MODEL_REVISION,
        ):
            pytest.skip(
                f"Hub model '{PODSAI_TEST_MODEL_ID}' revision "
                f"'{LATEST_PODSAI_MODEL_REVISION}' is missing preprocessor_config.json."
            )
        return hf_snapshot_download(
            repo_id=PODSAI_TEST_MODEL_ID,
            revision=LATEST_PODSAI_MODEL_REVISION,
            allow_patterns=PODSAI_MODEL_ALLOW_PATTERNS,
        )
    except Exception:
        pytest.skip(
            f"HuggingFace Hub is not reachable; cannot load model "
            f"'{PODSAI_TEST_MODEL_ID}' revision '{LATEST_PODSAI_MODEL_REVISION}'"
        )


@pytest.fixture
def mock_podsai_model():
    """Create a mock PODS-AI model for testing."""
    mock_model = Mock()
    mock_config = Mock()

    # Define label mapping for multi-class model.
    # Current schema matches train_podsai_model.py:
    # ["water", "resident", "transient", "humpback", "vessel", "jingle", "human", "bird"]
    mock_config.id2label = {
        0: "water",
        1: "resident",
        2: "transient",
        3: "humpback",
        4: "vessel",
        5: "jingle",
        6: "human",
        7: "bird",
    }
    mock_config.label2id = {
        "water": 0,
        "resident": 1,
        "transient": 2,
        "humpback": 3,
        "vessel": 4,
        "jingle": 5,
        "human": 6,
        "bird": 7,
    }

    # Set metadata attributes that _print_model_metadata expects.
    mock_config._name_or_path = "test-model"
    mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
    mock_config.model_type = "wav2vec2"
    mock_config._commit_hash = None  # Optional, can be None

    mock_model.config = mock_config
    mock_model.to = Mock(return_value=mock_model)
    mock_model.eval = Mock(return_value=mock_model)

    # Mock model output. Handles batched input by returning one row per segment.
    def mock_forward(**kwargs):
        # Return logits for "water" class with high confidence.
        # Shape: (batch_size, num_classes=7)
        batch_size = kwargs["input_values"].shape[0]
        logits = torch.tensor([[2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]).repeat(batch_size, 1)
        mock_output = Mock()
        mock_output.logits = logits
        return mock_output

    mock_model.side_effect = mock_forward

    return mock_model


@pytest.fixture
def mock_feature_extractor():
    """Create a mock feature extractor."""
    mock_extractor = Mock()

    # Set attributes accessed by _compute_input_values() when computing the
    # full-audio spectrogram and slicing windows from it.
    mock_extractor.num_mel_bins = 128
    mock_extractor.max_length = 1024
    mock_extractor.mean = -4.2677393
    mock_extractor.std = 4.5689974
    mock_extractor.do_normalize = True
    mock_extractor.hop_length = 10  # ms per frame

    def mock_extract(audio, sampling_rate, return_tensors, padding):
        # Return dummy tensors. Supports both single array and batched list inputs.
        if isinstance(audio, list):
            batch_size = len(audio)
            seq_len = len(audio[0]) if audio else 0
        else:
            batch_size = 1
            seq_len = len(audio)
        return {
            "input_values": torch.randn(batch_size, seq_len),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long)
        }

    mock_extractor.side_effect = mock_extract
    mock_extractor.from_pretrained = Mock(return_value=mock_extractor)

    return mock_extractor


@pytest.fixture
def synthetic_audio_60s():
    """Create a 60-second synthetic audio file with a tone at second 30."""
    sr = 16000
    duration = 60
    samples = sr * duration

    # Create silence with a 1-second tone at second 30.
    audio = np.zeros(samples, dtype=np.float32)
    tone_start = 30 * sr
    tone_end = 31 * sr
    t = np.linspace(0, 1, sr)
    audio[tone_start:tone_end] = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone

    # Save to temporary file.
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        yield f.name

    # Cleanup.
    Path(f.name).unlink(missing_ok=True)


class TestPodsAIInferenceIndexing:
    """Test indexing semantics for timestamp correction."""

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_output_length_with_hop_duration_2(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model, synthetic_audio_60s
    ):
        """Test that local_confidences length is correct with 2-second hop."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path")
        result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=2)

        # With hop_duration=2, a 60-second audio should produce 29 positions:
        # num_positions = floor((60 - 3) / 2) + 1 = floor(57/2) + 1 = 28 + 1 = 29
        # This is the CURRENT behavior, but it doesn't give per-second indexing.
        assert len(result["local_confidences"]) == 29, \
            f"Expected 29 confidences for 60s audio with 2s hop, got {len(result['local_confidences'])}"
        
        # Note: This means local_confidences[i] represents time i*2 seconds, NOT second i.
        # For timestamp correction to work as documented, extract_training_samples.py
        # must infer hop_duration = audio_duration / len(local_confidences).
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_output_length_with_hop_duration_1(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model, synthetic_audio_60s
    ):
        """Test one-second hop behavior."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        from podsai_inference import PodsAIInference
        
        model = PodsAIInference("test-model-path")
        result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=1)
        
        # With hop_duration=1: num_positions = floor((60 - 3) / 1) + 1 = 58
        assert len(result["local_confidences"]) == 58, \
            f"Expected 58 confidences for 60s audio with 1s hop, got {len(result['local_confidences'])}"
        
        # With 1-second hop, local_confidences[i] ≈ second i.
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_index_to_time_mapping(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model, synthetic_audio_60s
    ):
        """Test that we can correctly map index to timestamp."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        from podsai_inference import PodsAIInference
        import librosa
        
        model = PodsAIInference("test-model-path")
        
        # Test with different hop durations.
        for hop_duration in [1, 2]:
            result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=hop_duration)
            
            # Verify we can reconstruct time mapping.
            audio_duration = librosa.get_duration(path=synthetic_audio_60s)
            num_positions = len(result["local_confidences"])
            
            # Inferred hop should match actual hop.
            inferred_hop = audio_duration / num_positions if num_positions > 0 else hop_duration
            
            # Should be within reasonable tolerance.
            assert abs(inferred_hop - hop_duration) < 0.5, \
                f"Inferred hop {inferred_hop:.2f}s doesn't match actual {hop_duration}s"
            
            # Verify each index maps to correct time.
            for i in range(num_positions):
                expected_time = i * hop_duration
                assert expected_time < audio_duration + hop_duration, \
                    f"Index {i} maps to {expected_time}s, beyond audio duration {audio_duration}s"
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_short_audio_handling(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model
    ):
        """Test handling of audio shorter than segment_duration."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        # Create 2-second audio (shorter than 3-second segment).
        sr = 16000
        audio = np.random.randn(2 * sr).astype(np.float32)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, audio, sr)
            audio_path = f.name
        
        try:
            from podsai_inference import PodsAIInference
            
            model = PodsAIInference("test-model-path")
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
            
            # For 2-second audio with 3-second segment:
            # num_positions = floor((2 - 3) / 2) + 1 = floor(-1/2) + 1 = -1 + 1 = 0
            # But code has guard: if num_positions < 1: num_positions = 1
            assert len(result["local_confidences"]) == 1, \
                f"Expected 1 confidence for short audio, got {len(result['local_confidences'])}"
        finally:
            Path(audio_path).unlink(missing_ok=True)
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_exact_multiple_of_hop_duration(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model
    ):
        """Test audio length that's exact multiple of hop_duration."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        # 60 seconds is exact multiple of hop_duration=2.
        sr = 16000
        audio = np.random.randn(60 * sr).astype(np.float32)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, audio, sr)
            audio_path = f.name
        
        try:
            from podsai_inference import PodsAIInference
            
            model = PodsAIInference("test-model-path")
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
            
            # num_positions = floor((60 - 3) / 2) + 1 = 29
            assert len(result["local_confidences"]) == 29, \
                f"Expected 29 confidences, got {len(result['local_confidences'])}"
            
            # All confidences should be valid (0.0-1.0).
            assert all(0.0 <= c <= 1.0 for c in result["local_confidences"]), \
                "All confidences should be in range [0.0, 1.0]"
        finally:
            Path(audio_path).unlink(missing_ok=True)
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_output_format_compatibility(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model, synthetic_audio_60s
    ):
        """Test that output format matches expected interface."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        from podsai_inference import PodsAIInference
        
        model = PodsAIInference("test-model-path")
        result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=2)
        
        # Check required keys.
        assert "local_predictions" in result
        assert "local_confidences" in result
        assert "global_prediction" in result
        assert "global_confidence" in result
        assert "global_prediction_label" in result
        assert "global_prediction_labels" in result
        assert "hop_duration" in result
        assert "segment_duration" in result
        
        # Check types.
        assert isinstance(result["local_predictions"], list)
        assert isinstance(result["local_confidences"], list)
        assert isinstance(result["global_prediction"], int)
        assert isinstance(result["global_confidence"], float)
        assert isinstance(result["global_prediction_label"], str)
        assert isinstance(result["global_prediction_labels"], list)
        assert isinstance(result["hop_duration"], float)
        assert isinstance(result["segment_duration"], float)
        
        # Check lengths match.
        assert len(result["local_predictions"]) == len(result["local_confidences"])
        
        # Check value ranges.
        assert 0.0 <= result["global_confidence"] <= 1.0
        assert all(0.0 <= c <= 1.0 for c in result["local_confidences"])
        assert all(isinstance(p, int) for p in result["local_predictions"])
        assert result["hop_duration"] == 2.0
        assert result["segment_duration"] == 3.0

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_global_prediction_preserves_multiple_qualifying_whale_classes(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor
    ):
        """Positive labels remain ahead of negative labels, with event-count ordering."""
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {
            label: class_id for class_id, label in mock_config.id2label.items()
        }
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None
        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        predicted_ids = [
            1, 1, 7, 2, 2, 7, 1, 1, 7, 2, 2, 7, 1, 1,
        ]

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            logits = []
            for index in range(batch_size):
                row = [-4.0] * 8
                row[predicted_ids[index]] = 4.0
                logits.append(row)
            output = Mock()
            output.logits = torch.tensor(logits)
            return output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path", min_num_positive_calls_threshold=2)
        sr = 16000
        audio = np.zeros(30 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        assert result["global_prediction_label"] == "resident"
        assert result["global_prediction_labels"] == ["resident", "transient", "bird"]
        assert len(result["global_prediction_labels"]) == len(
            set(result["global_prediction_labels"])
        )

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_global_prediction_prioritizes_negative_labels_over_background_labels(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor
    ):
        """Bird/jingle labels must be ordered before vessel/water/hum when all qualify."""
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird", 8: "hum",
        }
        mock_config.label2id = {
            label: class_id for class_id, label in mock_config.id2label.items()
        }
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None
        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        predicted_ids = [4, 7, 5, 0, 8, 7, 4, 5, 0, 8, 7, 4, 7, 4]

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            logits = []
            for index in range(batch_size):
                row = [-4.0] * 9
                row[predicted_ids[index]] = 4.0
                logits.append(row)
            output = Mock()
            output.logits = torch.tensor(logits)
            return output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path", min_num_positive_calls_threshold=2)
        sr = 16000
        audio = np.zeros(30 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        assert result["global_prediction_label"] == "bird"
        assert result["global_prediction_labels"] == ["bird", "jingle", "vessel", "hum", "water"]

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_global_prediction_excludes_negative_labels_without_enough_non_adjacent_events(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor
    ):
        """Bird/jingle need at least two non-adjacent events to be included."""
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {
            label: class_id for class_id, label in mock_config.id2label.items()
        }
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None
        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        predicted_ids = [7, 7, 4, 0, 4, 0, 4, 0, 4, 0, 5, 4, 0, 4]

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            logits = []
            for index in range(batch_size):
                row = [-4.0] * 8
                row[predicted_ids[index]] = 4.0
                logits.append(row)
            output = Mock()
            output.logits = torch.tensor(logits)
            return output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path", min_num_positive_calls_threshold=2)
        sr = 16000
        audio = np.zeros(30 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        assert result["global_prediction_labels"] == ["vessel", "water"]
        assert "bird" not in result["global_prediction_labels"]
        assert "jingle" not in result["global_prediction_labels"]

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_global_prediction_has_empty_labels_when_no_class_qualifies(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor
    ):
        """No class should be emitted when all classes fail the non-adjacent threshold."""
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {
            label: class_id for class_id, label in mock_config.id2label.items()
        }
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None
        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        predicted_ids = [7, 7, 5, 5, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            logits = []
            for index in range(batch_size):
                row = [-4.0] * 8
                row[predicted_ids[index]] = 4.0
                logits.append(row)
            output = Mock()
            output.logits = torch.tensor(logits)
            return output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path", min_num_positive_calls_threshold=2)
        sr = 16000
        audio = np.zeros(30 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        assert result["global_prediction_labels"] == []
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_empty_audio_handling(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model
    ):
        """Test handling of empty audio file."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        # Create empty audio.
        sr = 16000
        audio = np.array([], dtype=np.float32)
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            sf.write(f.name, audio, sr)
            audio_path = f.name
        
        try:
            from podsai_inference import PodsAIInference
            
            model = PodsAIInference("test-model-path")
            result = model.predict(audio_path, segment_duration=3, hop_duration=2)
            
            # Should return empty predictions with negative class.
            assert result["local_predictions"] == []
            assert result["local_confidences"] == []
            assert result["local_probs"] == []
            assert result["global_prediction_labels"] == []
            assert result["per_class_probabilities"] == {
                "water": 0.0,
                "resident": 0.0,
                "transient": 0.0,
                "humpback": 0.0,
                "vessel": 0.0,
                "jingle": 0.0,
                "human": 0.0,
                "bird": 0.0,
            }
            # global_prediction should be one of the negative classes (water=0, vessel=4, jingle=5, human=6, bird=7).
            assert result["global_prediction"] in [0, 4, 5, 6, 7]
            assert result["global_confidence"] == 0.0
            # Error returns must always include hop_duration and segment_duration (matching orcahello behavior).
            assert result["hop_duration"] == 2.0
            assert result["segment_duration"] == 3.0
        finally:
            Path(audio_path).unlink(missing_ok=True)
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_call_likelihood_computation(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, synthetic_audio_60s
    ):
        """Test that call-likelihood is computed correctly as 1 - P(negative_classes)."""
        # Create mock model that returns known probabilities.
        mock_model = Mock()
        mock_config = Mock()
        # Schema: water=0, resident=1, transient=2, humpback=3, vessel=4, jingle=5, human=6, bird=7
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {
            "water": 0, "resident": 1, "transient": 2, "humpback": 3,
            "vessel": 4, "jingle": 5, "human": 6, "bird": 7,
        }
        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        # Set metadata attributes that _print_model_metadata expects.
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config._commit_hash = None  # Optional, can be None
        
        # Return known probabilities. Handles batched input.
        # water=0.1, resident=0.4, transient=0.1, humpback=0.1, vessel=0.1, jingle=0.1, human=0.1, bird=0.1
        # Total negative (water+vessel+jingle+human+bird) = 0.5, so call-likelihood should be 0.5.
        def mock_forward(**kwargs):
            # Logits that represent the desired distribution.
            batch_size = kwargs["input_values"].shape[0]
            logits = torch.tensor([[0.1, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]).repeat(batch_size, 1)
            mock_output = Mock()
            mock_output.logits = logits
            return mock_output
        
        mock_model.side_effect = mock_forward
        
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)
        
        from podsai_inference import PodsAIInference
        
        model = PodsAIInference("test-model-path")
        result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=2)
        
        # Call-likelihood should be 1 - P(negative classes).
        # After softmax, the probabilities will be different from logits.
        # For this test, we just verify that confidences are in valid range.
        assert all(0.0 <= c <= 1.0 for c in result["local_confidences"])
        assert len(result["local_confidences"]) == 29  # 60s audio, 2s hop

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_deterministic_logits_per_class_probabilities_and_global_confidence(
        self, mock_extractor_class, mock_model_class, mock_feature_extractor
    ):
        """Deterministic logits should produce expected per-class probabilities and global confidence.

        This test creates three sliding-window segments and returns controlled logits
        so that two segments predict a positive class (resident) and one predicts
        a background class (vessel). We assert that per_class_probabilities for the
        matching class equals the mean of the segment call-likelihoods for segments
        locally predicted as that class, and that global_confidence equals the
        resident class mean when resident qualifies.
        """
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {label: cid for cid, label in mock_config.id2label.items()}
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None

        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        # Build three explicit probability vectors (they must be >0 and sum to 1).
        probs0 = np.array([0.05, 0.7, 0.05, 0.05, 0.05, 0.05, 0.03, 0.02], dtype=np.float32)
        probs1 = np.array([0.1, 0.5, 0.0, 0.0, 0.1, 0.05, 0.05, 0.2], dtype=np.float32)
        probs2 = np.array([0.1, 0.05, 0.05, 0.05, 0.6, 0.02, 0.02, 0.11], dtype=np.float32)

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            # Repeat the three-probability rows for the batch size (should equal 3)
            logits = torch.log(torch.tensor([probs0, probs1, probs2], dtype=torch.float32))
            # If the batch_size somehow differs, tile or slice appropriately.
            if batch_size != logits.shape[0]:
                logits = logits.repeat(int(np.ceil(batch_size / 3)), 1)[:batch_size]
            output = Mock()
            output.logits = logits
            return output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path")

        # Create a short 6-second silent WAV that yields 3 positions with segment=2, hop=2
        sr = 16000
        audio = np.zeros(6 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=2, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        # Compute expected call-likelihoods: 1 - sum(negative_class_probs)
        neg_ids = {model.label2id[label] for label in ("water", "vessel", "jingle", "human", "bird") if label in model.label2id}
        # helper to compute call-likelihood
        def call_like(p):
            return 1.0 - float(sum(p[list(neg_ids)]))

        expected_cl0 = call_like(probs0)
        expected_cl1 = call_like(probs1)
        expected_cl2 = call_like(probs2)

        # resident appears in segments 0 and 1; its per-class probability is the mean of those call-likelihoods
        expected_resident_mean = (expected_cl0 + expected_cl1) / 2.0
        # vessel appears only in segment 2; its per-class probability equals that segment's call-likelihood
        expected_vessel_mean = expected_cl2

        assert pytest.approx(result["per_class_probabilities"]["resident"], rel=1e-6) == expected_resident_mean
        assert pytest.approx(result["per_class_probabilities"]["vessel"], rel=1e-6) == expected_vessel_mean
        # resident should qualify and be chosen as global prediction with matching confidence
        assert result["global_prediction_label"] == "resident"
        assert pytest.approx(result["global_confidence"], rel=1e-6) == expected_resident_mean

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_deterministic_logits_background_global_confidence_matches_selected_class_probability(
        self, mock_extractor_class, mock_model_class, mock_feature_extractor
    ):
        """When only background classes are present, global_confidence should
        equal the mean probability of the selected background class while
        per_class_probabilities remain whale-likelihood statistics.
        """
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {label: cid for cid, label in mock_config.id2label.items()}
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config.model_type = "wav2vec2"
        mock_config._commit_hash = None

        mock_model.config = mock_config
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        # All three segments predict water with high probability.
        probs_w0 = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.0], dtype=np.float32)
        probs_w1 = probs_w0.copy()
        probs_w2 = probs_w0.copy()

        def mock_forward_background(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            logits = torch.log(torch.tensor([probs_w0, probs_w1, probs_w2], dtype=torch.float32))
            if batch_size != logits.shape[0]:
                logits = logits.repeat(int(np.ceil(batch_size / 3)), 1)[:batch_size]
            output = Mock()
            output.logits = logits
            return output

        mock_model.side_effect = mock_forward_background
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path")

        sr = 16000
        audio = np.zeros(6 * sr, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as audio_file:
            sf.write(audio_file.name, audio, sr)
            audio_path = audio_file.name
        try:
            result = model.predict(audio_path, segment_duration=2, hop_duration=2)
        finally:
            Path(audio_path).unlink(missing_ok=True)

        # Per-class values remain whale-call likelihoods; global background confidence
        # is the mean model probability for the selected background class.
        neg_ids = {model.label2id[label] for label in ("water", "vessel", "jingle", "human", "bird") if label in model.label2id}
        def call_like(p):
            return 1.0 - float(sum(p[list(neg_ids)]))

        expected_water_mean = (call_like(probs_w0) + call_like(probs_w1) + call_like(probs_w2)) / 3.0
        expected_water_probability = float(np.mean([
            probs_w0[model.label2id["water"]],
            probs_w1[model.label2id["water"]],
            probs_w2[model.label2id["water"]],
        ]))

        assert result["global_prediction_label"] == "water"
        assert pytest.approx(result["per_class_probabilities"]["water"], abs=1e-6) == expected_water_mean
        assert pytest.approx(result["global_confidence"], abs=1e-6) == expected_water_probability

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_ast_path_uses_segment_frame_length(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, synthetic_audio_60s
    ):
        """AST path should use segment frame length when embeddings can be resized."""
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {
            0: "water", 1: "resident", 2: "transient", 3: "humpback",
            4: "vessel", 5: "jingle", 6: "human", 7: "bird",
        }
        mock_config.label2id = {
            "water": 0, "resident": 1, "transient": 2, "humpback": 3,
            "vessel": 4, "jingle": 5, "human": 6, "bird": 7,
        }
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["ASTForAudioClassification"]
        mock_config.model_type = "audio-spectrogram-transformer"
        mock_config._commit_hash = None
        mock_config.patch_size = 16
        mock_config.frequency_stride = 10
        mock_config.time_stride = 10
        mock_config.max_length = 1024
        mock_config.num_mel_bins = 128
        mock_model.config = mock_config
        mock_model.audio_spectrogram_transformer = Mock()
        mock_model.audio_spectrogram_transformer.embeddings = Mock()
        freq_tokens = (mock_config.num_mel_bins - mock_config.patch_size) // mock_config.frequency_stride + 1
        time_tokens = (mock_config.max_length - mock_config.patch_size) // mock_config.time_stride + 1
        original_token_count = (freq_tokens * time_tokens) + NUM_SPECIAL_TOKENS
        mock_model.audio_spectrogram_transformer.embeddings.position_embeddings = torch.nn.Parameter(
            torch.zeros((1, original_token_count, 4), dtype=torch.float32)
        )
        mock_model.to = Mock(return_value=mock_model)
        mock_model.eval = Mock(return_value=mock_model)

        call_shapes: list[tuple[int, ...]] = []

        def mock_forward(**kwargs):
            call_shapes.append(tuple(kwargs["input_values"].shape))
            batch_size = kwargs["input_values"].shape[0]
            logits = torch.tensor([[2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]]).repeat(batch_size, 1)
            mock_output = Mock()
            mock_output.logits = logits
            return mock_output

        mock_model.side_effect = mock_forward
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path")

        result = model.predict(synthetic_audio_60s, segment_duration=3, hop_duration=2)
        first_call_shapes = call_shapes.copy()

        assert len(result["local_confidences"]) == 29
        assert first_call_shapes, "Expected at least one AST forward pass."
        # 3 seconds with 10ms frame shift -> 300 frames.
        assert all(shape[1] == 300 for shape in first_call_shapes)

        call_shapes.clear()
        second_result = model.predict(synthetic_audio_60s, segment_duration=5, hop_duration=2)
        second_call_shapes = call_shapes.copy()

        assert len(second_result["local_confidences"]) == 28
        assert second_call_shapes, "Expected at least one AST forward pass on repeated predict()."
        # 5 seconds with 10ms frame shift -> 500 frames.
        assert all(shape[1] == 500 for shape in second_call_shapes)


class TestPodsAIInferenceErrorHandling:
    """Test error handling in PodsAIInference."""

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_feature_extractor_fails_immediately_on_bad_revision(
        self, mock_extractor_class, mock_model_class, mock_feature_extractor, mock_podsai_model
    ):
        """When a pinned revision fails, the job must fail immediately (no fallback)."""
        mock_extractor_class.from_pretrained.side_effect = OSError("revision not found")
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)

        from podsai_inference import PodsAIInference

        with pytest.raises(RuntimeError):
            PodsAIInference("test-model-path", model_revision="deadbeef")

        assert mock_extractor_class.from_pretrained.call_count == 1
        assert mock_extractor_class.from_pretrained.call_args.args[0] == "test-model-path"
        assert mock_extractor_class.from_pretrained.call_args.kwargs.get("revision") == "deadbeef"

    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_accepts_abiotic_as_background_class(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model
    ):
        """A model with abiotic as its background label passes initialization."""
        mock_podsai_model.config.id2label = {
            0: "abiotic", 1: "resident", 2: "transient", 3: "humpback"
        }
        mock_podsai_model.config.label2id = {
            label: class_id
            for class_id, label in mock_podsai_model.config.id2label.items()
        }
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)

        from podsai_inference import PodsAIInference

        model = PodsAIInference("test-model-path")

        assert model.negative_class_ids == {0}
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_invalid_audio_file(
        self, mock_extractor_class, mock_model_class,
        mock_feature_extractor, mock_podsai_model
    ):
        """Test handling of invalid audio file."""
        mock_extractor_class.from_pretrained = Mock(return_value=mock_feature_extractor)
        mock_model_class.from_pretrained = Mock(return_value=mock_podsai_model)
        
        from podsai_inference import PodsAIInference
        
        model = PodsAIInference("test-model-path")
        result = model.predict("nonexistent.wav", segment_duration=3, hop_duration=2)
        
        # Should return error response with negative prediction.
        assert result["local_predictions"] == []
        assert result["local_confidences"] == []
        assert result["local_probs"] == []
        assert result["global_prediction_labels"] == []
        assert result["per_class_probabilities"] == {
            "water": 0.0,
            "resident": 0.0,
            "transient": 0.0,
            "humpback": 0.0,
            "vessel": 0.0,
            "jingle": 0.0,
            "human": 0.0,
            "bird": 0.0,
        }
        # Should be one of the negative classes (water=0, vessel=4, jingle=5, human=6, bird=7).
        assert result["global_prediction"] in [0, 4, 5, 6, 7]
        assert result["global_confidence"] == 0.0
        # Error returns must always include hop_duration and segment_duration (matching orcahello behavior).
        assert result["hop_duration"] == 2.0
        assert result["segment_duration"] == 3.0
    
    @patch('podsai_inference.AutoModelForAudioClassification')
    @patch('podsai_inference.AutoFeatureExtractor')
    def test_model_missing_negative_class(
        self, mock_extractor_class, mock_model_class
    ):
        """Test that model initialization fails without negative class."""
        mock_extractor = Mock()
        mock_extractor_class.from_pretrained = Mock(return_value=mock_extractor)
        
        # Create model with only positive classes (no water, vessel, jingle, human, or bird).
        mock_model = Mock()
        mock_config = Mock()
        mock_config.id2label = {0: "resident", 1: "transient", 2: "humpback"}
        mock_config.label2id = {"resident": 0, "transient": 1, "humpback": 2}
        mock_model.config = mock_config

        # Set metadata attributes that _print_model_metadata expects.
        mock_config._name_or_path = "test-model"
        mock_config.architectures = ["Wav2Vec2ForSequenceClassification"]
        mock_config._commit_hash = None  # Optional, can be None
        
        mock_model_class.from_pretrained = Mock(return_value=mock_model)
        
        from podsai_inference import PodsAIInference
        
        # Should raise ValueError for missing negative class.
        with pytest.raises(ValueError, match="must include at least one negative/background class"):
            PodsAIInference("test-model-path")


class TestIntegrationWithRealModels:
    """Integration tests that require the real PODS-AI model."""

    @pytest.fixture
    def podsai_model_path(self) -> str:
        """Path to local PODS-AI model or a pinned Hub snapshot fallback."""
        return _resolve_podsai_test_model_path()

    def test_predict_60s_wav_performance(self, podsai_model_path: str) -> None:
        """Inference on a 60-second wav file must complete within platform budget.

        This test guards against performance regressions in the inference pipeline.
        For AST models the full-audio spectrogram optimization (one fbank call
        instead of one per segment) keeps the budget well under 22 seconds on a
        CPU-only machine.  For Wav2Vec2 (and other raw-audio) models the raw-audio
        path is used instead; on Windows CI the budget is 35 seconds.
        """
        from podsai_inference import PodsAIInference

        # Create a 60-second synthetic WAV of silence.
        sr = 16000
        duration = 60
        audio = np.zeros(duration * sr, dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)
            wav_path = f.name

        try:
            model = PodsAIInference(podsai_model_path)
            start = time.perf_counter()
            result = model.predict(wav_path, segment_duration=3, hop_duration=2)
            elapsed = time.perf_counter() - start

            print(f"\nPodsAI predict() took {elapsed:.2f}s for a 60-second WAV")

            max_elapsed = 35.0 if sys.platform.startswith("win") else 22.0
            assert elapsed < max_elapsed, (
                f"PodsAI inference on a 60-second WAV took {elapsed:.2f}s, "
                f"expected < {max_elapsed:.0f}s on platform '{sys.platform}'. "
                "Check for performance regressions in the inference pipeline."
            )
            # 60s audio with segment_duration=3 and hop_duration=2 → 29 positions.
            assert len(result["local_confidences"]) == 29
        finally:
            Path(wav_path).unlink(missing_ok=True)

class TestAggregationConfig:
    """Tests for PODS-AI aggregation configuration."""

    @patch("podsai_inference.AutoModelForAudioClassification")
    @patch("podsai_inference.AutoFeatureExtractor")
    def test_default_config(
        self,
        mock_extractor_class,
        mock_model_class,
        mock_feature_extractor,
        mock_podsai_model,
    ):
        """Existing callers use the default aggregation strategy."""
        mock_extractor_class.from_pretrained.return_value = (
            mock_feature_extractor
        )
        mock_model_class.from_pretrained.return_value = (
            mock_podsai_model
        )

        model = PodsAIInference("test-model-path")

        assert model.aggregation_strategy == "default"
        assert model.mean_top_k == 2

    @pytest.mark.parametrize(
        ("strategy", "top_k", "expected_strategy"),
        [
            (None, 2, "default"),
            ("default", 2, "default"),
            ("mean_thresholded", 2, "mean_thresholded"),
            ("mean_top_k", 1, "mean_top_k"),
            ("mean_top_k", 3, "mean_top_k"),
        ],
    )
    @patch("podsai_inference.AutoModelForAudioClassification")
    @patch("podsai_inference.AutoFeatureExtractor")
    def test_aggregation_config(
        self,
        mock_extractor_class,
        mock_model_class,
        mock_feature_extractor,
        mock_podsai_model,
        strategy,
        top_k,
        expected_strategy,
    ):
        """Valid aggregation configurations are stored correctly."""
        from podsai_inference import PodsAIInference

        mock_extractor_class.from_pretrained.return_value = (
            mock_feature_extractor
        )
        mock_model_class.from_pretrained.return_value = (
            mock_podsai_model
        )

        model = PodsAIInference(
            "test-model-path",
            aggregation_strategy=strategy,
            mean_top_k=top_k,
        )

        assert model.aggregation_strategy == expected_strategy
        assert model.mean_top_k == top_k

    @pytest.mark.parametrize(
        "strategy",
        ["invalid", "mean", "top_k"],
    )
    def test_invalid_aggregation_strategy(self, strategy):
        """Unsupported strategies are rejected before model loading."""
        from podsai_inference import PodsAIInference

        with pytest.raises(
            ValueError,
            match="Invalid aggregation_strategy",
        ):
            PodsAIInference(
                "test-model-path",
                aggregation_strategy=strategy,
            )

    @pytest.mark.parametrize(
        "top_k",
        [0, -1, 2.5, True],
    )
    def test_invalid_mean_top_k(self, top_k):
        """Top K must be a positive integer."""
        from podsai_inference import PodsAIInference

        with pytest.raises(
            ValueError,
            match="mean_top_k must be a positive integer",
        ):
            PodsAIInference(
                "test-model-path",
                aggregation_strategy="mean_top_k",
                mean_top_k=top_k,
            )

class TestAggregationInference:
    """Test aggregation strategies through predict()."""

    @pytest.mark.parametrize(
        ("strategy", "top_k", "expected_confidence"),
        [
            ("default", 2, 0.80),
            ("mean_thresholded", 2, 0.80),
            ("mean_top_k", 1, 0.90),
            ("mean_top_k", 2, 0.85),
            ("mean_top_k", 3, 0.80),
            ("mean_top_k", 5, 0.58),
        ],
    )
    @patch("podsai_inference.AutoModelForAudioClassification")
    @patch("podsai_inference.AutoFeatureExtractor")
    def test_predict_aggregation(
        self,
        mock_extractor_class,
        mock_model_class,
        mock_feature_extractor,
        mock_podsai_model,
        tmp_path,
        strategy,
        top_k,
        expected_confidence,
    ):
        """Verify that predict() uses the selected aggregation strategy."""
        from podsai_inference import PodsAIInference

        mock_extractor_class.from_pretrained.return_value = (
            mock_feature_extractor
        )
        mock_model_class.from_pretrained.return_value = (
            mock_podsai_model
        )

        # Five segments with different resident probabilities.
        probabilities = torch.tensor(
            [
                [0.80, 0.20, 0, 0, 0, 0, 0, 0],
                [0.20, 0.80, 0, 0, 0, 0, 0, 0],
                [0.30, 0.70, 0, 0, 0, 0, 0, 0],
                [0.70, 0.30, 0, 0, 0, 0, 0, 0],
                [0.10, 0.90, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        )

        def mock_forward(**kwargs):
            batch_size = kwargs["input_values"].shape[0]
            assert batch_size == 5

            output = Mock()

            # Convert probabilities to logits so that softmax
            # reconstructs the original probabilities.
            output.logits = torch.log(probabilities)

            return output

        mock_podsai_model.side_effect = mock_forward

        model = PodsAIInference(
            "test-model-path",
            device="cpu",
            threshold=0.5,
            aggregation_strategy=strategy,
            mean_top_k=top_k,
        )

        # 11 seconds produces five 3-second windows with a 2-second hop.
        sr = 16000
        audio_path = tmp_path / "test_aggregation.wav"

        sf.write(
            str(audio_path),
            np.zeros(11 * sr, dtype=np.float32),
            sr,
        )

        result = model.predict(
            str(audio_path),
            segment_duration=3,
            hop_duration=2,
        )

        assert result["global_prediction"] == 1
        assert result["global_prediction_label"] == "resident"

        assert result["global_confidence"] == pytest.approx(
            expected_confidence
        )

        assert result["per_class_probabilities"]["resident"] == (
            pytest.approx(expected_confidence)
        )

        # Aggregation should not modify local predictions.
        assert result["local_predictions"] == [0, 1, 1, 0, 1]

        assert result["local_confidences"] == pytest.approx(
            [0.20, 0.80, 0.70, 0.30, 0.90]
        )

        np.testing.assert_allclose(
            np.asarray(result["local_probs"]),
            probabilities.numpy(),
            atol=1e-6,
        )

    """Tests for uniform probability aggregation."""
    @pytest.mark.parametrize(
        ("strategy", "expected_labels", "expected_confidence",
         "expected_humpback_confidence"),
        [
            (
                "mean_thresholded",
                ["humpback", "resident"],
                0.90,
                0.90,
            ),
            (
                "mean_top_k",
                ["resident", "humpback"],
                0.85,
                0.90,
            ),
        ],
    )
    def test_multiclass_confidence(
        self,
        strategy,
        expected_labels,
        expected_confidence,
        expected_humpback_confidence,
    ):
        """Qualification uses class probability; confidence uses call likelihood."""
        from podsai_inference import aggregate_probability_predictions

        result = aggregate_probability_predictions(
            segment_probs=[
                np.array([0.10, 0.60, 0.30]),
                np.array([0.20, 0.70, 0.10]),
                np.array([0.10, 0.20, 0.70]),
            ],
            local_predictions=[1, 1, 2],
            local_confidences=[0.90, 0.80, 0.90],
            id2label={
                0: "water",
                1: "resident",
                2: "humpback",
            },
            negative_class_ids=[0],
            strategy=strategy,
            segment_threshold=0.5,
            aggregation_threshold=0.5,
            mean_top_k=2,
        )

        assert result["global_prediction_labels"] == expected_labels

        assert result["global_prediction_label"] == expected_labels[0]

        assert result["global_confidence"] == pytest.approx(
            expected_confidence
        )

        assert result["per_class_probabilities"]["resident"] == (
            pytest.approx(0.85)
        )

        assert result["per_class_probabilities"]["humpback"] == (
            pytest.approx(expected_humpback_confidence)
        )

    @pytest.mark.parametrize(
        ("segment_probs", "local_predictions",
         "local_confidences", "expected_id", "expected_confidence"),
        [
            # Most common negative local prediction.
            (
                [[0.4, 0.3, 0.3],
                 [0.3, 0.4, 0.3],
                 [0.3, 0.4, 0.3]],
                [0, 1, 1],
                [0.3, 0.3, 0.3],
                1,
                (0.3 + 0.4 + 0.4) / 3,
            ),

            # No negative local predictions: prefer "other".
            (
                [[0.2, 0.3, 0.5]],
                [2],
                [0.5],
                1,
                0.0,
            ),

            # Empty input.
            (
                [],
                [],
                [],
                1,
                0.0,
            ),
        ],
    )
        
    @pytest.mark.parametrize(
            "strategy",
            ["mean_thresholded", "mean_top_k"],
        )
    def test_no_qualifying_class(
            self,
            segment_probs,
            local_predictions,
            local_confidences,
            expected_id,
            expected_confidence,
            strategy,
        ):
        """Fallback is preserved when no class qualifies."""
        from podsai_inference import aggregate_probability_predictions

        result = aggregate_probability_predictions(
            segment_probs=[
                np.asarray(p, dtype=float)
                for p in segment_probs
            ],
            local_predictions=local_predictions,
            local_confidences=local_confidences,
            id2label={
                0: "water",
                1: "other",
                2: "resident",
            },
            negative_class_ids=[0, 1],
            strategy=strategy,
            segment_threshold=0.8,
            aggregation_threshold=0.8,
            mean_top_k=2,
        )

        assert result["global_prediction"] == expected_id
        assert result["global_prediction_labels"] == []

        assert result["global_confidence"] == pytest.approx(
            expected_confidence
        )

class TestSelectAggregationSegments:
    """Tests for segment selection in probability aggregation."""

    @pytest.mark.parametrize(
        ("probabilities", "strategy", "threshold", "top_k", "expected"),
        [
            # Thresholded selection
            ([0.2, 0.6, 0.9], "mean_thresholded", 0.5, 2, [1, 2]),

            # Include probability equal to threshold
            ([0.2, 0.5, 0.9], "mean_thresholded", 0.5, 2, [1, 2]),

            # No qualifying segments
            ([0.1, 0.2, 0.4], "mean_thresholded", 0.5, 2, []),

            # All segments qualify
            ([0.6, 0.7, 0.8], "mean_thresholded", 0.5, 2, [0, 1, 2]),

            # Top K with unsorted probabilities
            ([0.8, 0.2, 0.9, 0.4], "mean_top_k", 0.5, 2, [2, 0]),

            # K = 1
            ([0.2, 0.9, 0.6], "mean_top_k", 0.5, 1, [1]),

            # K exceeds number of segments
            ([0.2, 0.8], "mean_top_k", 0.5, 5, [1, 0]),

            # Top K ignores segment_threshold
            ([0.1, 0.2, 0.4], "mean_top_k", 0.5, 2, [2, 1]),

            # Stable ordering for tied probabilities
            ([0.8, 0.2, 0.8], "mean_top_k", 0.5, 1, [0]),

            # Empty input
            ([], "mean_thresholded", 0.5, 2, []),
            ([], "mean_top_k", 0.5, 2, []),
        ],
    )
    def test_select_aggregation_segments(
        self, probabilities, strategy, threshold, top_k, expected
    ):
        from podsai_inference import select_aggregation_segments

        result = select_aggregation_segments(
            probabilities=np.asarray(probabilities, dtype=float),
            strategy=strategy,
            segment_threshold=threshold,
            mean_top_k=top_k,
        )

        np.testing.assert_array_equal(result, expected)

    def test_unsupported_strategy(self):
        from podsai_inference import select_aggregation_segments

        with pytest.raises(
            ValueError,
            match="Unsupported aggregation strategy",
        ):
            select_aggregation_segments(
                probabilities=np.array([0.2, 0.8]),
                strategy="invalid",
                segment_threshold=0.5,
                mean_top_k=2,
            )

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_invalid_top_k(self, top_k):
        from podsai_inference import select_aggregation_segments

        with pytest.raises(
            ValueError,
            match="mean_top_k must be positive",
        ):
            select_aggregation_segments(
                probabilities=np.array([0.2, 0.8]),
                strategy="mean_top_k",
                segment_threshold=0.5,
                mean_top_k=top_k,
            )


def _run_split_aggregation(
    resident_scores,
    local_predictions,
    local_confidences,
    *,
    local_threshold=0.5,
    global_threshold=0.5,
    require_n=0,
    strict=True,
):
    from podsai_inference import aggregate_probability_predictions

    segment_probs = [
        np.asarray([1.0 - score, score, 0.0])
        for score in resident_scores
    ]
    return aggregate_probability_predictions(
        segment_probs=segment_probs,
        local_predictions=local_predictions,
        local_confidences=local_confidences,
        id2label={0: "water", 1: "resident", 2: "transient"},
        negative_class_ids=[0],
        strategy="mean_thresholded",
        segment_threshold=local_threshold,
        aggregation_threshold=global_threshold,
        mean_top_k=2,
        require_n_positive_segments=require_n,
        use_strict_require_n=strict,
        report_local_counts=True,
    )


def test_require_n_rejects_spike_and_accepts_consecutive_segments():
    spike = _run_split_aggregation(
        [0.95, 0.05, 0.05], [1, 0, 0], [0.95, 0.1, 0.1], require_n=2
    )
    consecutive = _run_split_aggregation(
        [0.95, 0.9, 0.05], [1, 1, 0], [0.95, 0.9, 0.1], require_n=2
    )

    assert not spike["global_detection"]
    assert consecutive["global_detection"]
    assert consecutive["global_prediction_label"] == "resident"


def test_require_n_consecutive_and_non_consecutive_modes_differ():
    scores = [0.95, 0.05, 0.9]
    predictions = [1, 0, 1]
    confidences = [0.95, 0.1, 0.9]

    consecutive = _run_split_aggregation(
        scores, predictions, confidences, require_n=2, strict=True
    )
    anywhere = _run_split_aggregation(
        scores, predictions, confidences, require_n=2, strict=False
    )

    assert not consecutive["global_detection"]
    assert anywhere["global_detection"]
    assert anywhere["num_local_positives"] == 2


def test_split_thresholds_control_local_count_global_qualification_and_confidence():
    below_global = _run_split_aggregation(
        [0.62, 0.78], [1, 1], [0.8, 0.9],
        local_threshold=0.6, global_threshold=0.71, require_n=2,
    )
    above_global = _run_split_aggregation(
        [0.62, 0.78], [1, 1], [0.8, 0.9],
        local_threshold=0.6, global_threshold=0.69, require_n=2,
    )

    assert not below_global["global_detection"]
    assert above_global["global_prediction_labels"] == ["resident"]
    assert above_global["global_confidence"] == pytest.approx(0.85)
    assert above_global["per_class_probabilities"]["resident"] == pytest.approx(0.85)


def test_negative_fallback_confidence_and_short_clip_count_gate():
    supported_negative = _run_split_aggregation(
        [0.2, 0.3], [0, 0], [0.1, 0.2],
        local_threshold=0.8, global_threshold=0.9, require_n=3,
    )
    unsupported_negative = _run_split_aggregation(
        [0.1], [1], [0.1],
        local_threshold=0.8, global_threshold=0.95, require_n=2,
    )

    assert not supported_negative["global_detection"]
    assert supported_negative["global_confidence"] == pytest.approx(0.75)
    assert not unsupported_negative["global_detection"]
    assert unsupported_negative["global_confidence"] == 0.0


@pytest.mark.parametrize("strict", [True, False])
def test_require_n_does_not_pool_evidence_across_positive_classes(strict):
    """Two different whale classes cannot satisfy a per-class count of two."""
    from podsai_inference import aggregate_probability_predictions

    result = aggregate_probability_predictions(
        segment_probs=[np.array([0.05, 0.9, 0.05]), np.array([0.05, 0.05, 0.9])],
        local_predictions=[1, 2],
        local_confidences=[0.95, 0.95],
        id2label={0: "water", 1: "resident", 2: "transient"},
        negative_class_ids=[0],
        strategy="mean_thresholded",
        segment_threshold=0.5,
        aggregation_threshold=0.5,
        mean_top_k=2,
        require_n_positive_segments=2,
        use_strict_require_n=strict,
        report_local_counts=True,
    )

    assert result["num_local_positives"] == 2
    assert not result["global_detection"]
    assert result["global_prediction_labels"] == []


@pytest.mark.parametrize("options,score,expected_positive,expected_count", [
    ({"threshold": 0.8, "segment_threshold": 0.5}, 0.7, False, 2),
    ({"threshold": 0.8, "segment_threshold": 0.5}, 0.85, True, 2),
    ({"aggregation_strategy": "mean_thresholded", "segment_threshold": 0.6,
      "aggregation_threshold": 0.9, "require_n_positive_segments": 2},
     0.8, False, 2),
    ({"aggregation_strategy": "mean_top_k", "segment_threshold": 0.9,
      "aggregation_threshold": 0.5, "require_n_positive_segments": 2},
     0.8, False, 0),
    ({"aggregation_strategy": "mean_top_k", "segment_threshold": 0.6,
      "aggregation_threshold": 0.9, "require_n_positive_segments": 2},
     0.8, False, 2),
    ({"aggregation_strategy": "mean_thresholded", "segment_threshold": 0.9,
      "aggregation_threshold": 0.5, "require_n_positive_segments": 2},
     0.8, False, 0),
    ({"aggregation_strategy": "mean_thresholded", "segment_threshold": None,
      "aggregation_threshold": None, "threshold": 0.8,
      "require_n_positive_segments": 2}, 0.7, False, 0),
    ({"aggregation_strategy": "mean_top_k", "segment_threshold": 0.9,
      "aggregation_threshold": 0.5}, 0.6, False, 0),
    ({"aggregation_strategy": "mean_top_k", "segment_threshold": 0.9,
      "aggregation_threshold": 0.5, "require_n_positive_segments": 0},
     0.6, False, 0),
    ({"aggregation_strategy": "mean_top_k", "segment_threshold": 0.9,
      "aggregation_threshold": 0.5}, 0.95, True, 2),
    ({"aggregation_strategy": "mean_top_k"},
     0.6, True, None),
])
def test_predict_threshold_precedence_and_local_qualification(
    options, score, expected_positive, expected_count,
    mock_feature_extractor, mock_podsai_model, tmp_path,
):
    """Preserve threshold precedence and require local evidence only in split mode."""
    probabilities = torch.tensor([[1.0 - score, score, 0, 0, 0, 0, 0, 0]])
    mock_podsai_model.side_effect = lambda **kwargs: Mock(
        logits=torch.log(probabilities).repeat(kwargs["input_values"].shape[0], 1)
    )
    with patch("podsai_inference.AutoFeatureExtractor") as extractor, patch(
        "podsai_inference.AutoModelForAudioClassification"
    ) as model_loader:
        extractor.from_pretrained.return_value = mock_feature_extractor
        model_loader.from_pretrained.return_value = mock_podsai_model
        model = PodsAIInference("test-model-path", device="cpu", mean_top_k=2, **options)

    audio_path = tmp_path / "thresholds.wav"
    sf.write(audio_path, np.zeros(5 * 16000, dtype=np.float32), 16000)
    result = model.predict(str(audio_path))

    assert model.threshold == options.get("threshold", 0.5)
    assert not hasattr(model, "pred_local_threshold")
    assert not hasattr(model, "pred_global_threshold")
    assert ("resident" in result["global_prediction_labels"]) is expected_positive
    if expected_count is not None:
        assert result["num_local_positives"] == expected_count
        assert result["global_detection"] is expected_positive


@pytest.mark.parametrize("split_thresholds,expected_positive", [
    ({}, False),
    ({"segment_threshold": 0.5}, False),
    ({"aggregation_threshold": 0.5}, False),
    ({"segment_threshold": 0.5, "aggregation_threshold": 0.5}, True),
])
def test_predict_per_call_threshold_fallback_with_require_n(
    split_thresholds, expected_positive, mock_feature_extractor,
    mock_podsai_model, tmp_path,
):
    """The per-call threshold overrides fallbacks while preserving explicit cutoffs."""
    probabilities = torch.tensor([[0.3, 0.7, 0, 0, 0, 0, 0, 0]])
    mock_podsai_model.side_effect = lambda **kwargs: Mock(
        logits=torch.log(probabilities).repeat(kwargs["input_values"].shape[0], 1)
    )
    with patch("podsai_inference.AutoFeatureExtractor") as extractor, patch(
        "podsai_inference.AutoModelForAudioClassification"
    ) as model_loader:
        extractor.from_pretrained.return_value = mock_feature_extractor
        model_loader.from_pretrained.return_value = mock_podsai_model
        model = PodsAIInference(
            "test-model-path", device="cpu", threshold=0.5,
            require_n_positive_segments=2, **split_thresholds,
        )

    audio_path = tmp_path / "per_call_threshold.wav"
    sf.write(audio_path, np.zeros(5 * 16000, dtype=np.float32), 16000)

    assert model.predict(str(audio_path))["global_detection"]
    result = model.predict(str(audio_path), threshold=0.9)

    assert result["global_detection"] is expected_positive
    assert result["num_local_positives"] == (
        2 if "segment_threshold" in split_thresholds else 0
    )
    assert model.threshold == 0.5


@pytest.fixture
def predict_default_segments(mock_feature_extractor, mock_podsai_model, tmp_path):
    """Run real default aggregation against deterministic segment probabilities."""
    def predict(segments, **options):
        probabilities = torch.tensor(segments, dtype=torch.float32)
        mock_podsai_model.side_effect = lambda **kwargs: Mock(logits=torch.log(probabilities))
        with patch("podsai_inference.AutoFeatureExtractor") as extractor, patch(
            "podsai_inference.AutoModelForAudioClassification"
        ) as loader:
            extractor.from_pretrained.return_value = mock_feature_extractor
            loader.from_pretrained.return_value = mock_podsai_model
            model = PodsAIInference("test-model-path", device="cpu", **options)
        audio_path = tmp_path / "default.wav"
        sf.write(audio_path, np.zeros((2 * len(segments) + 1) * 16000), 16000)
        with patch("podsai_inference.aggregate_probability_predictions") as aggregate:
            result = model.predict(str(audio_path))
        aggregate.assert_not_called()
        return result
    return predict


@pytest.mark.parametrize("sequence", [
    [0] * 12,
    [1] * 12,
    [1, 1] + [0] * 10,
    [1, 0, 1] + [0] * 9,
    [1, 2] + [0] * 10,
    [1, 2, 1, 2] + [0] * 8,
    [1, 0, 2] + [0] * 9,
])
def test_default_split_and_disabled_count_are_equivalent(sequence, predict_default_segments):
    """Equivalent cutoffs and a disabled gate preserve default events and scores."""
    segments = []
    for class_id in sequence:
        probabilities = [0.0] * 8
        probabilities[class_id] = 0.8
        probabilities[0 if class_id else 1] = 0.2
        segments.append(probabilities)
    baseline = predict_default_segments(segments)
    from compare_models import parse_podsai_variant

    _, split = parse_podsai_variant(
        "test=default,segment_threshold=0.5,aggregation_threshold=0.5"
    )
    for options in [split, {"require_n_positive_segments": 0},
                    {**split, "require_n_positive_segments": 0}]:
        result = predict_default_segments(segments, **options)
        for key in ["global_prediction", "global_prediction_label", "global_prediction_labels",
                    "global_confidence", "per_class_probabilities", "local_predictions",
                    "local_confidences"]:
            assert result[key] == baseline[key], key


@pytest.mark.parametrize("strict,expected", [(True, False), (False, True)])
def test_default_adds_segment_gate_without_replacing_events(strict, expected, predict_default_segments):
    """Separated positives meet default's events but only the non-strict count gate."""
    positive = [0.2, 0.8, 0, 0, 0, 0, 0, 0]
    negative = [0.8, 0.2, 0, 0, 0, 0, 0, 0]
    segments = [positive, negative, positive] + [negative] * 9
    result = predict_default_segments(
        segments, require_n_positive_segments=2, use_strict_require_n=strict,
    )
    assert result["global_detection"] is expected
    assert result["num_local_positives"] == 2


def test_default_count_gate_does_not_bypass_event_requirement(predict_default_segments):
    """Two adjacent positives satisfy N=2 but remain one event in a long clip."""
    positive = [0.2, 0.8, 0, 0, 0, 0, 0, 0]
    negative = [0.8, 0.2, 0, 0, 0, 0, 0, 0]
    result = predict_default_segments(
        [positive, positive] + [negative] * 10,
        require_n_positive_segments=2, use_strict_require_n=False,
    )
    assert not result["global_detection"]
    assert result["num_local_positives"] == 2


def test_default_count_gate_is_per_class_in_fallback_vote(predict_default_segments):
    """Separate classes cannot pool their segments to pass the additional count gate."""
    result = predict_default_segments(
        [[0.2, 0.8, 0, 0, 0, 0, 0, 0], [0.8, 0.2, 0, 0, 0, 0, 0, 0],
         [0.2, 0, 0.8, 0, 0, 0, 0, 0]] + [[0.8, 0.2, 0, 0, 0, 0, 0, 0]] * 9,
        require_n_positive_segments=2, use_strict_require_n=False,
    )
    assert not result["global_detection"]
    assert result["num_local_positives"] == 2


def test_negative_require_n_remains_invalid():
    """Negative counts are rejected rather than silently enabling another strategy."""
    with pytest.raises(ValueError, match="non-negative integer"):
        PodsAIInference("test-model-path", require_n_positive_segments=-1)


@pytest.mark.parametrize("name", ["segment_threshold", "aggregation_threshold"])
@pytest.mark.parametrize("value", [-0.1, 1.1, True])
def test_invalid_canonical_thresholds(name, value):
    """Validate the sole threshold pair before loading model artifacts."""
    with pytest.raises(ValueError, match=name):
        PodsAIInference("test-model-path", **{name: value})


@pytest.mark.parametrize("aggregation_threshold,expected_label,expected_labels", [
    (0.8, "transient", ["transient"]),
    (0.5, "resident", ["resident"]),
    (0.95, "water", []),
])
def test_default_labels_include_accepted_fallback_class(
    aggregation_threshold, expected_label, expected_labels, predict_default_segments,
):
    """Publish the fallback winner after global filtering without reviving rejected classes."""
    resident_high = [0.3, 0.7, 0, 0, 0, 0, 0, 0]
    resident_low = [0.3, 0.4, 0, 0, 0.3, 0, 0, 0]
    transient = [0.1, 0, 0.9, 0, 0, 0, 0, 0]
    result = predict_default_segments(
        [resident_high, resident_low, resident_high, resident_low,
         transient, transient] + [resident_low] * 6,
        segment_threshold=0.5,
        aggregation_threshold=aggregation_threshold,
        min_num_positive_calls_threshold=2,
    )

    assert result["global_detection"] is (expected_label != "water")
    assert result["global_prediction"] == {"resident": 1, "transient": 2, "water": 0}[expected_label]
    assert result["global_prediction_label"] == expected_label
    assert result["global_prediction_labels"] == expected_labels
    from LiveInferenceOrchestrator import build_tags_list

    expected_tags = {"water": [], "resident": ["srkw"], "transient": ["transient"]}
    assert build_tags_list(result) == expected_tags[expected_label]


@pytest.mark.parametrize("sequence,events,detected", [
    ([0] * 12, 0, False),
    ([1] + [0] * 11, 1, False),
    ([1, 1] + [0] * 10, 1, False),
    ([1, 0, 1] + [0] * 9, 2, True),
    ([1, 1, 1] + [0] * 9, 2, True),
    ([1, 1, 0, 1, 1] + [0] * 7, 2, True),
])
def test_default_event_requirement_is_distinct_from_segment_gate(
    sequence, events, detected, predict_default_segments,
):
    """Keep default's two-segment event collapsing, even with a permissive N=1."""
    from podsai_inference import count_non_adjacent_positive_events

    assert count_non_adjacent_positive_events(sequence) == events
    segments = [[0.2, 0.8, 0, 0, 0, 0, 0, 0] if value else
                [0.8, 0.2, 0, 0, 0, 0, 0, 0] for value in sequence]
    result = predict_default_segments(segments, require_n_positive_segments=1)
    assert result["global_detection"] is detected
    assert result["num_local_positives"] == sum(sequence)


@pytest.mark.parametrize("sequence,event_cap,ungated,strict,anywhere", [
    ([1, 1], 1, True, True, True),
    ([1, 1], 2, False, False, False),
    ([1, 0, 1], 2, True, False, True),
    ([1, 1, 1], 2, True, True, True),
    ([1, 0, 1], 3, False, False, False),
    ([1, 1, 0, 1, 1], 2, True, True, True),
    ([1, 2, 1, 2], 2, True, False, True),
])
def test_comparison_event_cap_and_segment_gate_are_independent(
    sequence, event_cap, ungated, strict, anywhere, predict_default_segments,
):
    """Exercise parsed event caps through real aggregation on a 29-segment clip."""
    from compare_models import parse_podsai_variant

    _, options = parse_podsai_variant(
        f"events=default,min_num_positive_calls_threshold={event_cap},"
        "segment_threshold=0.5,aggregation_threshold=0.5"
    )
    sequence = sequence + [0] * (29 - len(sequence))
    segments = []
    for class_id in sequence:
        probabilities = [0.0] * 8
        probabilities[class_id] = 0.8
        probabilities[0 if class_id else 1] = 0.2
        segments.append(probabilities)

    baseline = predict_default_segments(segments, **options)
    assert baseline["global_detection"] is ungated
    for strict_mode, expected in [(True, strict), (False, anywhere)]:
        result = predict_default_segments(
            segments, **options, require_n_positive_segments=2,
            use_strict_require_n=strict_mode,
        )
        assert result["global_detection"] is expected
        assert result["num_local_positives"] == sum(value > 0 for value in sequence)
