#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""
Model inference module for scoring audio samples.

This module provides a simple interface for running model inference on audio files
to score segments using a sliding window approach. It can be extended to support
different model types.

For production use, this can be integrated with orcahello's
LiveInferenceOrchestrator.py which uses OrcaHelloSRKWDetectorV1 to download and score
audio from specific time ranges. See:
https://github.com/orcasound/orcahello/blob/main/InferenceSystem/src/LiveInferenceOrchestrator.py
https://github.com/orcasound/orcahello/blob/main/InferenceSystem/src/model/inference.py

"""

import os
import tempfile
import wave
from pydub import AudioSegment
from pathlib import Path
import torchaudio

from typing import Dict, Optional
import warnings


# Monkey-patch torchaudio.load to avoid torchcodec dependency
# torchaudio 2.9.0+ defaults to torchcodec backend which requires additional installation
# This patch uses soundfile directly which is already installed
_original_torchaudio_load = torchaudio.load

def _patched_torchaudio_load(filepath, *args, **kwargs):
    """Wrapper for torchaudio.load that uses soundfile directly instead of torchcodec"""
    import soundfile as sf
    import torch as t

    # Load audio using soundfile.
    data, samplerate = sf.read(str(filepath), dtype='float32')

    # Convert to torch tensor and ensure shape is (channels, samples).
    waveform = t.from_numpy(data.T if data.ndim > 1 else data.reshape(1, -1))

    return waveform, samplerate

torchaudio.load = _patched_torchaudio_load


# Monkey-patch torchaudio.save to avoid torchcodec dependency.
# torchaudio 2.9.0+ defaults to torchcodec backend which requires additional installation.
# This patch uses soundfile directly which is already installed.
_original_torchaudio_save = torchaudio.save

def _patched_torchaudio_save(filepath, src, sample_rate, *args, **kwargs):
    """Wrapper for torchaudio.save that uses soundfile directly instead of torchcodec"""
    import soundfile as sf

    # Convert torch tensor to numpy array.
    # src is expected to be (channels, samples), soundfile expects (samples, channels).
    audio_data = src.numpy().T if src.ndim > 1 else src.numpy().reshape(-1, 1)

    # Save audio using soundfile.
    sf.write(str(filepath), audio_data, sample_rate)

torchaudio.save = _patched_torchaudio_save


def get_wave_file(wav_file):
    '''
    Function to load a wav file
    '''
    return AudioSegment.from_wav(wav_file)


def export_wave_file(audio, begin, end, dest):
    '''
    Function to extract a smaller wav file based start and end duration information
    '''
    sub_audio = audio[begin * 1000:end * 1000]
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Write PCM directly with the standard library, then publish atomically.
    # This avoids pydub's Python 3.14 WAV path-export incompatibility and keeps
    # downstream readers from observing a partial file.
    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.", suffix=".tmp", dir=dest_path.parent
    )
    os.close(temp_fd)
    try:
        with wave.open(temp_name, "wb") as output_file:
            output_file.setnchannels(sub_audio.channels)
            output_file.setsampwidth(sub_audio.sample_width)
            output_file.setframerate(sub_audio.frame_rate)
            output_file.writeframes(sub_audio.raw_data)
        os.replace(temp_name, dest_path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def extract_segments(audioPath, sampleDict, destnPath, suffix):
    '''
    Function to extract segments given an audio path folder and proposal segments
    '''
    # Use Path objects to avoid string concatenation.
    audio_dir = Path(audioPath)
    dest_dir = Path(destnPath)
    for wav_file in sampleDict.keys():
        audio_file = get_wave_file(audio_dir / wav_file)
        for begin_time, end_time in sampleDict[wav_file]:
            output_file_name = wav_file.lower().replace(
                '.wav', '') + '_' + str(begin_time) + '_' + str(
                    end_time) + suffix + '.wav'
            output_file_path = dest_dir / output_file_name
            export_wave_file(audio_file, begin_time,
                             end_time, str(output_file_path))


class ModelInference:
    """
    Base class for model inference.

    This class provides an interface for scoring audio files using a sliding window
    approach. Subclasses should implement the actual model loading and inference logic.

    The inference uses overlapping segments (typically 3-second windows) to generate
    confidence scores. Implementations may use different hop sizes.

    Implementations are free to choose their own hop size.

    Supports both binary classification (whale vs other) and multi-class classification
    (species identification).
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the model inference.

        Args:
            model_path: Optional path to the model file or directory.
        """
        self.model_path = model_path
        self.model = None

    def predict(self, wav_file_path: str) -> Dict:
        """
        Run inference on a wav file and return predictions.

        Uses a sliding window approach (typically 3-second segments) to generate predictions.
        The hop size between windows is implementation-specific.

        Args:
            wav_file_path: Path to the wav file to score.

        Returns:
            Dictionary containing:
                - local_predictions: List of predictions for each hop position.
                                    For binary models: 0 or 1 (0=other, 1=resident (SRKW))
                                    For multi-class models: class ID (e.g., 0-6)
                - local_confidences: List of confidence scores (0.0-1.0) for each hop position.
                                    For binary models: confidence that resident call is present
                                    For multi-class models: whale-call likelihood (1 - P(negative classes))
                                    Used by timestamp correction to locate whale calls.
                                    Note: The number of entries depends on hop_duration.
                - global_prediction: Overall prediction for the entire audio.
                                    For binary models: 0 or 1
                                    For multi-class models: class ID
                - global_prediction_label: (Optional) Human-readable label for global prediction.
                                          Only provided by multi-class models.
                - global_prediction_labels: (Optional) Ordered labels for all
                                           classes that independently meet the global
                                           evidence threshold. Older callers can use
                                           global_prediction_label as the primary label.
                - global_confidence: Overall confidence score (0.0-1.0) for the entire audio.
                                    Typically mean of positive local confidences (0.0-1.0).
                - hop_duration: Actual hop duration in seconds used by the model.
                               This eliminates the need for timestamp correction to infer hop size.
                - segment_duration: Actual segment duration in seconds used by the model.
        """
        raise NotImplementedError("Subclasses must implement predict()")


class DummyModelInference(ModelInference):
    """
    Dummy model inference for testing purposes.

    This implementation returns mock predictions without actually running a model.
    It's useful for testing the timestamp correction logic.
    """

    def __init__(self, model_path: Optional[str] = None):
        """Initialize dummy model."""
        super().__init__(model_path)
        warnings.warn(
            "Using DummyModelInference which returns mock predictions. "
            "For production use, integrate a real model.",
            UserWarning
        )

    def predict(self, wav_file_path: str) -> Dict:
        """
        Generate predictions for testing.

        Returns mock predictions where the middle of the audio has the highest score (0.0-1.0)
        and a global_confidence (0.0-1.0).
        """
        import librosa

        # Load audio to determine duration.
        y, sr = librosa.load(wav_file_path, sr=None)
        duration = len(y) / sr

        # Number of per-second positions.
        num_segments = int(duration)

        if num_segments == 0:
            num_segments = 1

        # Generate mock predictions: highest score in the middle.
        local_predictions = []
        local_confidences = []

        middle_idx = num_segments // 2
        for i in range(num_segments):
            # Create a score that peaks in the middle.
            distance_from_middle = abs(i - middle_idx)
            confidence = max(0.3, 0.9 - (distance_from_middle * 0.1))
            prediction = 1 if confidence > 0.6 else 0

            local_predictions.append(prediction)
            local_confidences.append(round(confidence, 3))

        # Calculate global prediction.
        num_positive = sum(local_predictions)
        global_prediction = 1 if num_positive >= 3 else 0

        # Calculate global confidence.
        if num_positive > 0:
            positive_confidences = [c for p, c in zip(local_predictions, local_confidences) if p == 1]
            global_confidence = sum(positive_confidences) / len(positive_confidences)
        else:
            global_confidence = 0.0

        return {
            "local_predictions": local_predictions,
            "local_confidences": local_confidences,
            "global_prediction": global_prediction,
            "global_confidence": global_confidence
        }


def get_model_inference(model_path: Optional[str] = None, model_type: str = "podsai",
                        **kwargs) -> ModelInference:
    """Create a model inference instance for PODS-AI, OrcaHello, or tests."""
    if model_type == "dummy":
        return DummyModelInference(model_path)
    elif model_type == "podsai":
        # PODS-AI models require explicit model path (no fallback to base model).
        # The base model lacks id2label/label2id config required by PodsAIInference.
        if model_path is None:
            raise ValueError(
                "model_path is required for podsai model type. "
                "Provide a path to a fine-tuned model directory or HuggingFace Hub model ID. "
                "Train a model first using train_podsai_model.py or specify a Hub model."
            )

        # Lazy import to avoid circular dependency.
        # If the provided model_path is an ONNX file, use the ONNX Runtime wrapper.
        if isinstance(model_path, str) and model_path.lower().endswith('.onnx'):
            aggregation_options = (
                    "aggregation_strategy",
                    "mean_top_k",
                    "segment_threshold",
                    "aggregation_threshold",
                    "require_n_positive_segments",
                    "use_strict_require_n",
            )
            unsupported_options = {
                key for key in aggregation_options
                if kwargs.get(key) is not None
            }
            if unsupported_options:
                names = ", ".join(sorted(unsupported_options))
                raise ValueError(
                    f"ONNX inference does not currently support these options: {names}."
                )
            for key in aggregation_options:
                kwargs.pop(key, None)
            from podsai_onnx_inference import get_podsai_onnx_inference
            feature_extractor = kwargs.pop('feature_extractor', None)
            return get_podsai_onnx_inference(
                model_path,
                feature_extractor=feature_extractor,
                **kwargs,
            )

        from podsai_inference import get_podsai_inference

        return get_podsai_inference(model_path, **kwargs)
    elif model_type == "orcahello":
        # OrcaHello SRKW detector using new inference pipeline.
        # Defaults to orcasound/orcahello-srkw-detector-v1 on HuggingFace Hub.
        from orcahello_inference import get_orcahello_srkw_inference

        if model_path is None:
            from orcahello_inference import OrcaHelloSRKWInference
            model_path = OrcaHelloSRKWInference.DEFAULT_MODEL_PATH

        # Filter kwargs to only include parameters supported by OrcaHelloSRKWInference.
        orcahello_kwargs = {
            key: value for key, value in kwargs.items()
            if key in ("config", "model_revision")
        }
        return get_orcahello_srkw_inference(model_path, **orcahello_kwargs)

    raise ValueError(
        f"Unknown model type: {model_type}. "
        "Supported types: 'dummy' (for testing), 'podsai' (for PODS-AI audio-classification models), "
        "and 'orcahello' (for OrcaHello SRKW detector)."
    )
