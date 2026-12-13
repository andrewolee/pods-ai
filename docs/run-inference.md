# run_inference.py

Run model inference on a wav file and display the global prediction, confidence score,
and per-class probabilities.

For PODS-AI models:

- For a whale-class winner, `global_confidence` is the average whale-call likelihood across windows predicted as that class.
- For a negative/background winner, `global_confidence` is the average model probability for that class across all windows.
- `per_class_probabilities`: A mapping of class labels to average confidence scores. For PODS-AI, 
  the averaging behavior depends on the aggregation strategy:
  - `default`: Averages whale-call likelihood over windows locally predicted as each class.
  - `mean_thresholded`: Averages whale-call likelihood over windows whose raw probability for the corresponding class meets the segment threshold.
  - `mean_top_k`: Averages whale-call likelihood over the windows with the highest raw probabilities for the corresponding class, up to `mean_top_k` windows.

- Whale-likelihood values are diagnostic statistics and should not be interpreted
as class probabilities.

```
usage: python run_inference.py [wav_file]
       [--node-name NODE_NAME]
       [--end-timestamp-str YYYY_MM_DD_HH_MM_SS_PST | --start-timestamp-utc YYYY-MM-DDTHH:MM:SSZ]
       [--set {training,testing}]
       [--model {podsai,orcahello}] [--type {ast,wav2vec2}] [--model-path PATH]
       [--segment-threshold FLOAT] [--aggregation-threshold FLOAT]
       [--require-n-positive-segments N]
       [--use-strict-require-n | --no-use-strict-require-n]
```

| Argument | Description |
|---|---|
| `wav_file` | Path to the wav file to score |
| `--node-name` | Hydrophone feed node name (for download mode) |
| `--end-timestamp-str` | PST **end** timestamp used with `--node-name` (format: `YYYY_MM_DD_HH_MM_SS_PST`) |
| `--start-timestamp-utc` | UTC **start** timestamp used with `--node-name` (format: `YYYY-MM-DDTHH:MM:SSZ`) |
| `--set` | With `--node-name`: `training` downloads a 3-second clip, `testing` (default) downloads a 60-second clip. Ignored when `wav_file` is given |
| `--model` | Model type: `podsai` (default) or `orcahello` |
| `--type` | PODS-AI model variant used with `--model podsai`: `ast` (default) or `wav2vec2` (older model variant). These map to the currently pinned revisions in `src/run_inference.py` |
| `--model-path` | Path to model directory, HuggingFace Hub model ID, or PODS-AI ONNX file. Defaults to `orcasound/orcahello-srkw-detector-v1` for `orcahello`; defaults to `davethaler/whale-call-detector` for `podsai` |
| `--segment-threshold` | Optional PODS-AI local segment qualification threshold. Defaults to the model's `threshold` value |
| `--aggregation-threshold` | Optional PODS-AI threshold for positive clip qualification. Defaults to the model's `threshold` value |
| `--require-n-positive-segments` | Additional per-class segment count gate; 0 disables it |
| `--use-strict-require-n` / `--no-use-strict-require-n` | Require N consecutive qualifying segments or count N anywhere in the clip. Strict mode is the default when the count is enabled |

When using `--node-name`, provide exactly one timestamp argument:
`--end-timestamp-str` or `--start-timestamp-utc`.

## ONNX inference

ONNX inference is supported for PODS-AI models. Install the optional dependencies
from the repository root:

```bash
pip install -r requirements-onnx.txt
```

Then pass a PODS-AI-compatible ONNX file to `--model-path`:

```bash
cd src
python run_inference.py sample.wav --model podsai --model-path ../podsai.onnx
```

**Example — PODS-AI model**

```bash
cd src
python run_inference.py sample.wav --model podsai
```

Output:
```
Model type: podsai
Global prediction: resident (confidence: 0.7000)
Prediction time: 1.23s

Average whale likelihood by predicted class:
  humpback: 0.0000
  human: 0.0000
  jingle: 0.0500
  resident: 0.7000
  transient: 0.0000
  vessel: 0.0800
  water: 0.0600
```

For multi-class PODS-AI inference, `global_prediction_labels` also reports every
class that independently meets the evidence threshold. The legacy
`global_prediction_label` remains the primary label for compatibility.

Split thresholds and require-N are independent of the aggregation strategy.
`default` retains its event-count requirement, class ordering, and confidence
statistics, including when these options are supplied. It uses
`segment_threshold` for local qualification and `aggregation_threshold` for
positive clip qualification; each omitted cutoff falls back to the resolved
per-call `threshold`. These are the only stage-specific threshold parameters on
the model and Python API, with CLI flags `--segment-threshold` and
`--aggregation-threshold`.

`require_n_positive_segments` adds a per-positive-class count gate when N > 0;
`None` or `0` disables it and negative values are rejected. It never replaces
`default`'s scaled minimum event requirement, whose cap is
`min_num_positive_calls_threshold`. See the [event/segment examples](LiveInferenceOrchestrator.md#example-configuration).
`--no-use-strict-require-n` counts qualifying segments anywhere in the clip;
strict mode requires a consecutive run. Split mode requires local evidence even
with N omitted or zero. Without a stricter cutoff or count gate, `default`,
`default` with split thresholds of 0.5, and `default` with N=0 produce identical
predictions and confidence scores when `threshold=0.5`. These options are not
currently supported with ONNX models.

The standalone boolean flags follow argparse's positive/negative flag convention.
For comparison variants, the same setting is an embedded key/value option:
`--no-use-strict-require-n` is equivalent to
`--podsai-variant "anywhere=default,require_n_positive_segments=2,use_strict_require_n=false"`
when both commands use N=2. The positive flag corresponds to `true`; omitting
the setting keeps strict mode enabled when N > 0. YAML uses boolean `false` or
`true`, rather than the strings `"false"` or `"true"`.

## Compatibility / Migration

- Use `global_prediction_labels` for new consumers; it is an ordered list and may
  contain multiple classes.
- `global_prediction_label` is retained for single-label compatibility and selects
  the first class in the priority order: whale classes, then bird/jingle, then
  background classes. Within each group, labels are ordered by event count, then
  average whale-call likelihood, then label name.
- Empty or error responses always return `global_prediction_labels: []`, which
  clients should interpret as no classes.

**Example — OrcaHello SRKW Detector**

Uses the [`orcasound/orcahello-srkw-detector-v1`](https://huggingface.co/orcasound/orcahello-srkw-detector-v1)
model from HuggingFace Hub. This is a binary SRKW (Southern Resident Killer Whale) detector
based on the OrcaHello inference pipeline (ResNet50 + mel spectrograms).

The model implementation is loaded from the `orcasound/orcahello` submodule. Initialize it first:

```bash
git submodule update --init external/orcahello
```

Then run inference:

```bash
cd src
python run_inference.py sample.wav --model orcahello
```

Output:
```
Model type: orcahello
Global prediction: resident (confidence: 0.8000)
Prediction time: 0.92s

Per-class probabilities:
  other: 0.2000
  resident: 0.8000
```

You can compare results between models by running each on the
same file and comparing the output.
