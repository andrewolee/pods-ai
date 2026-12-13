# `compare_models.py`

## Scope

`compare_models.py` evaluates model predictions for WAV files below
`output/testing-wav`. Each immediate subdirectory is treated as the expected
category. The command reports accuracy, macro F1 for whale classes,
per-class false-positive and false-negative rates, prediction time, and a
primary-label confusion matrix.

The command performs end-to-end inference on 60-second WAV files. Its results
are not the trainer's held-out split metrics.

## Command syntax

```text
python src/compare_models.py [options]
```

| Option | Description |
| --- | --- |
| `--wav-dir PATH` | Root directory of category subdirectories. Default: `output/testing-wav`. |
| `--dataset-metadata JSON_PATH` | Optional JSON sidecar containing `git_tag`. The default test set looks for `output/csv/testing_60s_samples.metadata.json` under the source repository; custom WAV directories look for `dataset.metadata.json` inside the WAV directory. Relative explicit paths are resolved from the current working directory. |
| `--models MODEL_LIST` | Comma-separated built-in names. Include `custom` to evaluate the custom PODS-AI model. Default: `orcahello,oldpodsai,podsai`. |
| `--custom-model-path PATH_OR_HF_ID` | Local custom model file/directory, PODS-AI-compatible ONNX file, or Hugging Face repository ID. Required when `custom` is in `--models`; supplying it without `custom` adds `custom` automatically. |
| `--custom-model-revision REVISION` | Optional revision for a custom Hugging Face model. Ignored for local paths. |
| `--orcahello-model-path PATH_OR_HF_ID` | OrcaHello model path, PODS-AI-compatible ONNX file, or Hub ID. Default: `orcasound/orcahello-srkw-detector-v1`. |
| `--orcahello-model-revision REVISION` | Optional Hugging Face revision for OrcaHello. Used only when `--orcahello-model-path` is a Hub ID. |
| `--podsai-model-path PATH_OR_HF_ID` | PODS-AI model path, ONNX file, or Hub ID for `oldpodsai` and `podsai`. Default: `davethaler/whale-call-detector`. |
| `--podsai-model-revision REVISION` | Revision for the built-in `podsai` model. |
| `--max-samples N` | Evaluate at most `N` WAV files. `N` must be positive. |
| `--category NAME` | Evaluate only the named category. |
| `--orcahello-variant` | Optional configuration to compare orcahello model with different aggregation strategies. |
| `--podsai-variant` | Optional PODS-AI aggregation/split-threshold configuration. Repeat to compare variants. |

Built-in model names map to these inference backends:

| Name | Backend | Revision behavior |
| --- | --- | --- |
| `orcahello` | OrcaHello | `--orcahello-model-revision` |
| `oldpodsai` | PODS-AI | Pinned previous revision |
| `podsai` | PODS-AI | `--podsai-model-revision` |

Unknown names cause an error before model loading. The WAV directory must
exist and contain at least one category WAV file. Supported background
categories include `other`, `abiotic`, `water`, `vessel`, `jingle`, `human`,
`bird`, and `hum`.

Each run prints `dataset_version` in its log and comparison summary. The
version source is unambiguous: a present JSON sidecar must contain a valid
`git_tag`, otherwise an exact `TestingDataset.vMAJOR.MINOR.PATCH` tag on the
checked-out repository `HEAD` is used when the WAV directory is the repository
test set. If neither source exists, the result is `unversioned` with no tag.
CSV manifests are sample lists only and never declare dataset versions.

Use the exact `TestingDataset.vMAJOR.MINOR.PATCH` tag form. The sidecar tag
automatically exposes the corresponding `vMAJOR.MINOR.PATCH` value as
`dataset_version`. The sidecar contains only the `git_tag` field.

Example sidecar:

```json
{
  "git_tag": "TestingDataset.v1.0.0"
}
```

## Custom model specification

The `custom` model name selects the PODS-AI backend. Its value is supplied by
`--custom-model-path`; the option accepts one local model path, a compatible
`.onnx` file, or one Hugging Face repository ID. A command that lists `custom`
without a path is rejected. A path supplied without `custom` adds `custom` to
the model list. Inline values such as `custom:./models/my-detector` are not
supported.

For ONNX inference, install the optional dependencies from
`requirements-onnx.txt`. For example, to compare the standard PODS-AI model
against an ONNX model:

```text
python src/compare_models.py --models podsai,custom --custom-model-path podsai.onnx
```

Custom models are PODS-AI-compatible multi-class models. They use the same
category-membership evaluation as `oldpodsai` and `podsai`,
including the confusion matrix, F1, and FP/FN calculations.

### PODS-AI variants

Use `default`, `NAME=mean_thresholded`, or `NAME=mean_top_k:TOP_K` for the
existing aggregation variants. Append comma-separated options to compare split
thresholds and segment counting:

```text
NAME=STRATEGY[:TOP_K],segment_threshold=FLOAT,aggregation_threshold=FLOAT,min_num_positive_calls_threshold=COUNT,require_n_positive_segments=N,use_strict_require_n=true|false
```

For example, compare the existing aggregation paths with consecutive and
non-consecutive two-segment gates:

```bash
python src/compare_models.py --models podsai \
    --podsai-variant default \
    --podsai-variant "events3=default,min_num_positive_calls_threshold=3" \
    --podsai-variant thresholded=mean_thresholded \
    --podsai-variant top3=mean_top_k:3 \
    --podsai-variant "consecutive=default,segment_threshold=0.6,aggregation_threshold=0.5,require_n_positive_segments=2,use_strict_require_n=true" \
    --podsai-variant "anywhere=default,segment_threshold=0.6,aggregation_threshold=0.5,require_n_positive_segments=2,use_strict_require_n=false"
```

`segment_threshold` and `aggregation_threshold` must be in `[0, 1]`; N must
be a non-negative integer. N=0 disables the additional segment-count gate;
negative values are rejected. Strict mode requires N consecutive qualifying
local segments for each positive class; non-strict mode counts them anywhere
in the clip. These options do not switch aggregation strategies: `default`
keeps its scaled event requirement and confidence statistics. For example,
`test=default,segment_threshold=0.5,aggregation_threshold=0.5` is equivalent
to `default` at `threshold=0.5`, as is `disabled=default,require_n_positive_segments=0`.
Variant options use only `segment_threshold` and `aggregation_threshold`;
the duplicate `pred_*` variant names are not accepted. Omitted or `None` model
thresholds fall back to the resolved per-call `threshold` (normally 0.5).
PODS-AI variants are not currently supported for ONNX model paths.

The colon in `mean_top_k:3` selects K; commas separate named options. Quote the
entire variant in PowerShell, CMD, or Bash. `--models podsai,orcahello` remains
a separate model list; repeat a model's variant option for multiple configurations.

`use_strict_require_n=false` inside a variant is equivalent to the standalone
`run_inference.py --no-use-strict-require-n` flag; `true` corresponds to
`--use-strict-require-n`. Both set the same Python boolean. YAML configs use
`use_strict_require_n: false` or `true`.

For `default`, `min_num_positive_calls_threshold` (a positive integer, default 2)
caps the scaled minimum event requirement: `min(max(1, ceil(segment_count/10)), configured_cap)`. A
positive run of length L contributes `ceil(L/2)` events, so two adjacent
positives count once but three consecutive positives count twice. The optional
require-N gate counts segments per class, not events, and never replaces that
requirement. The cap limits the required minimum, not the number of events
counted; increasing it beyond `ceil(segment_count/10)` has no further effect.
The example above compares a three-event requirement on 60-second clips without
adding a segment gate. The cap is also configurable in the Python API and
orchestrator config. Probability strategies do not use this event requirement.
See the [event/segment examples](LiveInferenceOrchestrator.md#example-configuration).

### Inference contract

The model artifact must be loadable by:

```python
get_model_inference(model_type="podsai", model_path=VALUE)
```

The loaded PODS-AI backend must expose a callable `predict()` method. Its
input and result contract is:

- Input audio is decoded as mono at 16 kHz.
- Analysis uses 3-second windows with a 2-second hop.
- Inference uses a confidence threshold of `0.5` by default. The default
  positive-event threshold is 2, scaled down for shorter clips.
- The Hugging Face audio-classification configuration provides `id2label` and
  `label2id` and includes at least one supported background label: `other`,
  `abiotic`, `water`, `vessel`, `jingle`, `human`, `bird`, or `hum`.
- The prediction mapping contains `global_prediction_label`,
  `global_confidence`, `local_predictions`, `local_confidences`, and
  `per_class_probabilities`. `global_prediction_labels` may also be present.
- Confidence values are numeric values in the inclusive range `[0, 1]`.
- For PODS-AI's `mean_thresholded` and `mean_top_k`
  aggregation strategies, if no class qualifies, inference
  falls back to a negative class. The `global_confidence`
  is the mean raw probability of the fallback class across
  all segments, or `0.0` if no segments are available.

An artifact that cannot be loaded by this backend or a factory result without
`predict()` is rejected before any test sample is evaluated.

### Model value resolution

1. If `VALUE` resolves to an existing file or directory, it is passed to the
   loader as a local model path. The command expands `~` before loading.
2. A missing value beginning with `./`, `../`, `~`, `/`, `\`, or a Windows
   drive letter is treated as a missing local path and rejected before loading.
3. Other missing values are passed to the Hugging Face loader as repository
   IDs. `--custom-model-revision` is forwarded for these values; it is ignored
   for local paths.

Invalid repository IDs, unavailable repositories, permission failures, and
incompatible artifacts are reported as a single custom-model loading error
that includes the loader exception type and message. A Python traceback is
not printed by the CLI.

## Evaluation definitions

- `orcahello` is binary resident-versus-other models. A sample
  is correct when resident status matches the expected category.
- `oldpodsai`, `podsai`, and `custom` use the expected category's
  membership in `global_prediction_labels`; older output falls back to
  `global_prediction_label`.
- For an `abiotic` sample, `water`, `vessel`, `jingle`, and `hum` predictions
  also count as correct. Specific ground-truth categories still require a
  matching prediction. The confusion matrix and whale metrics retain the
  original labels.
- Macro F1 covers `resident`, `transient`, and `humpback` classes present in
  the evaluated samples, either as the correct class or the predicted class.
- `[R|T|H]FP%` is the fraction of non-class samples predicted as that class.
- `[R|T|H]FN%` is the fraction of class samples predicted as another class.
- The displayed confusion matrix uses `global_prediction_label`. Multi-label
  F1 and FP/FN calculations use every emitted global label.

## Examples

Evaluate the built-in models on all available samples:

```bash
python src/compare_models.py
```

Evaluate a local custom model:

```bash
python src/compare_models.py --models custom --custom-model-path ./models/my-detector
```

Evaluate a Hugging Face custom model with a pinned revision:

```bash
python src/compare_models.py \
    --models podsai,custom \
    --custom-model-path my-org/my-whale-detector \
    --custom-model-revision d66c75205e3d229aa5fe875cb27bc90304654fcd
```

Evaluate OrcaHello at a specific Hugging Face revision:

```bash
python src/compare_models.py \
    --models orcahello \
    --orcahello-model-revision 0123456789abcdef0123456789abcdef01234567
```

Limit evaluation to resident samples and ten files:

```bash
python src/compare_models.py --category resident --max-samples 10
```
