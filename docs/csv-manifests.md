# CSV Manifests

The ongoing sample CSVs are:

- `output/csv/training_3s_samples.csv`
- `output/csv/testing_60s_samples.csv`
- `output/csv/dclde_60s_samples.csv`

These files can be updated manually by editing rows directly, or via scripts (for example
`add_samples.py`, `process_false_positives.py`, and `process_false_negatives.py`).

The columns are as follows:

* Category: The model category (e.g., resident, transient, humpback, etc.) according to a trained human moderator.
* NodeName: The unique node name (e.g., rpi_andrews_bay)
* StartTimestamp: For `training_3s_samples.csv` and `testing_60s_samples.csv`, the corrected start time of the audio sample in the node's time zone, in the form YYYY_MM_DD_HH_MM_SS_TZ (e.g., 2026_07_09_07_13_36_PST). Orcasite URIs in these manifests are 2 seconds earlier than the corrected timestamp. The DCLDE manifest retains its source timestamps and URI semantics.
* URI: A URI where a human can listen to the audio.  The URI must contain a variation of the non-"rpi_" portion of the NodeName, either with underscores ("andrews_bay") or hyphens ("andrews-bay") somewhere in the URI path.
* Description: Comments provided by a trained human moderator.
* Notes: fp_machine_only if the sample came from a set of (typically false positives) AI detections, tp_human_only if the sample came from a set of human positives (thus false negatives for AI models), or tp_both if the sample was correctly detected by both humans and AI.
* Confidence: The confidence of an AI model at the time.  A value of 100 can be used in the absence of any other information.
* Tags: Optional. If this column is present, it contains the tags provided by a trained human moderator.

The first three fields identify the audio window; scripts also use URI, Description, and Notes
for validation, matching, and processing decisions.

Dataset version metadata can be placed in the JSON sidecar at
`output/csv/testing_60s_samples.metadata.json`. A sidecar contains a single
`git_tag` in `TestingDataset.vMAJOR.MINOR.PATCH` form, from which the evaluator
derives `dataset_version` as `vMAJOR.MINOR.PATCH`, where MAJOR, MINOR, and PATCH
are as defined by [Semantic Versioning 2.0](https://semver.org/). The PODS-AI
training dataset does not use a dataset version. See
[compare-models.md](compare-models.md) for details.

