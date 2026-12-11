# Data placement

Keep downloaded datasets outside Git. Put your own manifest under `data/` (the folder is gitignored), and point each `audio_path` to the original recording. Do not place restricted CODA audio or clinical metadata in this repository or upload them to GitHub.

The training script expects a CSV with `audio_path` and `label` columns. Add `subject_id` for participant-level splitting, or `split` containing the official `train`, `val`, and `test` assignments. `label` must be an actual target supported by the source dataset and documented reference standard. COUGHVID has no TB labels.

