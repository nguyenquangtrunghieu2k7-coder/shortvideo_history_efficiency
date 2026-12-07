# Historical documents and artifacts

The previous root README, proposal, phase reports and research planning documents are archived here. They describe the project at earlier milestones, and may contain original filenames, paths and assumptions. For their original layout, use [the immutable source snapshot](https://github.com/nguyenquangtrunghieu2k7-coder/shortvideo_history_efficiency/tree/5011c8247ebcfb46a6eed28aeafb73ecd6d72a1e). The root proposal and the proposal inside Documents are distinct files and both are preserved.

Three trained historical selector binaries (approximately 125 MB combined) were removed from this release's tracked working tree, not from Git history. To restore them locally if an earlier experiment needs them:

```bash
git restore --source=5011c8247ebcfb46a6eed28aeafb73ecd6d72a1e --worktree -- \
  models/adaptive_history_selector.joblib \
  models/adaptive_history_selector_v2.joblib \
  models/adaptive_history_selector_v3.joblib
```

The binaries are now ignored, and the original commit remains accessible. Other external model artifacts, including V4/V6 and M4 weights, must be obtained or generated under their original research contracts. No history rewrite was performed.

The original `audit_report.txt`, `phase8_context.txt`, and generated root LaTeX auxiliary files remain in the original snapshot. They are not part of the final release. The actual nonempty proposal/paper PDFs and sources in Documents are preserved. Do not treat archived exploratory results as new Global measurements.
