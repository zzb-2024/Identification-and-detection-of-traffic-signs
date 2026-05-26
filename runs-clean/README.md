# Training Results

This directory stores YOLO training outputs.

The GitHub repository should keep only lightweight files used by the demo training-record page:

```text
runs-clean/<experiment_id>/results.csv
runs-clean/<experiment_id>/results.png
```

Do not commit generated weights, batch visualizations, confusion matrices, or full run folders through normal Git commits. Put model weights in GitHub Releases, Git LFS, or an external download location, then place them locally as:

```text
runs-clean/<experiment_id>/weights/best.pt
```
