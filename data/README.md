# Benchmark data

Benchmark datasets are **not** distributed with this repository. GAIA is a gated dataset whose
authors ask that it not be republished (to avoid training-data contamination), and HLE embeds a
canary string for the same reason. Download them yourself and place them here.

| Dataset | Source | Expected path |
|---|---|---|
| GAIA (validation) | <https://huggingface.co/datasets/gaia-benchmark/GAIA> (accept the terms first) | `data/GAIA/all.json` + `data/GAIA/files/<attachment>` |
| HLE | <https://huggingface.co/datasets/cais/hle> | `data/HLE/all_500.json` + `data/HLE/images/` |

`eval/run_gaia.py` expects `all.json` to be a JSON list of objects with these fields:

```json
{
  "task_id": "…",
  "Question": "…",
  "Level": 2,
  "file_name": "…xlsx or empty",
  "answer": "…",
  "problem_type": "text | mm | file"
}
```

`problem_type` labels in the current subset: `file` = the task ships an attachment (spreadsheet,
PDF, audio, image, archive …); `mm` = no attachment, but answering needs visual understanding of
linked media; `text` = everything else. The `mm` / `text` split is a manual label, not something
the runner derives.
