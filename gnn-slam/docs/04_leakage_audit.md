# Leakage audit

Audit generated: 2026-12-06T15:04:20.280880+00:00

| Check | Status | Details |
| --- | --- | --- |
| meta_independence | pass | `{"description": "model inputs are unchanged after metadata perturbation", "identical_inputs": true}` |
| permutation_chance | pass | `{"accuracy": 0.207, "alpha": 0.01, "chance": 0.2, "correct": 414, "n_scenes": 2000, "p_value": 0.22450173026427575}` |
| position_label_uniformity | pass | `{"alpha": 0.01, "chi_square": 20.44333333333333, "contingency": [[603, 559, 603, 608, 627], [603, 600, 620, 625, 552], [610, 605, 594, 565, 626], [595, 636, 591, 615, 563], [589, 600, 592, 587, 632]], "degrees_freedom": 24, "expected": [[600.0, 600.0, 600.0, 600.0, 600.0], [600.0, 600.0, 600.0, 600.0, 600.0], [600.0, 600.0, 600.0, 600.0, 600.0], [600.0, 600.0, 600.0, 600.0, 600.0], [600.0, 600.0, 600.0, 600.0, 600.0]], "expected_count": 600.0, "labels": [0, 1, 2, 3, 4], "p_value": 0.6713058952266198, "positions": [0, 1, 2, 3, 4]}` |
| split_overlap | pass | `{"geometric_overlaps": [], "track_counts": {"test": 1, "train": 1, "val": 1}, "track_id_overlaps": []}` |
| pose_error_import_paths | pass | `{"import_paths": [], "inspected_modules": 62, "target": "fsmatch.data.pose_error"}` |
| summary | pass | `{"complete": true}` |
| context | info | `{"description": "Synthetic smoke-test inputs; not a dataset-wide validation run."}` |
