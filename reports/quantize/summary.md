# Compression of convnext_small_768_fold0_seed42.pt

380 random photographs of the held-out fold 0, CPU, 8 threads, batch 1.

| variant | size (MB) | ms / photo | RMSE vs label | RMSE vs fp32 | retake flips |
|---|---|---|---|---|---|
| fp32 | 197.9 | 1758 | 0.1204 | 0.0 | 0 / 380 |
| bf16 | 99.0 | 3939 | 0.1205 | 0.0017 | 0 / 380 |
| int8-linear | 56.6 | 1129 | 0.1199 | 0.0062 | 1 / 380 |
