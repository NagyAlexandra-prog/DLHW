# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | | | | | | yes |
| 0.1 | learning rate set to 1.0e-3| Prevents the model from taking excessively large optimization steps, allowing it to find a better minimum.| `configs/lr1.0e-3.yaml`| 0.1805| 0.1917| 0.2329| 0.1782| 0.1986| no|
| 0.2 | epochs 12 -> 16| The model gets more opportunities to learn patterns and relationships in the training data| `configs/epoch16.yaml`| 0.1703| 0.1823| 0.2282| 0.1740| 0.1922| no|
| 1 | Changing to the resnet 18 of lab 6 WITH IMGA SIZE 768 | Larger image keeps the fine blur that shrinking would average away |  `configs/resnet18.yaml`| 0.1295 | 0.1267 | 0.1606 | 0.1283 | 0.1385 | yes |
| 2 | backbone learning rate 1.0  ->  0.3 | Adapts its pretrained knowledge instead of destroying it | `configs/resnet18bonelr03.yaml` | 0.1316 | 0.1333 | 0.1412 | 0.1239 | 0.1325 | yes |
| 2.1 | backbone learning rate 0.3  ->  0.1 | Adapts its pretrained knowledge instead of destroying it | `configs/resnet18bonelr01.yaml` | 0.1397 | 0.1434 | 0.1489 | 0.1229 | 0.1382 | no |
| 2.2 | dropout 0.0 -> 0.3 | Prevent overfitting | `configs/resnet18dropout03.yaml` | 0.1376 | 0.1314 | 0.1380 | 0.1290 | 0.1339 | no |
| 3 | backbone ResNet-18 → ConvNeXt-Tiny (float16 for T4 GPU) | it is a stronger pretrained network | `configs/convnext_tiny_bonelr03.yaml` | 0.1242 | 0.1169 | 0.1194 | 0.1076 | 0.1164 | yes |
| 3.1 |  weight_decay: 0.01 -> 0.05   | Stronger decay keeps the weights small and should reduce overfitting | `configs/convnext_tiny_wd005.yaml` | 0.1337 | 0.1177 | 0.1262 | 0.1073 | 0.1208 | no |
| 3.2 |  backbone learning rate 0.3  ->  0.5   | 0.3 was tuned for ResNet-18, this is a different network | `configs/convnext_tiny_bonelr05.yaml` | 0.1290 | 0.1177 | 0.1176 | 0.1075 | 0.1171 | no |
| 4 | convnext_tiny -> convnext_small | It can learn fineer patterns | `configs/convnext_small_bonelr03.yaml` | 0.1204 | 0.1135 | 0.1116 | 0.1088 | 0.1130 | yes |
| 5 | 3 seeds ensemble: 42, 123, 7 | Combining their predictions can cancel out some of those mistakes | `configs/convnext_small_bonelr03.yaml`, `configs/convnext_small_seed123.yaml`, `configs/convnext_small_seed7.yaml` | 0.1204, 0.1224, 0.1216 | 0.1135, 0.1133, 0.1131 | 0.1116, 0.1142, 0.1076 | 0.1088, 0.1085, 0.1078 | 0.1099 | yes |
| 6 | Add musiQ to ensemble |  Combining different models can cancel out some of those mistakes | `configs/convnext_small_bonelr03.yaml`, `configs/convnext_small_seed123.yaml`, `configs/convnext_small_seed7.yaml`, `configs/musiq.yaml` | 0.1204, 0.1224, 0.1216, 0.1274 | 0.1135, 0.1133, 0.1131, 0.1283 | 0.1116, 0.1142, 0.1076, 0.1178 | 0.1088, 0.1085, 0.1078, 0.1127 | 0.1073 | yes |

**Selected submission:** step 6, `submissions/ensemble_3seedsMUSIQ.csv`, public RMSE 0.12270,
checkpoint `https://drive.google.com/file/d/1OjooB9xI4rLyWkl-TVcAlEwWTXHFMIgx/view?usp=sharing`,  SHA-256: b475965376c29599438b6a23815e5e2530ff70ab31148cf1c77b199a77b58673 (621,1 MB)

**Selected submission 2:** step 5, `submissions/ensemble_3seeds.csv`, public RMSE 0.12864,
checkpoint `https://drive.google.com/file/d/1OjooB9xI4rLyWkl-TVcAlEwWTXHFMIgx/view?usp=sharing`,  SHA-256: b475965376c29599438b6a23815e5e2530ff70ab31148cf1c77b199a77b58673 (621,1 MB)
