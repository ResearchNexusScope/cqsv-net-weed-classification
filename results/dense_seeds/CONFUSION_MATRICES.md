# Confusion matrices — 4-seed dense-angle reproduction

Computed from `paired_predictions.npz` saved by each run (labels, model
predictions, paired RBF predictions). Layout per matrix is `[[TN, FP], [FN, TP]]`
with class 0 = negative/maize/non-weed and class 1 = weed. Seeds 21, 43, 100,
123; full TRAIN, 70/20/10 group split per seed; 5 qubits, 10 epochs, batch 128.

## DeepWeeds (validation, n=3,502 per seed)

| Seed | Hybrid `[[TN,FP],[FN,TP]]` | RBF `[[TN,FP],[FN,TP]]` |
|---:|---|---|
| 21 | `[[1622,187],[153,1540]]` | `[[1603,206],[145,1548]]` |
| 43 | `[[1609,175],[185,1533]]` | `[[1589,195],[152,1566]]` |
| 100 | `[[1668,158],[172,1504]]` | `[[1665,161],[158,1518]]` |
| 123 | `[[1631,158],[171,1542]]` | `[[1601,188],[158,1555]]` |
| **Pooled (n=14,008)** | `[[6530,678],[681,6119]]` | `[[6458,750],[613,6187]]` |

Pooled accuracy: hybrid **0.902984**, RBF **0.902698**.
Pooled recall class 0: hybrid 0.9059 vs RBF 0.8959; class 1: hybrid 0.8999 vs RBF 0.9099.
The two models trade errors between classes rather than one dominating.

## ACRE (validation, n≈11,270 per seed)

| Seed | Hybrid `[[TN,FP],[FN,TP]]` | RBF `[[TN,FP],[FN,TP]]` |
|---:|---|---|
| 21 | `[[992,131],[188,9957]]` | `[[902,221],[40,10105]]` |
| 43 | `[[1124,119],[224,9803]]` | `[[1034,209],[46,9981]]` |
| 100 | `[[1141,97],[203,9835]]` | `[[1049,189],[51,9987]]` |
| 123 | `[[1118,95],[220,9893]]` | `[[1053,160],[58,10055]]` |
| **Pooled (n≈45,100)** | `[[4375,442],[835,39488]]` | `[[4038,779],[195,40128]]` |

Pooled accuracy: hybrid **0.971710**, RBF **0.978423**.
Class imbalance is strong (far more weed crops than crop instances): RBF is much
better on class 1 (recall 0.9952 vs 0.9793) while hybrid is better on class 0
(recall 0.9082 vs 0.8383). The hybrid's overall deficit is driven by 835 missed
weeds versus RBF's 195, not by class-0 errors.

## Interpretation

- DeepWeeds is balanced across classes and the pooled matrices are nearly
  indistinguishable — consistent with the inconclusive paired test.
- ACRE's pooled matrices show a clear class trade-off: the hybrid catches more
  crop instances but misses substantially more weeds. Given the weed-heavy
  validation split, that costs ~0.67 points overall.
- These are validation splits, not the sealed test; no advantage claim is made.
