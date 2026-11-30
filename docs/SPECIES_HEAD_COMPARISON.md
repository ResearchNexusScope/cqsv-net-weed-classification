# DeepWeeds quantum-head comparison

This experiment asks whether a trainable quantum branch improves recognition of the eight DeepWeeds targets. It keeps the existing frozen 512-dimensional PlantNet encoder, classical 64-unit branch and linear fusion. All neural heads train on the same nine species/background labels. Binary weed probability is the sum of the eight target-species probabilities. The background class can contain vegetation.

## Models

* **hybrid** uses two learned angles per wire, two layers of learned Euler rotations and alternating pairs of controlled-Z gates. The second layer receives the input polar angle again. The head returns X, Y, Z and adjacent ZZ expectations (including a last–first ZZ reading). It uses exact statevector simulation.
* **product** retrains from the same initialization with every controlled-Z gate removed. All local rotations, inputs, measurements, weights and optimization settings remain available.
* **replacement** substitutes a real-valued nonlinear ring with equally many learned coefficients, adapter dimensions, readouts and fusion weights. At five qubits, hybrid, replacement and product each train 38,757 parameters, including 30 circuit or ring coefficients.
* **classical** trains the existing 64-unit branch directly. **dense** runs the original dense-angle Z-readout circuit under the standard nine-class training recipe.
* **off** takes a trained hybrid checkpoint and disables the entanglers for inference. **zero** suppresses the full circuit contribution at fusion. Both interventions ask whether a particular checkpoint uses that computation. Comparing separately retrained controls asks whether it improves prediction.

## Reproduce on CPU

Use Python 3.11 or later, NumPy, PyTorch and PyArrow. The optional repository SVM also uses scikit-learn. From the repository root, point the following PowerShell variables at the frozen PlantNet NPZ and the original DeepWeeds Parquet containing the species and timestamped filenames. The cache's `dw_XXXXXX` IDs must refer to rows in that same Parquet release.

```powershell
$cache = 'PATH/TO/deepweeds_plantnet_37a8eec1ce19.npz'
$data = 'PATH/TO/train-00000-of-00001.parquet'
$inputs = @('--cache', $cache, '--parquet', $data)
python scripts/compare_species_heads.py fit @inputs --output days-standard
python scripts/compare_species_heads.py fit @inputs --output days-regularized --recipe regularized
python scripts/compare_species_heads.py fit @inputs --output days-reference --arms dense
python scripts/compare_species_heads.py score @inputs --output days-standard
python scripts/compare_species_heads.py score @inputs --output days-regularized
python scripts/compare_species_heads.py score @inputs --output days-reference
python scripts/compare_species_heads.py rbf @inputs --output days-standard
python scripts/analyze_species_heads.py days-standard days-regularized --reference days-reference --rbf days-standard/rbf.npz --output day-report.json
```

For the archived image split, add `--folds PATH/TO/folds.json` to `$inputs` and use three fresh output directories. The analysis script accepts the archived `paired_predictions.npz` as the image-split RBF input. Use new output paths for independent runs. The saved review package includes both splits and the fitted checkpoints, so you can audit individual predictions without retraining.

## Experimental decisions

1. The image split uses the repository reproduction package's split zero. The harder split assigns each of the 60 capture dates to exactly one partition. It uses only class counts to choose the date allocation. Parkinsonia has just two capture dates and cannot occur in all three partitions. Photographic dates do not identify independent farms.
2. Fit feature standardization on training rows. Use all training examples, five simulated qubits, two circuit layers, three initialization seeds (0, 1, 2), AdamW, learning rate 0.001, weight decay 0.0001, unweighted nine-class cross-entropy and batch size 256. Restore the checkpoint minimizing binary validation cross-entropy over at most 25 epochs, with patience five. Use the same budget per arm. No decision threshold is fitted.
3. The standard recipe uses the input embeddings directly. The regularized recipe mixes pairs of training embeddings and their class-loss terms using a Beta(0.3, 0.3) coefficient and applies 15% dropout to the standardized embedding. Disable both transformations at inference. No labels, dates or second views are required for inference.
4. Choose one common recipe per split using the lower average validation loss of the classical and replacement runs across seeds. The same recipe then applies to all four primary arms. Report both recipes. Keep the original-circuit reference on the standard recipe. Three-seed results average predicted probabilities before making a decision. Individual seed results are included separately.
5. Report differences on exactly matched photographs. Approximate intervals resample entire test dates together across models, 20,000 replicates with seed 713. They describe uncertainty across the observed dates conditional on the trained models, with limited precision for a ten-date test. The binary RBF uses train-only standardization, C=1 and scale gamma. The archived run and the offline date run used a binary C-SVC dual solver with tolerance 0.001.

CPU execution and held-out predictive accuracy address this dataset. A quantum hardware speedup, broad cross-farm generalization and superiority to fine-tuned image backbones each require separate evidence.
