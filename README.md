# Kernel-PIER

**Budgeted Nonlinear Substitution Audits Beyond Stochastic Routing**

This repository accompanies the 2026 DTU master’s thesis _Kernel-PIER: Budgeted Nonlinear Substitution Audits Beyond Stochastic Routing_ by Senhao Zou. Supervised by Lei You.

Kernel-PIER extends Convex PIER from a fixed stochastic-routing mixture to a nonlinear adapter over peer-model responses. Given a target model and a set of peer models queried under matched interventions, Kernel-DISCO fits kernel ridge regression on a fitting split and reports the held-out mean absolute residual on a separate evaluation split.

The repository contains the estimator implementation, experiment scripts, analysis notebooks, archived result tables, and generated figure artifacts available in the public project.

## Interpretation

- **Convex DISCO** fits one non-negative peer-weight vector whose entries sum to one.
- **Kernel-DISCO** predicts the target response from the peer-response vector with kernel ridge regression.
- The CSV field `budget` is computed as `1 / lambda`. It is an **inverse-regularization proxy**, not a measured RKHS norm, deployment cost, or universally comparable capacity budget.
- A lower Kernel-DISCO residual means that the target is more predictable under the richer adapter class. It does not by itself establish operational interchangeability.
- Unless explicitly stated otherwise, reported real-model comparisons are descriptive results from the stored split and parameter grid, not confidence intervals or independent post-selection estimates.

## Repository structure

| Path                 | Contents                                                                                |
| -------------------- | --------------------------------------------------------------------------------------- |
| `kernel_isqed/`      | Kernel-DISCO solver and kernel approximation modes                                      |
| `isqed/`             | Shared ecosystem abstractions, Convex DISCO geometry, and real/synthetic model wrappers |
| `experiments/`       | Experiment entry points and shared utilities                                            |
| `notebooks/`         | CSV-based analysis and plotting notebooks                                               |
| `results/tables/`    | Archived experiment CSV files                                                           |
| `results/artifacts/` | Archived PDF figures currently included in the repository                               |

## Experiment map

| Experiment | Purpose                                                                | Script                                            | Archived table                                        |
| ---------- | ---------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------- |
| Exp1       | Controlled convex-compatible and smooth nonlinear synthetic ecosystems | `experiments/exp1_synthetic_kernel.py`            | `results/tables/exp1_synthetic_kernel.csv`            |
| Exp2       | Descriptive replacement-complexity threshold statistic                 | `experiments/exp2_replacement_complexity.py`      | `results/tables/exp2_replacement_complexity.csv`      |
| Exp2-hard  | Replacement complexity under three peer-distribution regimes           | `experiments/exp2_replacement_complexity_hard.py` | `results/tables/exp2_replacement_complexity_hard.csv` |
| Exp3a      | SST-2 text-model ecosystem audit                                       | `experiments/exp3a_bert_kernel_audit.py`          | `results/tables/exp3a_bert_kernel.csv`                |
| Exp3a1     | Text lambda-path fitting/evaluation diagnostic                         | `experiments/exp3a1_bert_lambda_overfit_audit.py` | `results/tables/exp3a1_bert_lambda_overfit.csv`       |
| Exp3b      | ImageNet-style vision audit under transfer-FGSM stress doses           | `experiments/exp3b_imagenet_kernel_adv.py`        | `results/tables/exp3b_imagenet_kernel.csv`            |
| Exp3a2     | Vision lambda-path fitting/evaluation diagnostic                       | `experiments/exp3a2_cv_lambda_overfit_audit.py`   | `results/tables/exp3a2_cv_lambda_overfit.csv`         |
| Exp4       | Peer-set growth and monotonicity diagnostics                           | `experiments/exp4_monotonicity.py`                | `results/tables/exp4_monotonicity.csv`                |
| Exp5       | Exact KRR versus Nyström and random Fourier feature approximations     | `experiments/exp5_scalable_nystrom_rf.py`         | `results/tables/exp5_scalable_approx.csv`             |

The historical `exp3a2_cv_*` filenames are retained for compatibility. Here, `CV` means computer vision; the experiment is not a cross-validation procedure.

## Environment and dependencies

The archived notebooks record Python 3.8 or 3.8.8, but the repository does not contain a pinned environment or package lockfile. For a fresh installation, Python 3.10 or 3.11 is recommended. Exact numerical reproduction additionally depends on the original external dataset snapshots, model revisions, robust-model checkpoint, hardware, and package versions.

Create an isolated environment:

```bash
git clone https://github.com/understanding-ml/KERNEL-PIER.git
cd KERNEL-PIER

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the core numerical and notebook dependencies:

```bash
python -m pip install \
  numpy pandas scipy scikit-learn \
  cvxpy ecos scs \
  matplotlib seaborn jupyterlab ipykernel
```

Install the real-model dependencies:

```bash
python -m pip install torch torchvision transformers datasets Pillow
```

For CUDA execution, install the PyTorch and torchvision builds appropriate for the local CUDA version before installing the remaining packages.

### Dependency roles

| Dependency                                      | Used for                                                                                              |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| NumPy, pandas, SciPy                            | Numerical operations, tables, and ranking statistics                                                  |
| scikit-learn                                    | Kernel ridge regression, Nyström, random Fourier features, ridge regression, and stratified splitting |
| CVXPY, ECOS, SCS                                | Convex DISCO optimization                                                                             |
| PyTorch, torchvision, Pillow                    | Model inference, ImageFolder loading, and vision interventions                                        |
| Transformers, Datasets                          | Hugging Face text models and GLUE/SST-2                                                               |
| Matplotlib, seaborn, JupyterLab, IPython kernel | Analysis notebooks and figures                                                                        |

Verify that the complete dependency set imports:

```bash
python -c "import numpy, pandas, scipy, sklearn, cvxpy, torch, torchvision, transformers, datasets, matplotlib, seaborn; print('dependency check: OK')"
```

## External data and model assets

### Text audit

The text experiments download the GLUE/SST-2 validation split and the following Hugging Face models on first use:

- `textattack/bert-base-uncased-SST-2`
- `textattack/distilbert-base-uncased-SST-2`
- `textattack/albert-base-v2-SST-2`
- `textattack/xlnet-base-cased-SST-2`
- `textattack/roberta-base-SST-2`
- `distilbert-base-uncased-finetuned-sst-2-english`

The stored experiment uses seed `0` to select 200 examples from the complete SST-2 validation split by stratified sampling without replacement, followed by stratified 100-example fitting and 100-example evaluation splits.

### Vision audit

The vision experiments require:

1. An ImageNet validation set arranged as a torchvision `ImageFolder`.
2. Exactly 1,000 class directories.
3. Folder-to-index ordering that matches the ImageNet logit indices used by the pretrained torchvision models.
4. A local `Salman2020Do_R50.pt` robust ResNet-50 checkpoint.

The checkpoint used for the archived results has SHA-256:

```text
1835a5bbe5e31ef35915889dc949b96528bed513205bb9ec1cac80c32c84ce46
```

Verify a checkpoint before running:

```bash
shasum -a 256 /path/to/Salman2020Do_R50.pt
```

The checkpoint and ImageNet data are not redistributed by this repository. Users are responsible for obtaining them from authorized sources and complying with their licenses.

The vision intervention is a transfer-FGSM stress test generated with the ordinary pretrained ResNet-50 as the reference model. Perturbations are applied and clamped in normalized-input coordinates, so `epsilon` is not a standard raw-pixel-space attack radius.

## Running the experiments

Run commands from the repository root. The examples below write to `results/reproduced/` so that the archived tables in `results/tables/` are not overwritten.

### Synthetic experiments

```bash
python experiments/exp1_synthetic_kernel.py \
  --out-csv results/reproduced/exp1_synthetic_kernel.csv

python experiments/exp2_replacement_complexity.py \
  --out-csv results/reproduced/exp2_replacement_complexity.csv

python experiments/exp2_replacement_complexity_hard.py \
  --out-csv results/reproduced/exp2_replacement_complexity_hard.csv

python experiments/exp4_monotonicity.py \
  --out-csv results/reproduced/exp4_monotonicity.csv
```

The Exp2 values `lambda_star`, `B_tau`, and `pier_at_B_tau` are selected from the same stored evaluation curve. They are descriptive threshold-crossing summaries, not independent post-selection estimates of generalization performance.

In Exp4, `additive_kernel_pier_raw` is the raw additive path and `additive_kernel_pier` is its post-hoc cumulative-minimum envelope. The envelope is a reporting transformation, not a separately fitted estimator or a proof of monotonicity.

### Text experiments

```bash
python experiments/exp3a_bert_kernel_audit.py \
  --out-csv results/reproduced/exp3a_bert_kernel.csv

python experiments/exp3a1_bert_lambda_overfit_audit.py \
  --out-csv results/reproduced/exp3a1_bert_lambda_overfit.csv
```

These commands may download several large model checkpoints. CUDA is used automatically when available.

### Vision experiments

```bash
python experiments/exp3b_imagenet_kernel_adv.py \
  --data-root /path/to/imagenet/val \
  --robust-checkpoint /path/to/Salman2020Do_R50.pt \
  --out-csv results/reproduced/exp3b_imagenet_kernel.csv

python experiments/exp3a2_cv_lambda_overfit_audit.py \
  --data-root /path/to/imagenet/val \
  --robust-checkpoint /path/to/Salman2020Do_R50.pt \
  --out-csv results/reproduced/exp3a2_cv_lambda_overfit.csv
```

With the archived Exp3b configuration, 500 sampled images are split into 250 fitting and 250 evaluation images. Four fitting doses produce **1,000 fitting image-dose rows** for each target. Each of the six evaluation doses contains 250 evaluation image rows. Exp3a2 uses one dose and therefore has 250 fitting and 250 evaluation rows per target.

### Scalability experiment

The archived Exp5 table uses four actual targets, 16 peers, 1,200 fitting rows, 400 evaluation rows, one fixed `lambda=0.03`, and approximation dimensions 64, 128, and 256:

```bash
python experiments/exp5_scalable_nystrom_rf.py \
  --n-fit 1200 \
  --n-eval 400 \
  --n-peers 16 \
  --n-targets 4 \
  --lambdas 0.03 \
  --approx-dims 64 128 256 \
  --seed 11 \
  --out-csv results/reproduced/exp5_scalable_approx.csv
```

Rows with `target_id=-1` contain ranking summaries; they are not additional targets. The stored runtime values are descriptive single-run timings aggregated across the four targets, not a repeated benchmark with warm-up-based uncertainty estimates.

## Notebooks

The notebooks read CSV files; they do not rerun the large text or vision model experiments.

```bash
cd notebooks
jupyter lab
```

By default, the notebooks read the archived files in `../results/tables/` and write figures to `../results/artifacts/`.

When interpreting notebook plots:

- seed–condition–regularization cells and target–dose–regularization cells are correlated grid cells, not independent samples;
- standard-deviation bands across targets show descriptive cross-target dispersion, not confidence intervals;
- any minimum obtained by inspecting an evaluation curve is a descriptive grid minimum, not an independently selected test result.

## Validation

The following lightweight checks were run against commit `b03ec23930819f0332117536f590943a56472537`:

| Check                                                    | Status                                                                                                                          |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `python -m compileall -q experiments isqed kernel_isqed` | Passed with Python 3.12.13                                                                                                      |
| Exp2 small synthetic smoke test                          | Passed                                                                                                                          |
| Exp2-hard small synthetic smoke test                     | Passed                                                                                                                          |
| Exp4 small synthetic smoke test                          | Passed                                                                                                                          |
| Exp5 small synthetic smoke test                          | Passed                                                                                                                          |
| Exp1 end-to-end run                                      | Not run in the validation environment because CVXPY was unavailable                                                             |
| Exp3 text and vision end-to-end runs                     | Not run in the validation environment because PyTorch/Hugging Face dependencies and external data/model assets were unavailable |

These checks verify syntax and selected lightweight execution paths. They do not constitute byte-identical reproduction of the archived research results.

To run the syntax check locally:

```bash
python -m compileall -q experiments isqed kernel_isqed
```

To inspect every command-line interface after installing the full dependency set:

```bash
for script in experiments/exp*.py; do
  python "$script" --help
done
```

## Archived result inventory

| Table                                  | Data rows |
| -------------------------------------- | --------: |
| `exp1_synthetic_kernel.csv`            |       440 |
| `exp2_replacement_complexity.csv`      |        20 |
| `exp2_replacement_complexity_hard.csv` |        60 |
| `exp3a_bert_kernel.csv`                |        21 |
| `exp3a1_bert_lambda_overfit.csv`       |        36 |
| `exp3b_imagenet_kernel.csv`            |       252 |
| `exp3a2_cv_lambda_overfit.csv`         |        72 |
| `exp4_monotonicity.csv`                |        20 |
| `exp5_scalable_approx.csv`             |        35 |

## Reproducibility boundary

The archived CSV files are the numerical authorities for the reported repository results. A complete rerun additionally requires compatible package versions, access to the external datasets and model weights, correct ImageNet class-index semantics, and sufficient compute. The repository therefore supports inspection and partial reproduction from stored outputs but does not claim a byte-identical environment.

## Citation

```bibtex
@mastersthesis{zou2026kernelpier,
  author = {Senhao Zou},
  title  = {Kernel-PIER: Budgeted Nonlinear Substitution Audits Beyond Stochastic Routing},
  school = {Technical University of Denmark},
  year   = {2026},
  month  = {August}
}
```
