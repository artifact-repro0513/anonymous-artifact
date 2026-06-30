# Distance Surrogate Reliability

This repository implements hash-based surrogate reliability modeling for
federated learning experiments. The current working version is the
post-review experimental code used to evaluate reliability estimation across
the native multi-hospital dataset and two external validation datasets.

The main pipeline:

- treats each hospital or synthetic split as a federated client;
- trains a local task model per client;
- computes class-aware teacher reliability from nearest-neighbor structure in a
  p-stable hash space;
- trains a lightweight MLP surrogate with FedAvg to approximate teacher
  reliability;
- evaluates reliability scores for misclassification detection, high-risk
  prediction identification, surrogate approximation quality, and baseline
  comparison.

## Current Scope

The current code supports three datasets:

| Dataset | Source path | Client construction |
|---|---|---|
| Native | `data/federated/*.csv` | Existing hospital client CSV files |
| CHUC | `data/chuc/CHUC.txt` | IID, label-skew, or feature-skew synthetic clients |
| SUPPORT2 | `data/support2/support2.csv` | IID, label-skew, or feature-skew synthetic clients |

Supported external-data partitions are:

| Partition | Description | Typical feature column |
|---|---|---|
| `iid` | Stratified IID client split | none |
| `label_skew` | Label-skewed client split | none |
| `feature_skew` | Split by a clinically meaningful feature | CHUC: `killip_class`, `st_segment_elevation`; SUPPORT2: `dzclass`, `ca` |

For `native`, the loader always uses the existing hospital clients and records
the scenario suffix as `native`.

## Repository Layout

```text
data/federated/        Native federated client CSV files
data/chuc/             CHUC external validation matrix
data/support2/         SUPPORT2 external validation CSV
federated/datasets.py  Dataset loaders and client partitioning
federated/reliability.py
                       Hash-based class-aware teacher reliability
federated/             Training, evaluation, baseline, analysis, and plotting scripts
src/                   Earlier centralized pipeline utilities
artifacts/models/      Saved surrogate models
artifacts/outputs/     JSON/CSV experiment outputs
results/tables/        Publication-oriented result tables
results/figures/       Generated figures
Paper/                 Paper source and marked revision files
```

## Main Commands

Train the FedAvg surrogate for the native hospital clients:

```powershell
python federated\train_federated_surrogate.py
```

Evaluate the trained native surrogate:

```powershell
python federated\evaluate_federated_surrogate.py
```

Evaluate non-surrogate baselines for the same scenario:

```powershell
python federated\evaluate_baselines.py
```

The three main scripts share these arguments:

```text
--dataset         native | chuc | support2
--partition       native | iid | label_skew | feature_skew
--feature-column  feature used for feature_skew
--n-clients       number of external synthetic clients, default 4
--seed            random seed, default 42
```

`train_federated_surrogate.py` also supports:

```text
--rounds          FedAvg communication rounds, default 20
--local-epochs    local surrogate epochs per round, default 5
```

`evaluate_federated_surrogate.py` also supports:

```text
--model-path      optional explicit surrogate checkpoint path
```

## External Dataset Runs

Run CHUC scenarios:

```powershell
python federated\train_federated_surrogate.py --dataset chuc --partition iid --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset chuc --partition iid --n-clients 4
python federated\evaluate_baselines.py --dataset chuc --partition iid --n-clients 4

python federated\train_federated_surrogate.py --dataset chuc --partition label_skew --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset chuc --partition label_skew --n-clients 4
python federated\evaluate_baselines.py --dataset chuc --partition label_skew --n-clients 4

python federated\train_federated_surrogate.py --dataset chuc --partition feature_skew --feature-column killip_class --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset chuc --partition feature_skew --feature-column killip_class --n-clients 4
python federated\evaluate_baselines.py --dataset chuc --partition feature_skew --feature-column killip_class --n-clients 4

python federated\train_federated_surrogate.py --dataset chuc --partition feature_skew --feature-column st_segment_elevation --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset chuc --partition feature_skew --feature-column st_segment_elevation --n-clients 4
python federated\evaluate_baselines.py --dataset chuc --partition feature_skew --feature-column st_segment_elevation --n-clients 4
```

Run SUPPORT2 scenarios:

```powershell
python federated\train_federated_surrogate.py --dataset support2 --partition iid --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset support2 --partition iid --n-clients 4
python federated\evaluate_baselines.py --dataset support2 --partition iid --n-clients 4

python federated\train_federated_surrogate.py --dataset support2 --partition label_skew --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset support2 --partition label_skew --n-clients 4
python federated\evaluate_baselines.py --dataset support2 --partition label_skew --n-clients 4

python federated\train_federated_surrogate.py --dataset support2 --partition feature_skew --feature-column dzclass --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset support2 --partition feature_skew --feature-column dzclass --n-clients 4
python federated\evaluate_baselines.py --dataset support2 --partition feature_skew --feature-column dzclass --n-clients 4

python federated\train_federated_surrogate.py --dataset support2 --partition feature_skew --feature-column ca --n-clients 4
python federated\evaluate_federated_surrogate.py --dataset support2 --partition feature_skew --feature-column ca --n-clients 4
python federated\evaluate_baselines.py --dataset support2 --partition feature_skew --feature-column ca --n-clients 4
```

For five-seed runs, repeat the same commands with:

```powershell
--seed 42
--seed 43
--seed 44
--seed 45
--seed 46
```

## Output Naming

Outputs are suffixed by scenario. For seed 42, the suffix is just the scenario;
for other seeds, `_seed<seed>` is appended.

Examples:

```text
artifacts/models/surrogate_model_mlp_fedavg_classaware_native.pt
artifacts/models/surrogate_model_mlp_fedavg_classaware_chuc_label_skew_seed43.pt
artifacts/outputs/federated_reliability_evaluation_mlp_fedavg_classaware_support2_feature_skew_dzclass.json
results/tables/federated_misclassification_detection_mlp_fedavg_classaware_chuc_iid_seed46.csv
results/tables/baseline_error_detection_comparison_support2_feature_skew_ca.csv
```

## Result Tables

The current generated result tables include:

| File | Purpose |
|---|---|
| `results/tables/main_5seed_summary.csv` | Main five-seed summary for native and external scenarios |
| `results/tables/main_5seed_per_seed.csv` | Per-seed main metrics |
| `results/tables/baseline_5seed_summary.csv` | Five-seed metrics for all baseline methods |
| `results/tables/baseline_best_5seed_summary.csv` | Best baseline per scenario by AUROC |
| `results/tables/significance_5seed.csv` | Paired significance tests across seeds |
| `results/tables/label_skew_client_diagnostics_summary.csv` | Label-skew client diagnostics |
| `results/tables/global_oracle_teacher_comparison.csv` | Global-oracle teacher comparison |
| `results/tables/overhead/` | Training overhead JSON/CSV files by scenario |

The latest `main_5seed_summary.csv` contains the following scenarios:

| Scenario | Dataset | Partition |
|---|---|---|
| `native` | Native | Native |
| `chuc_iid` | CHUC | IID |
| `chuc_label_skew` | CHUC | Label skew |
| `chuc_feature_skew_killip_class` | CHUC | Killip skew |
| `chuc_feature_skew_st_segment_elevation` | CHUC | STEMI skew |
| `support2_iid` | SUPPORT2 | IID |
| `support2_label_skew` | SUPPORT2 | Label skew |
| `support2_feature_skew_dzclass` | SUPPORT2 | Disease-class skew |
| `support2_feature_skew_ca` | SUPPORT2 | Cancer-status skew |

The table reports mean and standard deviation over five seeds for error rate,
AUROC, AUPRC, Risk@5%, R2, Pearson, Spearman, MAE, and RMSE.

## Figure and Analysis Scripts

Additional post-review scripts:

```text
federated/evaluate_surrogate_training_modes.py
federated/evaluate_global_oracle_teacher.py
federated/evaluate_bootstrap_ensemble_uq.py
federated/analyze_label_skew_clients.py
federated/plot_multidataset_reliability_figures.py
```

These scripts generate auxiliary tables and figures used for training-mode
comparison, global-oracle comparison, bootstrap uncertainty baselines,
label-skew failure analysis, and multi-dataset reliability visualizations.

## ICSE Experiment Extensions

The ICSE-oriented scripts organize the same pipeline around deployable software
components for federated healthcare AI. They do not add formal privacy
guarantees; the intended claim is FL-compatible execution where raw samples and
local structural reference data remain on clients.

| Script | Purpose | Main outputs |
|---|---|---|
| `federated/check_icse_experiment_status.py` | Check which scenario/seed outputs are present before building tables | `results/tables/icse_experiment_status.csv` |
| `federated/evaluate_surrogate_training_modes.py` | ICSE ablation: direct teacher, FedAvg surrogate, local-only surrogate, pooled oracle surrogate, original-feature teacher, hash teacher | `results/tables/icse_ablation_per_seed.csv`, `results/tables/icse_ablation_5seed_summary.csv` |
| `federated/evaluate_global_oracle_teacher.py` | Centralized teacher as a non-deployable upper-bound reference; reports gaps to local teacher and surrogate | `results/tables/icse_oracle_gap_per_seed.csv`, `results/tables/icse_oracle_gap_5seed_summary.csv` |
| `federated/evaluate_reliability_gated_deployment.py` | Simulate runtime review gates that flag the lowest-reliability predictions under fixed review budgets | `results/tables/icse_deployment_gated_per_seed.csv`, `results/tables/icse_deployment_gated_5seed_summary.csv`, `results/figures/icse_deployment_gated_rejection_curves.png` |
| `experiments/run_architecture_experiment.py` | Benchmark deployable runtime monitoring pipelines: no monitor, confidence monitor, direct structural monitor, and FedAvg surrogate monitor | `results/architecture/architecture_raw_results.csv`, `results/architecture/architecture_summary.csv`, `results/architecture/latency_vs_auroc.png`, `results/architecture/pipeline_overhead_breakdown.png` |
| `federated/evaluate_icse_heterogeneity_strength.py` | Vary Dirichlet label-skew strength for CHUC and SUPPORT2 | `results/tables/icse_heterogeneity_strength_per_seed.csv`, `results/tables/icse_heterogeneity_strength_5seed_summary.csv`, `results/figures/icse_heterogeneity_strength_*.png` |
| `federated/evaluate_bootstrap_ensemble_uq.py` | Align confidence and bootstrap ensemble uncertainty baselines with ICSE scenarios | `results/tables/icse_uq_baselines_per_seed.csv`, `results/tables/icse_uq_baselines_5seed_summary.csv` |
| `federated/evaluate_icse_hash_parameter_sensitivity.py` | One-factor-at-a-time sensitivity over hash projection count and neighborhood size | `results/tables/icse_hash_parameter_sensitivity.csv` |
| `federated/build_icse_paper_tables.py` | Convert generated CSV outputs into compact mean ± std paper tables | `results/tables/icse_table_*.csv` |

Run the status checker:

```powershell
python federated\check_icse_experiment_status.py
```

Run the ICSE ablation over all main scenarios and five seeds:

```powershell
python federated\evaluate_surrogate_training_modes.py
```

Run a single scenario/seed while iterating:

```powershell
python federated\evaluate_surrogate_training_modes.py --dataset support2 --partition iid --seed 42
```

Run the centralized-oracle gap analysis:

```powershell
python federated\evaluate_global_oracle_teacher.py
```

Run the deployment-gated reliability analysis:

```powershell
python federated\evaluate_reliability_gated_deployment.py
```

Run the runtime architecture benchmark:

```powershell
python experiments\run_architecture_experiment.py --dataset native --seed 42 --device cpu
python experiments\run_architecture_experiment.py --dataset support2 --partition iid --seed 42 --device cuda
```

This benchmark treats reliability estimation as a runtime component in the
prediction path. It reports prediction latency, monitor latency, end-to-end
latency, throughput, approximate peak memory, runtime component size, runtime
data/search/communication dependencies, AUROC/AUPRC, and error capture at 5%,
10%, and 20% review budgets. It reuses saved FedAvg surrogate checkpoints and
caches per-client prediction models under `artifacts/models/architecture_prediction_*.joblib`
so repeated benchmark runs do not retrain the prediction model unless
`--force-retrain-predictors` is passed.

Run heterogeneity-strength and UQ analyses:

```powershell
python federated\evaluate_icse_heterogeneity_strength.py
python federated\evaluate_bootstrap_ensemble_uq.py
```

Run the lightweight hash-parameter sensitivity study:

```powershell
python federated\evaluate_icse_hash_parameter_sensitivity.py
```

Build compact paper tables after the experiment CSVs exist:

```powershell
python federated\build_icse_paper_tables.py
```

The ICSE experiment questions are:

- ablation: whether FedAvg aggregation improves over local-only reliability
  models, and how much is lost when replacing direct structural reliability
  with a lightweight surrogate;
- oracle gap: how far the FL-compatible local teacher and surrogate are from a
  centralized structural teacher that is useful only as an upper-bound
  reference;
- deployment gating: how much prediction error can be captured when a runtime
  reliability component flags a limited fraction of predictions for human review
  or secondary checking;
- heterogeneity strength: how stronger label imbalance affects surrogate
  fidelity and runtime usefulness;
- UQ baselines: whether bootstrap ensemble uncertainty provides a competitive
  local baseline without major pipeline changes;
- hash sensitivity: whether conclusions are stable under reasonable changes to
  hash projection count and neighborhood size;
- paper table builder: reproducibly convert generated result files into compact
  tables without editing the raw experiment outputs.

## Dataset Details

CHUC is read from `data/chuc/CHUC.txt`. The matrix columns are:

| Column | Internal name |
|---|---|
| `Idade` | `age` |
| `PSA_admissao` | `systolic_bp` |
| `FC_admissao` | `heart_rate` |
| `Killip_maximo` | `killip_class` |
| `GB_admissao` | `glomerular_filtration_ratio` |
| `Albumina` | `albumin` |
| `PCR_admissao` | `pcr` |
| `Troponina_max` | `max_troponin` |
| `Creat_max` | `max_creatinine` |
| `STEMI` | `st_segment_elevation` |
| `Morte` | `death_6_months` |

SUPPORT2 is read from `data/support2/support2.csv`. The target is `hospdead`.
Categorical variables `sex`, `dzgroup`, `dzclass`, and `ca` are one-hot encoded;
numeric missing values are median-imputed during model training/evaluation.

## Notes

- The current working tree contains post-review generated artifacts under
  `artifacts/`, `results/`, and `Paper/`.
- The branch `backup-before-paper-method-rewrite` preserves the older
  pre-hash rewrite backup.
