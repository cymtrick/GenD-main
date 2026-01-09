# Benchmark Scripts Guide

This directory contains scripts to run all benchmarks for baseline (pre-temporal adapter) and temporal adapter experiments.

## Scripts Overview

### 1. `run_baseline_benchmarks.sh`
Runs all baseline experiments **without** temporal adapter.

**Usage:**
```bash
./run_baseline_benchmarks.sh
```

**What it runs:**
- CLIP: Baseline, LN, LN+L2, LN+L2+UnAl (5 seeds each)
- Perception Encoder: Baseline, LN, LN+L2, LN+L2+UnAl (5 seeds each)
- DINOv3: Baseline, LN, LN+L2, LN+L2+UnAl (5 seeds each)

**Total:** 12 experiments × 5 seeds = **60 training runs**

---

### 2. `run_temporal_adapter_benchmarks.sh`
Runs all experiments **with** temporal adapter enabled.

**Usage:**
```bash
./run_temporal_adapter_benchmarks.sh
```

**Configuration (editable in script):**
- Adapter Type: `transformer` (or `mamba`)
- Num Frames: `16` (or `32`)
- Num Layers: `2`
- Num Heads: `8`

**What it runs:**
- Same experiments as baseline, but with temporal adapter
- **Total:** 12 experiments × 5 seeds = **60 training runs**

---

### 3. `run_all_benchmarks.py`
Python script that runs both baseline and temporal adapter experiments with progress tracking.

**Usage:**
```bash
python run_all_benchmarks.py
```

**Features:**
- Interactive confirmation before starting
- Progress tracking with timestamps
- Error handling (continues on failure)
- Summary report at the end
- Configurable temporal adapter settings

**Total:** 60 baseline + 60 temporal = **120 training runs**

---

### 4. `run_test_phase.sh`
Runs test phase on all trained models (both baseline and temporal).

**Usage:**
```bash
./run_test_phase.sh
```

**What it does:**
- Tests all baseline models on test datasets
- Tests all temporal adapter models on test datasets
- **Total:** 120 test runs

---

### 5. `quick_test_single_experiment.sh`
Quick test script for a single experiment (useful for debugging).

**Usage:**
```bash
# Edit the script to change EXP_NAME, then:
./quick_test_single_experiment.sh
```

**Default:** Tests `wacv-LN+L2+UnAl-seed0`

**What it does:**
1. Trains baseline model
2. Trains temporal adapter model
3. Tests baseline model
4. Tests temporal adapter model

---

## Quick Start

### Step 1: Test with a single experiment
```bash
./quick_test_single_experiment.sh
```

### Step 2: Run all baseline experiments
```bash
./run_baseline_benchmarks.sh
```

### Step 3: Run all temporal adapter experiments
```bash
./run_temporal_adapter_benchmarks.sh
```

### Step 4: Run test phase
```bash
./run_test_phase.sh
```

### Alternative: Run everything with Python script
```bash
python run_all_benchmarks.py
```

---

## Experiment Names

The scripts run these main experiments:

**CLIP:**
- `wacv-Baseline`
- `wacv-LN`
- `wacv-LN+L2`
- `wacv-LN+L2+UnAl`

**Perception Encoder:**
- `wacv-PE_L-Baseline`
- `wacv-PE_L-LN`
- `wacv-PE_L-LN+L2`
- `wacv-PE_L-LN+L2+UnAl`

**DINOv3:**
- `wacv-DINOv3L-Baseline`
- `wacv-DINOv3L-LN`
- `wacv-DINOv3L-LN+L2`
- `wacv-DINOv3L-LN+L2+UnAl`

Each experiment runs with seeds: `0, 1, 2, 3, 4`

---

## Results Location

All results are saved in:
```
runs/rebuttal/{experiment_name}-seed{seed}/
```

**Key metrics to compare:**
- `test/mAP_video` - Mean Average Precision (video level)
- `test/auroc_video` - AUROC (video level)
- `test/acc_video` - Accuracy (video level)
- `test/eer_video` - Equal Error Rate (video level)

---

## Customization

### Change Temporal Adapter Settings

Edit `run_temporal_adapter_benchmarks.sh`:
```bash
TEMPORAL_TYPE="transformer"  # or "mamba"
NUM_FRAMES=16  # or 32
NUM_LAYERS=2
NUM_HEADS=8
```

Or edit `run_all_benchmarks.py`:
```python
temporal_config = {
    "temporal_type": "transformer",
    "num_frames": 16,
    "num_layers": 2,
    "num_heads": 8,
}
```

### Run Specific Experiments Only

Edit the scripts to comment out experiments you don't need, or use:

```bash
# Run single experiment
python run_exp.py wacv-LN+L2+UnAl-seed0 \
    --use_temporal_adapter True \
    --temporal_adapter_type transformer \
    --temporal_num_frames 16
```

---

## Troubleshooting

### Out of Memory
- Reduce `temporal_num_frames` (16 → 8)
- Reduce `mini_batch_size` in config
- Use fewer parallel runs

### Experiments Failing
- Check logs in `runs/rebuttal/{experiment_name}/failed.log`
- Ensure dataset paths are correct
- Verify `video_uid` is available in dataset samples

### Long Runtime
- Baseline: ~60 runs × ~2-4 hours = 120-240 hours
- Temporal: ~60 runs × ~3-5 hours = 180-300 hours
- Consider running in parallel on multiple GPUs
- Use job scheduler (SLURM, etc.) for distributed runs

---

## Comparison Workflow

1. **Baseline Phase:**
   ```bash
   ./run_baseline_benchmarks.sh
   ```

2. **Temporal Phase:**
   ```bash
   ./run_temporal_adapter_benchmarks.sh
   ```

3. **Testing Phase:**
   ```bash
   ./run_test_phase.sh
   ```

4. **Compare Results:**
   - Extract metrics from `runs/rebuttal/*/test_predictions.csv`
   - Compare `test/mAP_video` between baseline and temporal
   - Analyze improvements/regressions per dataset

---

## Notes

- All scripts use `--throw_exception_if_run_exists False` to skip existing runs
- Use `--remove_if_run_exists True` to overwrite existing runs
- Scripts include timestamps for progress tracking
- Python script provides interactive confirmation before starting
