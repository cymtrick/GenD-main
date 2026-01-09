# Quick Start: Running Benchmarks

## Current Issue

The benchmark experiments expect a preprocessed dataset structure that may not be set up yet. The experiments are looking for files like:
- `config/datasets/FF-x1.3-th0.5-all/subset/random-32-frames/split-0/train/DF.txt`

But you may only have:
- `config/datasets/FF/test/DF.txt`

## Quick Solutions

### Option 1: Test with Example Experiments (Recommended First Step)

These work with the available files:

```bash
# Train a simple model
python run_exp.py example-training

# Test it
python run_exp.py example-test --from_exp example-training --test
```

### Option 2: Use Workaround Script

A script that uses available test files (for testing only, not real benchmarks):

```bash
bash run_benchmarks_with_available_files.sh
```

**Note:** This uses test files for training, which is not ideal for real benchmarks but useful for testing the code.

### Option 3: Set Up Full Dataset Structure

To run the full benchmarks, you need to:

1. **Preprocess your datasets** using `detector.py` (see README.md for details)
2. **Create the expected directory structure** with train/val/test splits
3. **Then run the full benchmark scripts:**
   ```bash
   bash run_baseline_benchmarks.sh
   bash run_temporal_adapter_benchmarks.sh
   ```

## Understanding the Dataset Structure

The experiments expect:
```
config/datasets/
├── FF-x1.3-th0.5-all/
│   └── subset/
│       └── random-32-frames/
│           └── split-0/
│               ├── train/
│               │   ├── DF.txt
│               │   ├── F2F.txt
│               │   ├── FS.txt
│               │   ├── NT.txt
│               │   └── real.txt
│               └── val/
│                   └── ...
```

This structure is created by preprocessing scripts that:
- Extract frames from videos
- Apply face detection/cropping
- Create train/val/test splits
- Generate .txt files listing frame paths

## Next Steps

1. **First:** Test with `example-training` to verify everything works
2. **Then:** Set up your full dataset structure if you want to run full benchmarks
3. **Finally:** Run the full benchmark scripts

See `DATASET_SETUP_NOTE.md` for more details.
