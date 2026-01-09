# Dataset Setup Note

## Issue

The benchmark experiments (`wacv_rebuttal.py`) expect a preprocessed dataset structure that may not be available:

**Expected:**
```
config/datasets/FF-x1.3-th0.5-all/subset/random-32-frames/split-0/train/DF.txt
config/datasets/FF-x1.3-th0.5-all/subset/random-32-frames/split-0/train/F2F.txt
...
```

**Available:**
```
config/datasets/FF/test/DF.txt
config/datasets/FF/test/F2F.txt
config/datasets/CDFv2/test/Celeb-real.txt
...
```

## Solutions

### Option 1: Use Example Experiments (Quick Test)

Use the example experiments that work with available files:

```bash
# Test with available files
python run_exp.py example-training
python run_exp.py example-test --from_exp example-training --test
```

### Option 2: Set Up Full Dataset Structure

You need to:
1. Preprocess your datasets using the detector.py script (see README.md)
2. Create the expected directory structure:
   - `config/datasets/FF-x1.3-th0.5-all/subset/random-32-frames/split-0/train/`
   - etc.

### Option 3: Modify Experiments to Use Available Files

Create custom experiment configurations that use the available test files for training/testing.

See `run_benchmarks_with_available_files.sh` for a workaround script.
