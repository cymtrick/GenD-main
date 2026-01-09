#!/usr/bin/env bash
# run_benchmarks_with_available_files.sh
# Workaround script that uses available dataset files for testing
# This uses test files for both training and validation (not ideal for real benchmarks)

set -e  # Exit on error

echo "=========================================="
echo "Running Benchmarks with Available Files"
echo "=========================================="
echo ""
echo "NOTE: This uses test files for training (for testing purposes only)"
echo "For real benchmarks, set up the full dataset structure as described in"
echo "DATASET_SETUP_NOTE.md"
echo ""
echo "Press Ctrl+C to cancel, or wait 5 seconds to continue..."
sleep 5

# Seeds to run (reduced for testing)
seeds=(0 1)

echo ""
echo "Running CLIP experiments with available files..."
echo "----------------------------------------"

# CLIP experiments - using test files as training files
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-Baseline-seed${seed} (with available files)..."
    python run_exp.py wacv-Baseline-seed${seed} \
        --trn_files "['config/datasets/FF/test/DF.txt', 'config/datasets/FF/test/F2F.txt', 'config/datasets/FF/test/FS.txt', 'config/datasets/FF/test/NT.txt', 'config/datasets/FF/test/real.txt']" \
        --val_files "['config/datasets/FF/test/DF.txt', 'config/datasets/FF/test/F2F.txt', 'config/datasets/FF/test/FS.txt', 'config/datasets/FF/test/NT.txt', 'config/datasets/FF/test/real.txt']" \
        --throw_exception_if_run_exists False --remove_if_run_exists True || echo "Failed, continuing..."
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN-seed${seed} (with available files)..."
    python run_exp.py wacv-LN-seed${seed} \
        --trn_files "['config/datasets/FF/test/DF.txt', 'config/datasets/FF/test/F2F.txt', 'config/datasets/FF/test/FS.txt', 'config/datasets/FF/test/NT.txt', 'config/datasets/FF/test/real.txt']" \
        --val_files "['config/datasets/FF/test/DF.txt', 'config/datasets/FF/test/F2F.txt', 'config/datasets/FF/test/FS.txt', 'config/datasets/FF/test/NT.txt', 'config/datasets/FF/test/real.txt']" \
        --throw_exception_if_run_exists False --remove_if_run_exists True || echo "Failed, continuing..."
done

echo ""
echo "=========================================="
echo "Completed (using available files)"
echo "=========================================="
echo ""
echo "For full benchmarks, you need to set up the dataset structure."
echo "See DATASET_SETUP_NOTE.md for details."
