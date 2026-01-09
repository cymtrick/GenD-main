#!/usr/bin/env bash
# run_test_phase.sh
# Script to run test phase on all trained models

set -e  # Exit on error

echo "=========================================="
echo "Running TEST Phase on All Models"
echo "=========================================="
echo ""

# Seeds to run
seeds=(0 1 2 3 4)

# Main experiments
main_experiments=(
    "wacv-Baseline"
    "wacv-LN"
    "wacv-LN+L2"
    "wacv-LN+L2+UnAl"
    "wacv-PE_L-Baseline"
    "wacv-PE_L-LN"
    "wacv-PE_L-LN+L2"
    "wacv-PE_L-LN+L2+UnAl"
    "wacv-DINOv3L-Baseline"
    "wacv-DINOv3L-LN"
    "wacv-DINOv3L-LN+L2"
    "wacv-DINOv3L-LN+L2+UnAl"
)

echo "Testing BASELINE models..."
echo "----------------------------------------"

# Test baseline models
for exp in "${main_experiments[@]}"; do
    for seed in ${seeds[@]}; do
        exp_name="${exp}-seed${seed}"
        test_name="${exp_name}-test"
        
        echo "[$(date +'%Y-%m-%d %H:%M:%S')] Testing ${exp_name}..."
        python run_exp.py ${test_name} \
            --test \
            --from_exp ${exp_name} \
            --throw_exception_if_run_exists False \
            --remove_if_run_exists True
    done
done

echo ""
echo "Testing TEMPORAL ADAPTER models..."
echo "----------------------------------------"

# Test temporal adapter models
for exp in "${main_experiments[@]}"; do
    for seed in ${seeds[@]}; do
        exp_name="${exp}-seed${seed}"
        test_name="${exp_name}-temporal-test"
        
        echo "[$(date +'%Y-%m-%d %H:%M:%S')] Testing ${exp_name} (temporal)..."
        python run_exp.py ${test_name} \
            --test \
            --from_exp ${exp_name} \
            --use_temporal_adapter True \
            --throw_exception_if_run_exists False \
            --remove_if_run_exists True
    done
done

echo ""
echo "=========================================="
echo "All test phases completed!"
echo "=========================================="
