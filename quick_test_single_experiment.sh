#!/usr/bin/env bash
# quick_test_single_experiment.sh
# Quick test script to run a single experiment (baseline and temporal)

set -e  # Exit on error

EXP_NAME="wacv-LN+L2+UnAl-seed0"

echo "=========================================="
echo "Quick Test: ${EXP_NAME}"
echo "=========================================="
echo ""

echo "1. Running BASELINE (without temporal adapter)..."
python run_exp.py ${EXP_NAME} \
    --throw_exception_if_run_exists False \
    --remove_if_run_exists True

echo ""
echo "2. Running with TEMPORAL ADAPTER..."
python run_exp.py ${EXP_NAME} \
    --use_temporal_adapter True \
    --temporal_adapter_type transformer \
    --temporal_num_frames 16 \
    --temporal_num_layers 2 \
    --temporal_num_heads 8 \
    --throw_exception_if_run_exists False \
    --remove_if_run_exists True

echo ""
echo "3. Testing BASELINE model..."
python run_exp.py ${EXP_NAME}-test \
    --test \
    --from_exp ${EXP_NAME} \
    --throw_exception_if_run_exists False

echo ""
echo "4. Testing TEMPORAL ADAPTER model..."
python run_exp.py ${EXP_NAME}-temporal-test \
    --test \
    --from_exp ${EXP_NAME} \
    --use_temporal_adapter True \
    --throw_exception_if_run_exists False

echo ""
echo "=========================================="
echo "Quick test completed!"
echo "=========================================="
echo ""
echo "Results saved in:"
echo "  - Baseline: runs/rebuttal/${EXP_NAME}/"
echo "  - Temporal: runs/rebuttal/${EXP_NAME}/ (with temporal adapter)"
echo ""
