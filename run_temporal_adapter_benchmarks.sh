#!/usr/bin/env bash
# run_temporal_adapter_benchmarks.sh
# Script to run all experiments with temporal adapter enabled

set -e  # Exit on error

echo "=========================================="
echo "Running TEMPORAL ADAPTER Benchmarks"
echo "=========================================="
echo ""

# Seeds to run
seeds=(0 1 2 3 4)

# Temporal adapter configuration
TEMPORAL_TYPE="transformer"  # or "mamba"
NUM_FRAMES=16  # or 32
NUM_LAYERS=2
NUM_HEADS=8

echo "Configuration:"
echo "  - Adapter Type: ${TEMPORAL_TYPE}"
echo "  - Num Frames: ${NUM_FRAMES}"
echo "  - Num Layers: ${NUM_LAYERS}"
echo "  - Num Heads: ${NUM_HEADS}"
echo ""

echo "Running CLIP experiments with Temporal Adapter..."
echo "----------------------------------------"

# CLIP experiments with temporal adapter
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-Baseline-seed${seed} (temporal)..."
    python run_exp.py wacv-Baseline-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN-seed${seed} (temporal)..."
    python run_exp.py wacv-LN-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN+L2-seed${seed} (temporal)..."
    python run_exp.py wacv-LN+L2-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN+L2+UnAl-seed${seed} (temporal)..."
    python run_exp.py wacv-LN+L2+UnAl-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "Running Perception Encoder experiments with Temporal Adapter..."
echo "----------------------------------------"

# PE experiments with temporal adapter
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-Baseline-seed${seed} (temporal)..."
    python run_exp.py wacv-PE_L-Baseline-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN-seed${seed} (temporal)..."
    python run_exp.py wacv-PE_L-LN-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN+L2-seed${seed} (temporal)..."
    python run_exp.py wacv-PE_L-LN+L2-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN+L2+UnAl-seed${seed} (temporal)..."
    python run_exp.py wacv-PE_L-LN+L2+UnAl-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "Running DINOv3 experiments with Temporal Adapter..."
echo "----------------------------------------"

# DINOv3 experiments with temporal adapter
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-Baseline-seed${seed} (temporal)..."
    python run_exp.py wacv-DINOv3L-Baseline-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN-seed${seed} (temporal)..."
    python run_exp.py wacv-DINOv3L-LN-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN+L2-seed${seed} (temporal)..."
    python run_exp.py wacv-DINOv3L-LN+L2-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN+L2+UnAl-seed${seed} (temporal)..."
    python run_exp.py wacv-DINOv3L-LN+L2+UnAl-seed${seed} \
        --use_temporal_adapter True \
        --temporal_adapter_type ${TEMPORAL_TYPE} \
        --temporal_num_frames ${NUM_FRAMES} \
        --temporal_num_layers ${NUM_LAYERS} \
        --temporal_num_heads ${NUM_HEADS} \
        --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "=========================================="
echo "All temporal adapter experiments completed!"
echo "=========================================="
