#!/usr/bin/env bash
# run_baseline_benchmarks.sh
# Script to run all baseline experiments (without temporal adapter)

set -e  # Exit on error

echo "=========================================="
echo "Running BASELINE Benchmarks"
echo "=========================================="
echo ""

# Seeds to run
seeds=(0 1 2 3 4)

echo "Running CLIP baseline experiments..."
echo "----------------------------------------"

# CLIP experiments
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-Baseline-seed${seed}..."
    python run_exp.py wacv-Baseline-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN-seed${seed}..."
    python run_exp.py wacv-LN-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN+L2-seed${seed}..."
    python run_exp.py wacv-LN+L2-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-LN+L2+UnAl-seed${seed}..."
    python run_exp.py wacv-LN+L2+UnAl-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "Running Perception Encoder baseline experiments..."
echo "----------------------------------------"

# PE experiments
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-Baseline-seed${seed}..."
    python run_exp.py wacv-PE_L-Baseline-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN-seed${seed}..."
    python run_exp.py wacv-PE_L-LN-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN+L2-seed${seed}..."
    python run_exp.py wacv-PE_L-LN+L2-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-PE_L-LN+L2+UnAl-seed${seed}..."
    python run_exp.py wacv-PE_L-LN+L2+UnAl-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "Running DINOv3 baseline experiments..."
echo "----------------------------------------"

# DINOv3 experiments
for seed in ${seeds[@]}; do
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-Baseline-seed${seed}..."
    python run_exp.py wacv-DINOv3L-Baseline-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN-seed${seed}..."
    python run_exp.py wacv-DINOv3L-LN-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN+L2-seed${seed}..."
    python run_exp.py wacv-DINOv3L-LN+L2-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
    
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running wacv-DINOv3L-LN+L2+UnAl-seed${seed}..."
    python run_exp.py wacv-DINOv3L-LN+L2+UnAl-seed${seed} --throw_exception_if_run_exists False --remove_if_run_exists True
done

echo ""
echo "=========================================="
echo "All baseline experiments completed!"
echo "=========================================="
