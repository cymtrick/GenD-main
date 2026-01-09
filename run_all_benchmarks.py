#!/usr/bin/env python3
"""
run_all_benchmarks.py
Script to run all baseline and temporal adapter experiments programmatically.
"""

import subprocess
import sys
import time
from datetime import datetime


def run_experiment(exp_name, use_temporal=False, **kwargs):
    """Run a single experiment."""
    cmd = ["python", "run_exp.py", exp_name]
    
    if use_temporal:
        cmd.extend([
            "--use_temporal_adapter", "True",
            "--temporal_adapter_type", kwargs.get("temporal_type", "transformer"),
            "--temporal_num_frames", str(kwargs.get("num_frames", 16)),
            "--temporal_num_layers", str(kwargs.get("num_layers", 2)),
            "--temporal_num_heads", str(kwargs.get("num_heads", 8)),
        ])
    
    cmd.extend([
        "--throw_exception_if_run_exists", "False",
        "--remove_if_run_exists", "True"
    ])
    
    # Add any additional kwargs
    for key, value in kwargs.items():
        if key not in ["temporal_type", "num_frames", "num_layers", "num_heads"]:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Running: {' '.join(cmd)}")
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        elapsed = time.time() - start_time
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ✓ Completed in {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ✗ Failed after {elapsed:.1f}s")
        print(f"Error: {e}")
        return False


def main():
    """Main function to run all benchmarks."""
    
    # Main experiments to run
    main_experiments = [
        "wacv-Baseline",
        "wacv-LN",
        "wacv-LN+L2",
        "wacv-LN+L2+UnAl",
        "wacv-PE_L-Baseline",
        "wacv-PE_L-LN",
        "wacv-PE_L-LN+L2",
        "wacv-PE_L-LN+L2+UnAl",
        "wacv-DINOv3L-Baseline",
        "wacv-DINOv3L-LN",
        "wacv-DINOv3L-LN+L2",
        "wacv-DINOv3L-LN+L2+UnAl",
    ]
    
    seeds = [0, 1, 2, 3, 4]
    
    # Temporal adapter configuration
    temporal_config = {
        "temporal_type": "transformer",
        "num_frames": 16,
        "num_layers": 2,
        "num_heads": 8,
    }
    
    print("=" * 70)
    print("Running ALL Benchmarks")
    print("=" * 70)
    print(f"Experiments: {len(main_experiments)}")
    print(f"Seeds per experiment: {len(seeds)}")
    print(f"Total runs (baseline): {len(main_experiments) * len(seeds)}")
    print(f"Total runs (temporal): {len(main_experiments) * len(seeds)}")
    print(f"Total runs (all): {len(main_experiments) * len(seeds) * 2}")
    print("=" * 70)
    print()
    
    # Ask for confirmation
    response = input("Do you want to proceed? (yes/no): ")
    if response.lower() not in ["yes", "y"]:
        print("Aborted.")
        sys.exit(0)
    
    failed_experiments = []
    
    # ============================================================
    # Run BASELINE experiments
    # ============================================================
    print("\n" + "=" * 70)
    print("PHASE 1: Running BASELINE experiments (without temporal adapter)")
    print("=" * 70)
    print()
    
    baseline_start = time.time()
    
    for exp in main_experiments:
        for seed in seeds:
            exp_name = f"{exp}-seed{seed}"
            success = run_experiment(exp_name, use_temporal=False)
            if not success:
                failed_experiments.append(exp_name)
                print(f"ERROR: {exp_name} failed!")
                # Continue with other experiments
                # Uncomment next line to stop on first error:
                # sys.exit(1)
    
    baseline_elapsed = time.time() - baseline_start
    print(f"\nBaseline phase completed in {baseline_elapsed/60:.1f} minutes")
    
    # ============================================================
    # Run TEMPORAL ADAPTER experiments
    # ============================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Running TEMPORAL ADAPTER experiments")
    print("=" * 70)
    print(f"Configuration: {temporal_config}")
    print()
    
    temporal_start = time.time()
    
    for exp in main_experiments:
        for seed in seeds:
            exp_name = f"{exp}-seed{seed}"
            success = run_experiment(
                exp_name, 
                use_temporal=True, 
                **temporal_config
            )
            if not success:
                failed_experiments.append(f"{exp_name}-temporal")
                print(f"ERROR: {exp_name} (temporal) failed!")
                # Continue with other experiments
    
    temporal_elapsed = time.time() - temporal_start
    print(f"\nTemporal adapter phase completed in {temporal_elapsed/60:.1f} minutes")
    
    # ============================================================
    # Summary
    # ============================================================
    total_elapsed = time.time() - baseline_start
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total time: {total_elapsed/60:.1f} minutes ({total_elapsed/3600:.2f} hours)")
    print(f"Baseline time: {baseline_elapsed/60:.1f} minutes")
    print(f"Temporal time: {temporal_elapsed/60:.1f} minutes")
    
    if failed_experiments:
        print(f"\n⚠️  {len(failed_experiments)} experiment(s) failed:")
        for exp in failed_experiments:
            print(f"  - {exp}")
        sys.exit(1)
    else:
        print("\n✓ All experiments completed successfully!")
        sys.exit(0)


if __name__ == "__main__":
    main()
