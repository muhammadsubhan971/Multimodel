"""
Experiment runner for Multimodal Sequential Story Reasoning.
Automates training and comparison of baseline vs cross-attention models.
"""

import subprocess
import sys
from pathlib import Path
import time
import json
from datetime import datetime


def run_command(cmd: list, description: str):
    """Run a shell command and print output."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, capture_output=True, text=True, bufsize=1)
    
    # Print stdout as it comes
    if result.stdout:
        for line in result.stdout.split('\n'):
            if line.strip():
                print(line)
    
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed with exit code {result.returncode}")
        return False
    
    print(f"\n[SUCCESS] {description} completed successfully")
    return True


def run_full_experiment(
    metadata_path: str = r"D:\multimodel\dataset\metadata.jsonl",
    output_base: str = "outputs/experiments",
    sequence_length: int = 3,
    batch_size: int = 4,
    epochs: int = 10,  # Reduced from 20 to 10 for faster results
    learning_rate: float = 1e-4,
    subset_ratio: float = 0.15,  # Use 15% of dataset for ~42 min/epoch
):
    """
    Run complete experiment pipeline:
    1. Train cross-attention model
    2. Train baseline model
    3. Compare models
    """
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = Path(output_base) / timestamp
    output_base.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("MULTIMODAL SEQUENTIAL STORY REASONING - FULL EXPERIMENT")
    print("="*60)
    print(f"Timestamp: {timestamp}")
    print(f"Output Base: {output_base}")
    print(f"Metadata: {metadata_path}")
    print(f"Sequence Length: {sequence_length}")
    print(f"Batch Size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Learning Rate: {learning_rate}")
    
    # Paths
    cross_attention_dir = output_base / "cross_attention"
    baseline_dir = output_base / "baseline"
    comparison_dir = output_base / "comparison"
    
    cross_attention_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'timestamp': timestamp,
        'config': {
            'metadata_path': metadata_path,
            'sequence_length': sequence_length,
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
        },
        'outputs': {
            'cross_attention': str(cross_attention_dir),
            'baseline': str(baseline_dir),
            'comparison': str(comparison_dir),
        },
        'status': {},
    }
    
    # 1. Train Cross-Attention Model
    print("\n")
    print("+" + "="*58 + "+")
    print("|" + " "*15 + "PHASE 1: TRAINING CROSS-ATTENTION" + " "*10 + "|")
    print("|" + " "*18 + "MODEL (INNOVATIVE)" + " "*20 + "|")
    print("+" + "="*58 + "+")
    
    cmd = [
        sys.executable, "train.py",
        "--metadata", metadata_path,
        "--output", str(cross_attention_dir),
        "--sequence_length", str(sequence_length),
        "--batch_size", str(batch_size),
        "--epochs", str(epochs),
        "--lr", str(learning_rate),
        "--fusion_type", "cross_attention",
        "--subset", str(subset_ratio),
    ]
    
    start_time = time.time()
    success = run_command(cmd, "Cross-Attention Training")
    results['status']['cross_attention'] = 'success' if success else 'failed'
    results['timing'] = {
        'cross_attention': time.time() - start_time
    }
    
    if not success:
        print("\n[WARNING] Cross-attention training failed. Skipping to baseline...")
    
    # 2. Train Baseline Model
    print("\n")
    print("+" + "="*58 + "+")
    print("|" + " "*15 + "PHASE 2: TRAINING BASELINE MODEL" + " "*12 + "|")
    print("|" + " "*18 + "(CONCATENATION)" + " "*23 + "|")
    print("+" + "="*58 + "+")
    
    cmd = [
        sys.executable, "train.py",
        "--metadata", metadata_path,
        "--output", str(baseline_dir),
        "--sequence_length", str(sequence_length),
        "--batch_size", str(batch_size),
        "--epochs", str(epochs),
        "--lr", str(learning_rate),
        "--fusion_type", "concat",
        "--subset", str(subset_ratio),
    ]
    
    start_time = time.time()
    success = run_command(cmd, "Baseline Training")
    results['status']['baseline'] = 'success' if success else 'failed'
    results['timing']['baseline'] = time.time() - start_time
    
    if not success:
        print("\n[WARNING] Baseline training failed. Skipping comparison...")
        # Save partial results
        with open(output_base / 'experiment_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        return results
    
    # 3. Compare Models
    print("\n")
    print("+" + "="*58 + "+")
    print("|" + " "*18 + "PHASE 3: MODEL COMPARISON" + " "*15 + "|")
    print("+" + "="*58 + "+")
    
    cross_attention_ckpt = cross_attention_dir / "best_checkpoint.pth"
    baseline_ckpt = baseline_dir / "best_checkpoint.pth"
    
    if not cross_attention_ckpt.exists():
        print(f"⚠️ Cross-attention checkpoint not found: {cross_attention_ckpt}")
        cross_attention_ckpt = cross_attention_dir / "final_checkpoint.pth"
    
    if not baseline_ckpt.exists():
        print(f"⚠️ Baseline checkpoint not found: {baseline_ckpt}")
        baseline_ckpt = baseline_dir / "final_checkpoint.pth"
    
    cmd = [
        sys.executable, "evaluate.py",
        "--mode", "compare",
        "--metadata", metadata_path,
        "--cross_attention_ckpt", str(cross_attention_ckpt),
        "--baseline_ckpt", str(baseline_ckpt),
        "--output", str(comparison_dir),
        "--sequence_length", str(sequence_length),
        "--batch_size", str(batch_size),
    ]
    
    start_time = time.time()
    success = run_command(cmd, "Model Comparison")
    results['status']['comparison'] = 'success' if success else 'failed'
    results['timing']['comparison'] = time.time() - start_time
    
    # Save final results
    results['timing']['total'] = time.time() - start_time
    results['status']['overall'] = 'success' if success else 'partial'
    
    with open(output_base / 'experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n")
    print("+" + "="*58 + "+")
    print("|" + " "*20 + "EXPERIMENT COMPLETE" + " "*17 + "|")
    print("+" + "="*58 + "+")
    print(f"\nResults saved to: {output_base}")
    print(f"Comparison summary: {comparison_dir / 'summary.txt'}")

    # Print summary
    summary_file = comparison_dir / 'summary.txt'
    if summary_file.exists():
        print("\n")
        print("+" + "="*58 + "+")
        print("|" + " "*20 + "COMPARISON SUMMARY" + " "*20 + "|")
        print("+" + "="*58 + "+")
        with open(summary_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # Print with indentation
            for line in content.split('\n'):
                if line.strip():
                    print(f"  {line}")
                else:
                    print()

    return results


def run_quick_test(
    metadata_path: str = r"D:\multimodel\dataset\metadata.jsonl",
    sequence_length: int = 2,
    batch_size: int = 2,
    epochs: int = 1,  # Just 1 epoch for fastest verification
):
    """
    Run a quick test with minimal data to verify everything works.
    """
    print("\n")
    print("+" + "="*58 + "+")
    print("|" + " "*22 + "QUICK TEST MODE" + " "*21 + "|")
    print("+" + "="*58 + "+")
    print("\nRunning minimal test to verify setup...")
    print(f"Configuration: {epochs} epochs, batch_size={batch_size}, sequence_length={sequence_length}")
    
    output_dir = Path("outputs/quick_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable, "train.py",
        "--metadata", metadata_path,
        "--output", str(output_dir),
        "--sequence_length", str(sequence_length),
        "--batch_size", str(batch_size),
        "--epochs", str(epochs),
        "--lr", "1e-3",
        "--fusion_type", "cross_attention",
    ]
    
    success = run_command(cmd, "Quick Test Training")
    
    if success:
        print("\n")
        print("+" + "="*58 + "+")
        print("|" + " "*20 + "[SUCCESS] QUICK TEST PASSED!" + " "*10 + "|")
        print("|" + " "*12 + "System is ready for full experiments" + " "*10 + "|")
        print("+" + "="*58 + "+")
    else:
        print("\n")
        print("+" + "="*58 + "+")
        print("|" + " "*20 + "[FAILED] QUICK TEST FAILED" + " "*10 + "|")
        print("|" + " "*15 + "Check configuration and dependencies" + " "*7 + "|")
        print("+" + "="*58 + "+")
    
    return success


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Experiment Runner")
    parser.add_argument("--mode", type=str, default="full", 
                       choices=["full", "quick", "cross_attention", "baseline"])
    parser.add_argument("--metadata", type=str, 
                       default=r"D:\multimodel\dataset\metadata.jsonl")
    parser.add_argument("--sequence_length", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="outputs/experiments")
    
    args = parser.parse_args()
    
    if args.mode == "full":
        results = run_full_experiment(
            metadata_path=args.metadata,
            sequence_length=args.sequence_length,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.lr,
            output_base=args.output,
        )
    elif args.mode == "quick":
        success = run_quick_test(
            metadata_path=args.metadata,
            sequence_length=min(args.sequence_length, 2),
            batch_size=min(args.batch_size, 2),
            epochs=min(args.epochs, 2),
        )
    elif args.mode == "cross_attention":
        run_command([
            sys.executable, "train.py",
            "--metadata", args.metadata,
            "--output", f"{args.output}/cross_attention",
            "--sequence_length", str(args.sequence_length),
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--fusion_type", "cross_attention",
        ], "Cross-Attention Training")
    elif args.mode == "baseline":
        run_command([
            sys.executable, "train.py",
            "--metadata", args.metadata,
            "--output", f"{args.output}/baseline",
            "--sequence_length", str(args.sequence_length),
            "--batch_size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--fusion_type", "concat",
        ], "Baseline Training")
