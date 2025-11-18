#!/usr/bin/env python3
"""analyze_results.py
Parse a run's results.csv and generate a compact training dashboard image (losses, P/R, mAP curves).

Usage:
    python yolo/analyze_results.py --results runs/detect/<run>/results.csv --output runs/detect/<run>/plots

Notes:
    - Expects Ultralytics-style results.csv columns.
    - Saves 'training_analysis.png' under the provided output directory.
"""
import pandas as pd  # dependency declared in requirements.txt
import matplotlib.pyplot as plt  # plotting library
from pathlib import Path

def plot_training_curves(results_csv: Path, output_dir: Path):
    """Plot training metrics over epochs and save a single summary image."""
    df = pd.read_csv(results_csv)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot losses
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss')
    axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Box Loss')
    axes[0, 0].legend()
    axes[0, 0].set_title('Localization Loss')
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train Cls Loss')
    axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val Cls Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Classification Loss')
    axes[0, 1].legend()
    axes[0, 1].set_title('Classification Loss')
    axes[0, 1].grid(True)
    
    # Plot metrics
    axes[1, 0].plot(df['epoch'], df['metrics/precision(B)'], label='Precision')
    axes[1, 0].plot(df['epoch'], df['metrics/recall(B)'], label='Recall')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].set_title('Precision & Recall')
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50')
    axes[1, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('mAP')
    axes[1, 1].legend()
    axes[1, 1].set_title('Mean Average Precision')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    output_path = output_dir / 'training_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {output_path}")
    
    # Print summary statistics (best vs final epoch)
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    best_epoch = df.loc[df['metrics/mAP50(B)'].idxmax()]
    print(f"\nBest Epoch: {int(best_epoch['epoch'])}")
    print(f"Best mAP50: {best_epoch['metrics/mAP50(B)']:.4f}")
    print(f"Best mAP50-95: {best_epoch['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision: {best_epoch['metrics/precision(B)']:.4f}")
    print(f"Recall: {best_epoch['metrics/recall(B)']:.4f}")
    print(f"\nFinal Epoch: {int(df.iloc[-1]['epoch'])}")
    print(f"Final mAP50: {df.iloc[-1]['metrics/mAP50(B)']:.4f}")
    print(f"Final Precision: {df.iloc[-1]['metrics/precision(B)']:.4f}")
    print(f"Final Recall: {df.iloc[-1]['metrics/recall(B)']:.4f}")
    print("="*50)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, 
                       default=Path(__file__).parents[1] / 'runs/detect/acp-pro/results.csv',
                       help='Path to results.csv')
    parser.add_argument('--output', type=Path,
                       default=Path(__file__).parents[1] / 'runs/detect/acp-pro',
                       help='Output directory for plots')
    args = parser.parse_args()
    
    plot_training_curves(args.results, args.output)
