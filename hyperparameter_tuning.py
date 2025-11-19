"""
Hyperparameter tuning script for Fashion-MNIST classification.

This script helps you find the best hyperparameters using cross-validation.
"""

import torch
from submission.fashion_training import cross_validate, load_training_data
import itertools


def grid_search():
    """
    Perform grid search over hyperparameters.
    
    Searches over:
    - Learning rates: [0.0005, 0.001, 0.002]
    - Batch sizes: [64, 128, 256]
    - Dropout rates: [0.2, 0.3, 0.4]
    """
    print("="*70)
    print("HYPERPARAMETER GRID SEARCH")
    print("="*70)
    
    # Define hyperparameter grid
    learning_rates = [0.0005, 0.001, 0.002]
    batch_sizes = [64, 128, 256]
    # Note: dropout_rate needs to be set in the model, so we'll test separately
    
    results = []
    best_acc = 0.0
    best_params = {}
    
    # Grid search
    for lr, bs in itertools.product(learning_rates, batch_sizes):
        print(f"\n{'='*70}")
        print(f"Testing: LR={lr}, Batch Size={bs}")
        print(f"{'='*70}")
        
        try:
            mean_acc, std_acc = cross_validate(
                k_folds=3,  # Use 3 folds for faster tuning
                n_epochs=15,
                batch_size=bs,
                learning_rate=lr
            )
            
            results.append({
                'lr': lr,
                'batch_size': bs,
                'mean_acc': mean_acc,
                'std_acc': std_acc
            })
            
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_params = {'lr': lr, 'batch_size': bs}
            
        except Exception as e:
            print(f"Error with params lr={lr}, bs={bs}: {e}")
            continue
    
    # Print results
    print(f"\n{'='*70}")
    print("GRID SEARCH RESULTS")
    print(f"{'='*70}")
    print(f"{'LR':<10} {'Batch Size':<12} {'Mean Acc':<12} {'Std Acc':<12}")
    print("-"*70)
    
    for res in sorted(results, key=lambda x: x['mean_acc'], reverse=True):
        print(f"{res['lr']:<10.4f} {res['batch_size']:<12} "
              f"{res['mean_acc']:<12.4f} {res['std_acc']:<12.4f}")
    
    print(f"\n{'='*70}")
    print(f"BEST HYPERPARAMETERS:")
    print(f"  Learning Rate: {best_params['lr']}")
    print(f"  Batch Size: {best_params['batch_size']}")
    print(f"  Best CV Accuracy: {best_acc:.4f}")
    print(f"{'='*70}\n")
    
    return best_params


def quick_test():
    """
    Quick test with a few promising hyperparameter combinations.
    Faster than full grid search.
    """
    print("="*70)
    print("QUICK HYPERPARAMETER TEST")
    print("="*70)
    
    configs = [
        {'lr': 0.001, 'batch_size': 128},
        {'lr': 0.001, 'batch_size': 256},
        {'lr': 0.002, 'batch_size': 128},
    ]
    
    results = []
    for config in configs:
        print(f"\nTesting: {config}")
        mean_acc, std_acc = cross_validate(
            k_folds=3,
            n_epochs=15,
            **config
        )
        results.append({**config, 'mean_acc': mean_acc, 'std_acc': std_acc})
    
    # Print results
    print(f"\n{'='*70}")
    print("RESULTS:")
    for res in sorted(results, key=lambda x: x['mean_acc'], reverse=True):
        print(f"  LR={res['lr']}, BS={res['batch_size']}: "
              f"Acc={res['mean_acc']:.4f}±{res['std_acc']:.4f}")
    print(f"{'='*70}\n")


def analyze_learning_rate():
    """
    Test different learning rates with fixed batch size.
    """
    print("="*70)
    print("LEARNING RATE ANALYSIS")
    print("="*70)
    
    learning_rates = [0.0001, 0.0005, 0.001, 0.002, 0.005]
    batch_size = 128
    
    results = []
    for lr in learning_rates:
        print(f"\nTesting LR={lr}")
        mean_acc, std_acc = cross_validate(
            k_folds=3,
            n_epochs=12,
            batch_size=batch_size,
            learning_rate=lr
        )
        results.append({'lr': lr, 'mean_acc': mean_acc, 'std_acc': std_acc})
    
    print(f"\n{'='*70}")
    print("LEARNING RATE RESULTS:")
    print(f"{'LR':<12} {'Mean Acc':<12} {'Std Acc':<12}")
    print("-"*70)
    for res in results:
        print(f"{res['lr']:<12.5f} {res['mean_acc']:<12.4f} {res['std_acc']:<12.4f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Choose which analysis to run:
    
    # Option 1: Quick test (recommended to start)
    quick_test()
    
    # Option 2: Full grid search (time-consuming)
    # best_params = grid_search()
    
    # Option 3: Learning rate analysis
    # analyze_learning_rate()
