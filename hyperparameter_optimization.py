"""
Advanced hyperparameter optimization script for Fashion-MNIST.
Systematic approach to finding optimal hyperparameters.
"""

import torch
import torchvision
import json
from datetime import datetime
from pathlib import Path
from submission.fashion_model import Net
from submission.fashion_training import get_transforms
from submission import engine
from torch.optim.lr_scheduler import OneCycleLR


class HyperparameterOptimizer:
    """Systematic hyperparameter optimization"""

    def __init__(self, log_dir='optimization_logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.results = []

    def train_with_config(self, config, n_epochs=20, verbose=True):
        """
        Train model with given configuration and return validation accuracy.

        Args:
            config: Dictionary with hyperparameters
            n_epochs: Number of epochs to train
            verbose: Whether to print progress

        Returns:
            best_val_acc: Best validation accuracy achieved
            final_params: Final model parameters
        """
        if verbose:
            print(f"\n{'=' * 70}")
            print(f"Testing configuration:")
            for key, value in config.items():
                print(f"  {key}: {value}")
            print(f"{'=' * 70}")

        # Device setup with verbose GPU info
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if verbose:
            if torch.cuda.is_available():
                print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
                print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            else:
                print("⚠ Warning: CUDA not available, using CPU")
                print("  Training will be significantly slower!")
            print()

        # Load data
        train_dataset = torchvision.datasets.FashionMNIST(
            root='./data',
            train=True,
            download=True,
            transform=get_transforms(mode='train')
        )

        # Split data
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_data, val_data = torch.utils.data.random_split(
            train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

        # Data loaders with GPU optimization
        use_cuda = device.type == 'cuda'
        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=0,  # Windows compatibility
            pin_memory=use_cuda  # Speed up GPU transfer
        )

        val_loader = torch.utils.data.DataLoader(
            val_data,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda
        )

        # Initialize model
        model = Net(num_classes=10, dropout_rate=config['dropout_rate'])
        model.to(device)

        # Loss and optimizer
        criterion = torch.nn.CrossEntropyLoss().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )

        # Scheduler
        scheduler = OneCycleLR(
            optimizer,
            max_lr=config['learning_rate'],
            epochs=n_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=config.get('pct_start', 0.3),
            anneal_strategy='cos'
        )

        # Training loop
        best_val_acc = 0.0
        best_state = None
        patience = 5
        patience_counter = 0

        for epoch in range(n_epochs):
            train_loss = engine.train(model, train_loader, criterion,
                                      optimizer, device, scheduler)
            val_loss, val_acc = engine.eval(model, val_loader, criterion, device)

            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch + 1}/{n_epochs}] "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

        if verbose:
            print(f"Best validation accuracy: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")

        return best_val_acc, best_state

    def grid_search(self, param_grid, n_epochs=20):
        """
        Perform grid search over parameter combinations.

        Args:
            param_grid: Dictionary of lists of parameters to try
            n_epochs: Number of epochs per configuration
        """
        print("=" * 70)
        print("GRID SEARCH OPTIMIZATION")
        print("=" * 70)

        import itertools

        # Generate all combinations
        keys = param_grid.keys()
        values = param_grid.values()
        combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

        print(f"\nTesting {len(combinations)} configurations...\n")

        for i, config in enumerate(combinations, 1):
            print(f"\nConfiguration {i}/{len(combinations)}")

            try:
                val_acc, _ = self.train_with_config(config, n_epochs=n_epochs)

                result = {
                    'config': config,
                    'val_acc': val_acc,
                    'timestamp': datetime.now().isoformat()
                }
                self.results.append(result)

            except Exception as e:
                print(f"Error with configuration {config}: {e}")
                continue

        self._print_results()
        self._save_results('grid_search')

        return self._get_best_config()

    def random_search(self, param_ranges, n_trials=15, n_epochs=20):
        """
        Random search over parameter ranges.

        Args:
            param_ranges: Dictionary with parameter ranges
            n_trials: Number of random configurations to try
            n_epochs: Number of epochs per configuration
        """
        print("=" * 70)
        print("RANDOM SEARCH OPTIMIZATION")
        print("=" * 70)
        print(f"\nTesting {n_trials} random configurations...\n")

        import random

        for trial in range(n_trials):
            print(f"\nTrial {trial + 1}/{n_trials}")

            # Sample random configuration
            config = {}
            for param, (low, high, scale) in param_ranges.items():
                if scale == 'log':
                    import math
                    log_low, log_high = math.log10(low), math.log10(high)
                    config[param] = 10 ** random.uniform(log_low, log_high)
                elif scale == 'linear':
                    config[param] = random.uniform(low, high)
                elif scale == 'int':
                    config[param] = random.randint(int(low), int(high))

            try:
                val_acc, _ = self.train_with_config(config, n_epochs=n_epochs)

                result = {
                    'config': config,
                    'val_acc': val_acc,
                    'timestamp': datetime.now().isoformat()
                }
                self.results.append(result)

            except Exception as e:
                print(f"Error with configuration {config}: {e}")
                continue

        self._print_results()
        self._save_results('random_search')

        return self._get_best_config()

    def focused_search(self, base_config, param_to_tune, values, n_epochs=25):
        """
        Test variations of a single parameter around a base configuration.

        Args:
            base_config: Base configuration dictionary
            param_to_tune: Name of parameter to vary
            values: List of values to test
            n_epochs: Number of epochs per configuration
        """
        print("=" * 70)
        print(f"FOCUSED SEARCH: {param_to_tune.upper()}")
        print("=" * 70)
        print(f"\nBase configuration:")
        for key, value in base_config.items():
            print(f"  {key}: {value}")
        print(f"\nTesting {len(values)} values for {param_to_tune}...\n")

        for value in values:
            config = base_config.copy()
            config[param_to_tune] = value

            print(f"\nTesting {param_to_tune} = {value}")

            try:
                val_acc, _ = self.train_with_config(config, n_epochs=n_epochs)

                result = {
                    'config': config,
                    'val_acc': val_acc,
                    'param_tuned': param_to_tune,
                    'timestamp': datetime.now().isoformat()
                }
                self.results.append(result)

            except Exception as e:
                print(f"Error: {e}")
                continue

        self._print_results()
        self._save_results(f'focused_{param_to_tune}')

        return self._get_best_config()

    def _print_results(self):
        """Print sorted results"""
        print("\n" + "=" * 70)
        print("OPTIMIZATION RESULTS (sorted by accuracy)")
        print("=" * 70)

        sorted_results = sorted(self.results, key=lambda x: x['val_acc'], reverse=True)

        for i, result in enumerate(sorted_results[:10], 1):  # Top 10
            print(f"\n{i}. Accuracy: {result['val_acc']:.4f} ({result['val_acc'] * 100:.2f}%)")
            for key, value in result['config'].items():
                if isinstance(value, float):
                    print(f"   {key}: {value:.6f}")
                else:
                    print(f"   {key}: {value}")

    def _save_results(self, search_type):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.log_dir / f'{search_type}_{timestamp}.json'

        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to {filename}")

    def _get_best_config(self):
        """Get best configuration from results"""
        if not self.results:
            return None

        best = max(self.results, key=lambda x: x['val_acc'])

        print("\n" + "=" * 70)
        print("BEST CONFIGURATION FOUND")
        print("=" * 70)
        print(f"Validation Accuracy: {best['val_acc']:.4f} ({best['val_acc'] * 100:.2f}%)")
        print("\nConfiguration:")
        for key, value in best['config'].items():
            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")
            else:
                print(f"  {key}: {value}")
        print("=" * 70)

        return best['config']


# =============================================================================
# OPTIMIZATION STRATEGIES
# =============================================================================

def strategy_1_coarse_grid():
    """
    Strategy 1: Coarse grid search over key parameters.
    Quick exploration of parameter space.
    Reduced to 18 configurations for faster execution (~30 min).
    """
    optimizer = HyperparameterOptimizer()

    # Reduced grid: 2x3x3x1 = 18 configurations
    param_grid = {
        'learning_rate': [0.001, 0.0015],  # Focus around current best
        'batch_size': [96, 128, 160],
        'dropout_rate': [0.25, 0.3, 0.35],
        'weight_decay': [1e-4],  # Keep current value
        'pct_start': [0.3]
    }

    best_config = optimizer.grid_search(param_grid, n_epochs=20)
    return best_config


def strategy_2_focused_refinement(base_config):
    """
    Strategy 2: Focused search around promising configuration.
    Fine-tune individual parameters.
    """
    optimizer = HyperparameterOptimizer()

    # Test learning rates around best value
    print("\nPhase 1: Refining learning rate...")
    lr_base = base_config['learning_rate']
    lr_values = [lr_base * 0.7, lr_base * 0.85, lr_base, lr_base * 1.15, lr_base * 1.3]
    config1 = optimizer.focused_search(base_config, 'learning_rate', lr_values, n_epochs=25)

    # Test dropout rates
    print("\nPhase 2: Refining dropout rate...")
    dropout_values = [0.2, 0.25, 0.3, 0.35, 0.4]
    config2 = optimizer.focused_search(config1, 'dropout_rate', dropout_values, n_epochs=25)

    return config2


def strategy_3_random_exploration():
    """
    Strategy 3: Random search for discovering unexpected good configurations.
    """
    optimizer = HyperparameterOptimizer()

    param_ranges = {
        'learning_rate': (0.0003, 0.003, 'log'),
        'batch_size': (64, 192, 'int'),
        'dropout_rate': (0.15, 0.45, 'linear'),
        'weight_decay': (1e-5, 5e-4, 'log'),
        'pct_start': (0.2, 0.4, 'linear')
    }

    best_config = optimizer.random_search(param_ranges, n_trials=20, n_epochs=20)
    return best_config


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════════════╗
║        HYPERPARAMETER OPTIMIZATION FOR FASHION-MNIST              ║
║                                                                    ║
║  Current baseline: 91.03% test accuracy                          ║
║  Target: Improve accuracy while staying under 100K parameters    ║
╚════════════════════════════════════════════════════════════════════╝
    """)

    # Choose optimization strategy
    print("Select optimization strategy:")
    print("  1. Coarse Grid Search (18 configs, ~30 min)")
    print("  2. Focused Refinement (10 configs, ~25 min)")
    print("  3. Random Exploration (20 configs, ~40 min)")
    print("  4. Full Pipeline (comprehensive, all strategies)")
    print("  5. Quick Test (FASTEST - 6 configs, ~12 min)")

    choice = input("\nEnter choice (1-5): ").strip()

    if choice == '1':
        print("\n🔍 Starting Coarse Grid Search...")
        best_config = strategy_1_coarse_grid()

    elif choice == '2':
        print("\n📍 Starting Focused Refinement...")
        print("Using current best as baseline...")
        baseline = {
            'learning_rate': 0.001,
            'batch_size': 128,
            'dropout_rate': 0.3,
            'weight_decay': 1e-4,
            'pct_start': 0.3
        }
        best_config = strategy_2_focused_refinement(baseline)

    elif choice == '3':
        print("\n🎲 Starting Random Exploration...")
        best_config = strategy_3_random_exploration()

    elif choice == '4':
        print("\n🚀 Starting Full Pipeline...")
        print("\nPhase 1: Coarse Grid Search")
        config1 = strategy_1_coarse_grid()

        print("\n\nPhase 2: Focused Refinement")
        config2 = strategy_2_focused_refinement(config1)

        print("\n\nPhase 3: Random Exploration")
        config3 = strategy_3_random_exploration()

        best_config = config2  # Usually focused refinement gives best results

    elif choice == '5':
        print("\n⚡ Starting Quick Test...")
        optimizer = HyperparameterOptimizer()

        # Test only the most promising variations
        param_grid = {
            'learning_rate': [0.001, 0.0015],
            'batch_size': [128, 160],
            'dropout_rate': [0.3],
            'weight_decay': [1e-4, 1.5e-4],
            'pct_start': [0.3]
        }

        best_config = optimizer.grid_search(param_grid, n_epochs=18)

    else:
        print("Invalid choice. Using Strategy 5 (Quick Test).")
        optimizer = HyperparameterOptimizer()
        param_grid = {
            'learning_rate': [0.001, 0.0015],
            'batch_size': [128, 160],
            'dropout_rate': [0.3],
            'weight_decay': [1e-4, 1.5e-4],
            'pct_start': [0.3]
        }
        best_config = optimizer.grid_search(param_grid, n_epochs=18)

    print("\n" + "=" * 70)
    print("🎉 OPTIMIZATION COMPLETE!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Test the best configuration on full training (30 epochs)")
    print("  2. Update train_final_model.py with optimal hyperparameters")
    print("  3. Run final training and evaluation")
    print("=" * 70)