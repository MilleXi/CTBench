import yaml
import sys
from typing import Dict, Any

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def main():
    """Main function to run either or both strategies based on configuration."""
    # Load configuration
    config = load_config("config/config.yaml")
    
    print("=== Unified Trading Strategy Runner ===")
    print(f"Model: {config['model']['name']}")
    print(f"Data path: {config['data']['data_path']}")
    print(f"Date range: {config['data']['start_date']} to {config['data']['end_date']}")
    print(f"CUDA: {'Enabled' if config['cuda']['use_cuda'] else 'Disabled'}")
    if config['cuda']['use_cuda']:
        print(f"CUDA Device: {config['cuda']['device_id']}")
    print("========================================")
    
    # Check which strategies to run
    run_statistical_arbitrage = config.get('statistical_arbitrage', {}).get('do_statistical_arbitrage', False)
    run_predictive_utility = config.get('predictive_utility', {}).get('do_predictive_utility', False)
    run_evaluation = config.get('evaluation', {}).get('do_evaluation', False)
    
    if not run_statistical_arbitrage and not run_predictive_utility:
        print("Warning: Neither statistical_arbitrage nor predictive_utility is enabled in config.")
        print("Please set do_statistical_arbitrage: True or do_predictive_utility: True")
        if not run_evaluation:
            return

    
    # Run Predictive Utility Strategy
    if run_predictive_utility:
        print("\n=== Running Predictive Utility Strategy ===")
        print(f"Trading strategy: {config['predictive_utility']['strategy']}")
        print("=" * 48)
        
        try:
            # Import and run predictive utility backtest
            from src.predictive_utility import backtest as predictive_backtest
            
            # Create config for predictive utility
            pred_config = {
                'api': config['api'],
                'data': config['data'],
                'model': config['model'],
                'cuda': config['cuda'],
                'trading': {
                    'strategy': config['predictive_utility']['strategy']
                }
            }
            
            predictive_backtest(pred_config)
            print("Predictive Utility Strategy completed successfully.")
            
        except ImportError as e:
            print(f"Error importing predictive utility module: {e}")
        except Exception as e:
            print(f"Error running predictive utility strategy: {e}")
    
        
    # Run Statistical Arbitrage Strategy
    if run_statistical_arbitrage:
        print("\n=== Running Statistical Arbitrage Strategy ===")
        print(f"Trading fee: {'0.0003' if config['statistical_arbitrage']['use_fee'] else '0 (no fee)'}")
        print("=" * 50)
        
        try:
            # Import and run statistical arbitrage backtest
            from src.statistical_arbitrage import backtest as statistical_backtest
            
            # Create config for statistical arbitrage
            stat_config = {
                'api': config['api'],
                'data': config['data'],
                'model': config['model'],
                'cuda': config['cuda'],
                'trading': {
                    'use_fee': config['statistical_arbitrage']['use_fee']
                }
            }
            
            statistical_backtest(stat_config)
            print("Statistical Arbitrage Strategy completed successfully.")
            
        except ImportError as e:
            print(f"Error importing statistical arbitrage module: {e}")
        except Exception as e:
            print(f"Error running statistical arbitrage strategy: {e}")

    # Run Evaluation if enabled
    if run_evaluation:
        print("\n=== Running Strategy Evaluation ===")
        print(f"Evaluation mode: {'Yearly' if config['evaluation'].get('evaluate_by_year', False) else 'Full Period'}")
        print(f"Alpha level: {config['evaluation'].get('alpha', 0.05)}")
        print(f"Trading frequency: {config['evaluation'].get('trading_frequency', 'hourly')}")
        print("=" * 40)
        
        try:
            # Import evaluation functions
            from src.evaluate import evaluate_full_period, evaluate_by_year, evaluate_xgboost_predictions
            
            # Check evaluation mode
            evaluate_by_year_flag = config['evaluation'].get('evaluate_by_year', False)
            
            if evaluate_by_year_flag:
                # Run yearly evaluation
                evaluate_by_year(config)
            else:
                # Run full period evaluation
                evaluate_full_period(config)
            
            print("Strategy Evaluation completed successfully.")
            
            # Additional XGBoost evaluation for predictive utility strategy
            # This will run regardless of whether predictive_utility was run in this session
            # as it evaluates existing prediction files
            try:
                print("\n=== Running XGBoost Predictions Evaluation ===")
                evaluate_xgboost_predictions(config)
                print("XGBoost Predictions Evaluation completed successfully.")
                
            except Exception as e:
                print(f"Error running XGBoost predictions evaluation: {e}")
                print("This is normal if no XGBoost prediction files exist.")
            
        except ImportError as e:
            print(f"Error importing evaluation module: {e}")
            print("Make sure the src.evaluate module is available.")
        except Exception as e:
            print(f"Error running strategy evaluation: {e}")

    print("\n=== All Selected Operations Completed ===")

if __name__ == "__main__":
    main()