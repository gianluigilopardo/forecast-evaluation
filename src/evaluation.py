import numpy as np
from typing import Optional, Dict, Any

from .statistical_tests import diebold_mariano_test, clark_west_test, sign_test, wilcoxon_test


class Evaluation:
    """
    Forecast evaluation class for comparing model predictions.
    
    Manages the evaluation workflow: loading data, running tests, formatting output.
    
    Args:
        actual: Array of actual/realized values
        pred1: Optional array of predictions from primary model
        pred2: Optional array of predictions from baseline model
        model1_name: Name of primary model (default='Model 1')
        model2_name: Name of baseline model (default='Model 2')
    
    Example:
        >>> # Initialize with predictions
        >>> eval = Evaluation(actual, pred1, pred2, 
        ...                   model1_name='constant', model2_name='Futures')
        >>> eval.evaluate('diebold_mariano_test', h=12, loss='mse', harvey_correction=True)
        >>> 
        >>> # Or initialize with just actual, provide predictions later
        >>> eval = Evaluation(actual)
        >>> eval.evaluate('diebold_mariano_test', pred1=constant_pred, pred2=futures_pred, 
        ...               model1_name='constant', model2_name='Futures', h=12)
    """
    
    def __init__(
        self, 
        actual, 
        pred1: Optional[np.ndarray] = None, 
        pred2: Optional[np.ndarray] = None,
        model1_name: str = 'Model 1',
        model2_name: str = 'Model 2'
    ):
        self.actual = np.array(actual)
        self.pred1 = np.array(pred1) if pred1 is not None else None
        self.pred2 = np.array(pred2) if pred2 is not None else None
        
        # Validate
        if len(self.actual) == 0:
            raise ValueError("actual cannot be empty")
        
        self.model1_name = model1_name
        self.model2_name = model2_name
        self.n = len(self.actual)
        self._results = {}
    
    def _validate_predictions(self, pred1=None, pred2=None):
        """Validate and return prediction arrays."""
        # Use provided predictions or fall back to stored ones
        p1 = np.array(pred1) if pred1 is not None else self.pred1
        p2 = np.array(pred2) if pred2 is not None else self.pred2
        
        if p1 is None or p2 is None:
            raise ValueError("Both pred1 and pred2 must be provided either in __init__ or in evaluate()")
        
        if len(p1) != self.n or len(p2) != self.n:
            raise ValueError(f"Prediction lengths must match actual length ({self.n})")
        
        return p1, p2
    
    @property
    def mse1(self):
        """Mean squared error for model 1."""
        if self.pred1 is None:
            return None
        return float(np.mean((self.actual - self.pred1) ** 2))
    
    @property
    def mse2(self):
        """Mean squared error for model 2."""
        if self.pred2 is None:
            return None
        return float(np.mean((self.actual - self.pred2) ** 2))
    
    @property
    def mae1(self):
        """Mean absolute error for model 1."""
        if self.pred1 is None:
            return None
        return float(np.mean(np.abs(self.actual - self.pred1)))
    
    @property
    def mae2(self):
        """Mean absolute error for model 2."""
        if self.pred2 is None:
            return None
        return float(np.mean(np.abs(self.actual - self.pred2)))
    
    @property
    def rmse1(self):
        """Root mean squared error for model 1."""
        mse = self.mse1
        return None if mse is None else float(np.sqrt(mse))
    
    @property
    def rmse2(self):
        """Root mean squared error for model 2."""
        mse = self.mse2
        return None if mse is None else float(np.sqrt(mse))
    
    def evaluate(self, test_name: str, pred1=None, pred2=None, 
                 model1_name: Optional[str] = None, model2_name: Optional[str] = None,
                 **kwargs) -> Dict[str, Any]:
        """
        Run a specific test with given parameters.
        
        Args:
            test_name: Name of the test - 'diebold_mariano_test', 'clark_west_test', 
                      'sign_test', or 'wilcoxon_test'
            pred1: Optional array of predictions from primary model (overrides stored pred1)
            pred2: Optional array of predictions from baseline model (overrides stored pred2)
            model1_name: Optional name for primary model (overrides stored model1_name)
            model2_name: Optional name for baseline model (overrides stored model2_name)
            **kwargs: Test-specific parameters (e.g., h, loss, harvey_correction)
        
        Returns:
            Dictionary containing test results
        
        Example:
            >>> eval.evaluate('diebold_mariano_test', h=12, loss='mse', harvey_correction=True)
            >>> eval.evaluate('clark_west_test', pred1=new_pred1, pred2=new_pred2, 
            ...               model1_name='New Model', model2_name='Baseline', h=12)
            >>> eval.evaluate('sign_test')
        """
        # Validate and get predictions
        p1, p2 = self._validate_predictions(pred1, pred2)
        
        # Use provided model names or fall back to stored ones
        m1_name = model1_name if model1_name is not None else self.model1_name
        m2_name = model2_name if model2_name is not None else self.model2_name
        
        # Map test names to functions
        test_functions = {
            'diebold_mariano_test': self._run_diebold_mariano_test,
            'clark_west_test': self._run_clark_west_test,
            'sign_test': self._run_sign_test,
            'wilcoxon_test': self._run_wilcoxon_test
        }
        
        if test_name not in test_functions:
            raise ValueError(
                f"Unknown test '{test_name}'. Available tests: {list(test_functions.keys())}"
            )
        
        result = test_functions[test_name](p1, p2, m1_name, m2_name, **kwargs)
        self._results[test_name] = result
        return result
    
    def _run_diebold_mariano_test(self, pred1, pred2, model1_name, model2_name, 
                                   h=1, loss='mse', harvey_correction=False):
        """Run Diebold-Mariano test and format output."""
        stat, p_val = diebold_mariano_test(self.actual, pred1, pred2, h, loss, harvey_correction)
        
        result = {
            'test': 'Diebold-Mariano' + (' (Harvey-Leybourne-Newbold)' if harvey_correction else ''),
            'statistic': stat,
            'p_value': p_val,
            'parameters': {'h': h, 'loss': loss, 'harvey_correction': harvey_correction},
            'model1_name': model1_name,
            'model2_name': model2_name,
            'n': self.n
        }
        
        self._print_result(result)
        return result
    
    def _run_clark_west_test(self, pred1, pred2, model1_name, model2_name, h=1):
        """Run Clark-West test and format output."""
        stat, p_val = clark_west_test(self.actual, pred1, pred2, h)
        
        result = {
            'test': 'Clark-West',
            'statistic': stat,
            'p_value': p_val,
            'parameters': {'h': h},
            'model1_name': model1_name,
            'model2_name': model2_name,
            'n': self.n
        }
        
        self._print_result(result)
        return result
    
    def _run_sign_test(self, pred1, pred2, model1_name, model2_name):
        """Run Sign test and format output."""
        n_wins, p_val, summary = sign_test(self.actual, pred1, pred2)
        
        result = {
            'test': 'Sign Test',
            'n_wins': n_wins,
            'p_value': p_val,
            'summary': summary,
            'model1_name': model1_name,
            'model2_name': model2_name,
            'n': self.n
        }
        
        self._print_result(result)
        return result
    
    def _run_wilcoxon_test(self, pred1, pred2, model1_name, model2_name):
        """Run Wilcoxon test and format output."""
        stat, p_val, summary = wilcoxon_test(self.actual, pred1, pred2)
        
        result = {
            'test': 'Wilcoxon Signed-Rank',
            'statistic': stat,
            'p_value': p_val,
            'summary': summary,
            'model1_name': model1_name,
            'model2_name': model2_name,
            'n': self.n
        }
        
        self._print_result(result)
        return result
    
    def _print_result(self, result: Dict[str, Any]):
        """Format and print test results."""
        print(f"\n{result['test']} Test")
        print(f"{'='*60}")
        print(f"Models: {result['model1_name']} vs {result['model2_name']}")
        print(f"Sample size: n={result['n']}")
        
        if 'parameters' in result:
            params_str = ', '.join(f"{k}={v}" for k, v in result['parameters'].items())
            print(f"Parameters: {params_str}")
        
        if 'statistic' in result:
            print(f"Statistic: {result['statistic']:.4f}")
        
        if 'n_wins' in result:
            summary = result['summary']
            print(f"Wins: {result['model1_name']}={summary['pred1_wins']}, "
                  f"{result['model2_name']}={summary['pred2_wins']}, "
                  f"Ties={summary['ties']}")
        
        if 'summary' in result and 'median_diff' in result['summary']:
            summary = result['summary']
            print(f"Median difference: {summary['median_diff']:.4f}")
            print(f"Positive/Negative/Zero: {summary['n_positive']}/"
                  f"{summary['n_negative']}/{summary['n_zero']}")
            print(f"Effect size: {summary['effect_size']:.4f}")
        
        print(f"P-value: {result['p_value']:.4f}")
        
        if result['p_value'] < 0.01:
            sig = "***"
        elif result['p_value'] < 0.05:
            sig = "**"
        elif result['p_value'] < 0.10:
            sig = "*"
        else:
            sig = "n.s."
        print(f"Significance: {sig}")
        print(f"{'='*60}\n")
    
    def summary(self):
        """Print error metrics summary."""
        print(f"\nForecast Evaluation Summary")
        print(f"{'='*60}")
        print(f"Sample size: {self.n}")
        
        if self.pred1 is not None:
            print(f"\n{self.model1_name}:")
            print(f"  RMSE: {self.rmse1:.4f}")
            print(f"  MAE:  {self.mae1:.4f}")
            print(f"  MSE:  {self.mse1:.4f}")
        
        if self.pred2 is not None:
            print(f"\n{self.model2_name}:")
            print(f"  RMSE: {self.rmse2:.4f}")
            print(f"  MAE:  {self.mae2:.4f}")
            print(f"  MSE:  {self.mse2:.4f}")
        
        print(f"{'='*60}\n")
    
    def get_results(self) -> Dict[str, Any]:
        """Get all stored test results."""
        return self._results.copy()
