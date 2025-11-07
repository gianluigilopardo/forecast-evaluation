"""
Example usage of the forecast evaluation framework.

This script demonstrates how to use the Evaluation class to compare
forecast accuracy between different models.
"""

import numpy as np
from src.evaluation import Evaluation

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data
n = 100
actual = np.cumsum(np.random.randn(n)) + 50  # Random walk with drift

# Model 1: Good forecast with small errors
pred1 = actual + np.random.randn(n) * 0.5

# Model 2: Worse forecast with larger errors  
pred2 = actual + np.random.randn(n) * 1.5

print("="*80)
print("FORECAST EVALUATION EXAMPLE")
print("="*80)
print(f"\nGenerated {n} observations for testing")
print(f"Model 1: Low noise predictions (σ=0.5)")
print(f"Model 2: High noise predictions (σ=1.5)")

# Example 1: Initialize with predictions
print("\n" + "="*80)
print("EXAMPLE 1: Initialize with predictions")
print("="*80)

eval1 = Evaluation(
    actual=actual,
    pred1=pred1,
    pred2=pred2,
    model1_name='Low Noise Model',
    model2_name='High Noise Model'
)

# Print error metrics
eval1.summary()

# Run individual tests
print("\nRunning individual tests:")
print("-"*80)

eval1.evaluate('diebold_mariano_test', h=1, loss='mse', harvey_correction=False)
eval1.evaluate('diebold_mariano_test', h=1, loss='mse', harvey_correction=True)
eval1.evaluate('diebold_mariano_test', h=1, loss='mae', harvey_correction=True)
eval1.evaluate('clark_west_test', h=1)
eval1.evaluate('sign_test')
eval1.evaluate('wilcoxon_test')

# Get all results
results = eval1.get_results()
print("\nStored Results:")
print("-"*80)
for test_name, result in results.items():
    print(f"{test_name}: p-value = {result['p_value']:.4f}")


# Example 2: Initialize without predictions, provide them later
print("\n" + "="*80)
print("EXAMPLE 2: Provide predictions in evaluate() method")
print("="*80)

# Generate new predictions
pred3 = actual + np.random.randn(n) * 0.8
pred4 = actual + np.random.randn(n) * 1.2

eval2 = Evaluation(actual, model1_name='Model A', model2_name='Model B')

# Pass predictions directly to evaluate
eval2.evaluate(
    'diebold_mariano_test',
    pred1=pred3,
    pred2=pred4,
    h=1,
    loss='mse',
    harvey_correction=True
)

eval2.evaluate(
    'sign_test',
    pred1=pred3,
    pred2=pred4
)


# Example 3: Multi-step ahead forecasts
print("\n" + "="*80)
print("EXAMPLE 3: Multi-step ahead forecast evaluation")
print("="*80)

h = 12  # 12-step ahead forecast
print(f"\nTesting {h}-step ahead forecasts with autocorrelation adjustment")

eval3 = Evaluation(actual, pred1, pred2, 
                   model1_name='AR Model', 
                   model2_name='Random Walk')

eval3.evaluate('diebold_mariano_test', h=h, loss='mse', harvey_correction=True)
eval3.evaluate('clark_west_test', h=h)


# Example 4: Comparing different loss functions
print("\n" + "="*80)
print("EXAMPLE 4: Comparing different loss functions")
print("="*80)

eval4 = Evaluation(actual, pred1, pred2,
                   model1_name='Forecast 1',
                   model2_name='Forecast 2')

print("\nMean Squared Error (MSE) loss:")
eval4.evaluate('diebold_mariano_test', h=1, loss='mse', harvey_correction=False)

print("\nMean Absolute Error (MAE) loss:")
eval4.evaluate('diebold_mariano_test', h=1, loss='mae', harvey_correction=False)


# Example 5: All tests at once
print("\n" + "="*80)
print("EXAMPLE 5: Running multiple tests")
print("="*80)

eval5 = Evaluation(actual, pred1, pred2,
                   model1_name='Primary Model',
                   model2_name='Baseline')

tests = [
    ('diebold_mariano_test', {'h': 1, 'loss': 'mse', 'harvey_correction': True}),
    ('clark_west_test', {'h': 1}),
    ('sign_test', {}),
    ('wilcoxon_test', {})
]

for test_name, params in tests:
    eval5.evaluate(test_name, **params)

print("\nFinal Summary:")
eval5.summary()

print("\n" + "="*80)
print("EXAMPLE COMPLETE")
print("="*80)
