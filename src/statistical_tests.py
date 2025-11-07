import numpy as np
from scipy import stats


def _autocovariance(x, lag):
    """Helper function to calculate autocovariance at a given lag."""
    if lag >= len(x):
        return 0.0
    return np.mean((x[:-lag] - np.mean(x)) * (x[lag:] - np.mean(x)))


def diebold_mariano_test(actual, pred1, pred2, h=1, loss='mse', harvey_correction=False):
    """
    Diebold-Mariano test for comparing forecast accuracy.
    
    Usage Recommendations:
        - Sample size: T ≥ 30 (or use harvey_correction=True if T < 30)
        - Model type: Non-nested models
        - Assumptions: Assumes normality of loss differential
    
    Args:
        actual: Array of actual values
        pred1: Array of predictions from first model
        pred2: Array of predictions from second model (baseline)
        h: Forecast horizon for autocorrelation adjustment (default=1)
        loss: Loss function - 'mse' or 'mae' (default='mse')
        harvey_correction: Apply Harvey-Leybourne-Newbold small-sample correction (default=False)
    
    Returns:
        Tuple of (statistic, p_value)
    """
    actual = np.array(actual)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)
    
    n = len(actual)
    
    # Print usage suggestion if sample size is small
    if n < 30 and not harvey_correction:
        print(f"WARNING: Sample size (n={n}) < 30. Consider using harvey_correction=True for better small-sample properties.")
    
    e1 = actual - pred1
    e2 = actual - pred2
    
    if loss == 'mse':
        d = e1**2 - e2**2
    elif loss == 'mae':
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'mse' or 'mae'")
    
    mean_d = np.mean(d)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = sum(_autocovariance(d, lag) for lag in range(1, h))
    var_d = (gamma_0 + 2 * gamma_sum) / n
    
    dm_stat = mean_d / np.sqrt(var_d)
    
    if harvey_correction:
        hln_correction = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
        dm_stat = hln_correction * dm_stat
        df = n - 1
        p_value = 2 * stats.t.sf(np.abs(dm_stat), df=df)
    else:
        p_value = 2 * stats.norm.sf(np.abs(dm_stat))
    
    return dm_stat, p_value


def clark_west_test(actual, pred1, pred2, h=1):
    """
    Clark-West test for comparing nested models.
    
    Usage Recommendations:
        - Sample size: T ≥ 30
        - Model type: Nested models only (e.g., restricted vs unrestricted)
        - Use case: When pred2 is nested within pred1 (e.g., random walk vs forecasting model)
    
    Args:
        actual: Array of actual values
        pred1: Array of predictions from complex/unrestricted model
        pred2: Array of predictions from simple/nested model (baseline)
        h: Forecast horizon for autocorrelation adjustment (default=1)
    
    Returns:
        Tuple of (statistic, p_value)
    """
    actual = np.array(actual)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)
    
    n = len(actual)
    
    # Print usage suggestion if sample size is small
    if n < 30:
        print(f"WARNING: Sample size (n={n}) < 30. Clark-West test is designed for T ≥ 30.")
    
    e1 = actual - pred1
    e2 = actual - pred2
    
    adjustment = (pred2 - pred1) ** 2
    d = e2**2 - (e1**2 - adjustment)
    
    mean_d = np.mean(d)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = sum(_autocovariance(d, lag) for lag in range(1, h))
    var_d = (gamma_0 + 2 * gamma_sum) / n
    
    cw_stat = mean_d / np.sqrt(var_d)
    p_value = stats.norm.sf(cw_stat)
    
    return cw_stat, p_value


def sign_test(actual, pred1, pred2):
    """
    Sign test for comparing forecast accuracy (non-parametric).
    
    Usage Recommendations:
        - Sample size: Any T (even T < 10)
        - Assumptions: No distribution assumptions required
        - Trade-off: Very robust but has low statistical power
        - Best for: Very small samples where other tests are not applicable
    
    Args:
        actual: Array of actual values
        pred1: Array of predictions from first model
        pred2: Array of predictions from second model (baseline)
    
    Returns:
        Tuple of (n_wins, p_value, summary_dict)
    """
    actual = np.array(actual)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)
    
    n = len(actual)
    
    # Print usage note
    if n < 10:
        print(f"NOTE: Sample size (n={n}) is very small. Sign test is appropriate but has low power.")
    elif n >= 20:
        print(f"NOTE: Sample size (n={n}) ≥ 20. Consider using Wilcoxon test for higher power.")
    
    e1_abs = np.abs(actual - pred1)
    e2_abs = np.abs(actual - pred2)
    
    n_wins = int(np.sum(e1_abs < e2_abs))
    n_losses = int(np.sum(e1_abs > e2_abs))
    n_ties = int(np.sum(e1_abs == e2_abs))
    n_effective = n - n_ties
    
    if n_effective == 0:
        summary = {
            'pred1_wins': 0,
            'pred2_wins': 0,
            'ties': n_ties,
            'n': n,
            'n_effective': 0
        }
        return 0, 1.0, summary
    
    p_value = 2 * min(
        stats.binom.cdf(n_wins, n_effective, 0.5),
        stats.binom.sf(n_wins - 1, n_effective, 0.5)
    )
    
    summary = {
        'pred1_wins': n_wins,
        'pred2_wins': n_losses,
        'ties': n_ties,
        'n': n,
        'n_effective': n_effective
    }
    
    return n_wins, p_value, summary


def wilcoxon_test(actual, pred1, pred2):
    """
    Wilcoxon signed-rank test for comparing forecast accuracy (non-parametric).
    
    Usage Recommendations:
        - Sample size: T ≥ 10-20 (better performance with T ≥ 20)
        - Assumptions: No normality assumption required
        - Trade-off: More powerful than Sign test, considers magnitude of differences
        - Best for: Small/medium samples with non-normal errors
    
    Args:
        actual: Array of actual values
        pred1: Array of predictions from first model
        pred2: Array of predictions from second model (baseline)
    
    Returns:
        Tuple of (statistic, p_value, summary_dict)
    """
    actual = np.array(actual)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)
    
    n = len(actual)
    
    # Print usage suggestions
    if n < 10:
        print(f"WARNING: Sample size (n={n}) < 10. Wilcoxon test may not be reliable. Consider Sign test instead.")
    elif n < 20:
        print(f"NOTE: Sample size (n={n}) < 20. Wilcoxon test is appropriate but power may be limited.")
    
    e1_sq = (actual - pred1) ** 2
    e2_sq = (actual - pred2) ** 2
    d = e2_sq - e1_sq
    
    try:
        statistic, p_value = stats.wilcoxon(
            d, 
            alternative='two-sided',
            zero_method='wilcox',
            correction=True
        )
    except ValueError:
        summary = {
            'median_diff': 0.0,
            'n_positive': 0,
            'n_negative': 0,
            'n_zero': n,
            'n': n,
            'effect_size': 0.0
        }
        return 0.0, 1.0, summary
    
    median_d = float(np.median(d))
    n_positive = int(np.sum(d > 0))
    n_negative = int(np.sum(d < 0))
    n_zero = int(np.sum(d == 0))
    n_effective = n - n_zero
    
    if n_effective > 0:
        expected = n_effective * (n_effective + 1) / 4
        variance = n_effective * (n_effective + 1) * (2 * n_effective + 1) / 24
        z_score = (statistic - expected) / np.sqrt(variance)
        effect_size = float(abs(z_score) / np.sqrt(n))
    else:
        effect_size = 0.0
    
    summary = {
        'median_diff': median_d,
        'n_positive': n_positive,
        'n_negative': n_negative,
        'n_zero': n_zero,
        'n': n,
        'effect_size': effect_size
    }
    
    return float(statistic), p_value, summary

