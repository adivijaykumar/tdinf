import numpy as np
from scipy.stats import gaussian_kde
from gwpy.timeseries import TimeSeries
from gwpy.signal import filter_design
import scipy.linalg as sl
from scipy.interpolate import interp1d
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde
from collections import namedtuple
try:
    from scipy.signal import tukey
except ImportError:
    from scipy.signal.windows import tukey

"""
Logit transformations, used in likelihood
"""

def logit(x, xmin=0, xmax=1):
    """
    Apply generalized logit transformation.

    Maps a value from the open interval (xmin, xmax) to the real line (-∞, ∞).
    For xmin=0 and xmax=1, this reduces to the standard logit transform:
        logit(x) = log(x / (1 - x))

    Parameters
    ----------
    x : array_like
        Input value(s) in the range (xmin, xmax).
    xmin : float, optional
        Lower bound of the transformation domain. Default is 0.
    xmax : float, optional
        Upper bound of the transformation domain. Default is 1.

    Returns
    -------
    ndarray or float
        Transformed value(s) on the real line.

    Notes
    -----
    Formula:
        logit(x) = log(x - xmin) - log(xmax - x)
    """
    return np.log(x - xmin) - np.log(xmax - x)

def inv_logit(y, xmin=0, xmax=1):
    """
    Apply the inverse of the generalized logit transformation.

    Maps a value from the real line (-∞, ∞) back to the open interval (xmin, xmax).
    For xmin=0 and xmax=1, this reduces to the standard inverse logit (sigmoid) transform.

    Parameters
    ----------
    y : array_like
        Input value(s) on the real line.
    xmin : float, optional
        Lower bound of the output range. Default is 0.
    xmax : float, optional
        Upper bound of the output range. Default is 1.

    Returns
    -------
    ndarray or float
        Transformed value(s) in the range (xmin, xmax).

    Notes
    -----
    Formula:
        inv_logit(y) = (exp(y) * xmax + xmin) / (1 + exp(y))
    """
    return (np.exp(y)*xmax + xmin)/(1 + np.exp(y))

def logit_jacobian(x, xmin=0, xmax=1):
    """
    Compute the derivative (Jacobian) of the generalized logit transformation.

    This is the derivative of `logit(x, xmin, xmax)` with respect to `x`.

    Parameters
    ----------
    x : array_like
        Input value(s) in the range (xmin, xmax).
    xmin : float, optional
        Lower bound of the transformation domain. Default is 0.
    xmax : float, optional
        Upper bound of the transformation domain. Default is 1.

    Returns
    -------
    ndarray or float
        The Jacobian (first derivative) evaluated at `x`.

    Notes
    -----
    Formula:
        d/dx logit(x) = 1 / (x - xmin) + 1 / (xmax - x)
    """
    return 1./(x-xmin) + 1./(xmax-x)


"""
Functions to calculate matched-filter SNR; 
See Eqs. (50) through (53) of  https://arxiv.org/pdf/2107.05609.pdf
"""

def inner_product(x, y, rho):
    """
    Compute the noise-weighted inner product between two signals.

    The inner product is defined as:
        ⟨x, y⟩ = xᵀ C⁻¹ y
    where C is the covariance matrix of the noise, represented here by
    its first row `rho` (Toeplitz structure), which is the ACF.

    Parameters
    ----------
    x : array_like
        First input vector.
    y : array_like
        Second input vector.
    rho : array_like
        ACF, aka first row of the noise covariance matrix (Toeplitz form).

    Returns
    -------
    float
        The noise-weighted inner product ⟨x, y⟩.
    """
    return x @ sl.solve_toeplitz(rho, y)

"""
Gohberg-Semencul (GS) formula for fast symmetric Toeplitz inverse-multiply.

T^{-1} b = (1/x0)(L1 @ L1^T - L2 @ L2^T) @ b   (Heinig & Rost, 1984)
  where x = T^{-1} e0 (first column of T^{-1}), x0 = x[0],
  L1 = lower-triangular Toeplitz with first col x,
  L2 = lower-triangular Toeplitz with first col [0, x_{N-1}, ..., x_1].

Precompute once per noise ACF via gohberg_semencul_prep, then call
gohberg_semencul_multiply on every likelihood evaluation.  Replaces an
O(N^2) solve_toeplitz with four O(N log N) matmul_toeplitz calls.

Numerical caveat: error amplification is O(kappa(T)^2 * eps) vs
O(kappa(T) * eps) for direct solve.  For strongly coloured noise
(kappa > 1e9) consider verifying accuracy against solve_toeplitz.
"""

GSCache = namedtuple('GSCache', ['Tinv_first_col', 'x0', 'r_L1', 'c_L2', 'zeros_N', 'rho'])

def gohberg_semencul_prep(t_col):
    """
    Precompute all Gohberg-Semencul quantities for a symmetric Toeplitz matrix.

    Solves T x = e0 (Levinson-Durbin, O(N^2)) once and caches the derived
    arrays needed by gohberg_semencul_multiply so they are not re-allocated
    on every call.

    Parameters
    ----------
    t_col : ndarray
        First column of the symmetric positive-definite Toeplitz matrix T
        (i.e., the noise autocorrelation function).

    Returns
    -------
    GSCache
        Named tuple with fields: Tinv_first_col, x0, r_L1, c_L2, zeros_N.

    Raises
    ------
    ValueError
        If x0 = (T^{-1})[0,0] <= 0.  For a positive-definite T, x0 is always
        strictly positive; a non-positive x0 indicates a corrupted ACF.
        Note: scipy.linalg.solve_toeplitz independently raises LinAlgError for
        singular inputs ("Singular principal minor").  The x0 check catches
        the additional case of a non-singular but non-positive-definite T where
        scipy would otherwise return silently incorrect results.
    """
    N = len(t_col)
    e0 = np.zeros(N)
    e0[0] = 1.0
    x = sl.solve_toeplitz(t_col, e0)
    x0 = x[0]
    if x0 <= 0:
        raise ValueError(
            f"gohberg_semencul_prep: x0 = {x0:.3e} <= 0. "
            "The noise covariance Toeplitz matrix is not positive-definite; "
            "check the ACF/PSD for zero or negative power."
        )
    r_L1   = np.concatenate(([x0], np.zeros(N - 1)))
    c_L2   = np.concatenate(([0.0], x[1:][::-1]))
    zeros_N = np.zeros(N)
    return GSCache(Tinv_first_col=x, x0=x0, r_L1=r_L1, c_L2=c_L2, zeros_N=zeros_N, rho=t_col)

def gohberg_semencul_multiply(gs_cache, b):
    """
    Compute T^{-1} b using precomputed Gohberg-Semencul quantities.

    Uses the formula T^{-1} b = (1/x0)(L1 @ L1^T - L2 @ L2^T) @ b via four
    O(N log N) matmul_toeplitz calls.  The transpose trick uses the identity
    that matmul_toeplitz((c, r), v)^T = matmul_toeplitz((r, c), v).

    Parameters
    ----------
    gs_cache : GSCache
        Precomputed quantities from gohberg_semencul_prep above.
    b : ndarray
        Vector to multiply; must have the same length as gs_cache.Tinv_first_col.

    Returns
    -------
    ndarray
        The product T^{-1} b.
    """
    c_L1   = gs_cache.Tinv_first_col  # first col of L1 (lower-triangular Toeplitz)
    r_L1   = gs_cache.r_L1            # first row of L1: [x0, 0, ..., 0]
    c_L2   = gs_cache.c_L2            # first col of L2: [0, x_{N-1}, ..., x_1]
    zeros  = gs_cache.zeros_N         # shared zero vector (first row of L2 and first col of L2^T)

    inner_1 = sl.matmul_toeplitz((r_L1, c_L1), b)         # L1^T @ b
    term_1  = sl.matmul_toeplitz((c_L1, r_L1), inner_1)   # L1 @ (L1^T @ b)
    inner_2 = sl.matmul_toeplitz((zeros, c_L2), b)         # L2^T @ b
    term_2  = sl.matmul_toeplitz((c_L2, zeros), inner_2)   # L2 @ (L2^T @ b)

    return (1.0 / gs_cache.x0) * (term_1 - term_2)

def inner_product_gs(x, y, gs_cache):
    """
    Compute the noise-weighted inner product ⟨x, y⟩ = xᵀ T^{-1} y using the
    precomputed Gohberg-Semencul cache.

    Parameters
    ----------
    x : array_like
        First input vector.
    y : array_like
        Second input vector.
    gs_cache : GSCache
        Precomputed quantities from gohberg_semencul_prep.

    Returns
    -------
    float
        The noise-weighted inner product ⟨x, y⟩.
    """
    return x @ gohberg_semencul_multiply(gs_cache, y)

def calc_mf_SNR_gs(d, s, gs_cache):
    """
    Matched-filter SNR using precomputed Gohberg-Semencul cache.

    Parameters
    ----------
    d : array_like
        Observed data.
    s : array_like
        Template signal.
    gs_cache : GSCache
        Precomputed quantities from gohberg_semencul_prep.

    Returns
    -------
    float
        The matched-filter SNR.
    """
    return inner_product_gs(s, d, gs_cache) / calc_opt_SNR_gs(s, gs_cache)

def calc_opt_SNR_gs(s, gs_cache):
    """
    Optimal SNR using precomputed Gohberg-Semencul cache.

    Parameters
    ----------
    s : array_like
        Template signal.
    gs_cache : GSCache
        Precomputed quantities from gohberg_semencul_prep.

    Returns
    -------
    float
        The optimal SNR.
    """
    return np.sqrt(inner_product_gs(s, s, gs_cache))

def calc_mf_SNR(d, s, rho):
    """
    Calculate the matched-filter signal-to-noise ratio (SNR).

    The matched-filter SNR is given by:
        ρ_MF = ⟨s, d⟩ / √⟨s, s⟩
    where `d` is the data, `s` is the template signal, and the inner
    product is noise-weighted.

    Parameters
    ----------
    d : array_like
        Observed data.
    s : array_like
        Template signal.
    rho : array_like
        First row of the noise covariance matrix (Toeplitz form).

    Returns
    -------
    float
        The matched-filter SNR.
    """
    return inner_product(s, d, rho) / calc_opt_SNR(s, rho)


def calc_opt_SNR(s, rho): 
    """
    Calculate the optimal signal-to-noise ratio (SNR) for a template.

    The optimal SNR is defined as:
        ρ_opt = √⟨s, s⟩
    where the inner product is noise-weighted.

    Parameters
    ----------
    s : array_like
        Template signal.
    rho : array_like
        First row of the noise covariance matrix (Toeplitz form).

    Returns
    -------
    float
        The optimal SNR.
    """
    return np.sqrt(inner_product(s, s, rho))


def calc_network_SNR(snr_list):
    """
    Calculate the combined network SNR from individual detector SNRs.

    The network SNR is computed as:
        ρ_net = √(∑ ρ_i²)
    where ρ_i is the SNR from the i-th detector.

    Parameters
    ----------
    snr_list : list of float
        List of individual detector SNR values.

    Returns
    -------
    float
        The combined network SNR.
    """
    snrs_sq = [snr ** 2 for snr in snr_list]
    network_snr = np.sqrt(sum(snrs_sq))
    return network_snr


"""
Other
"""

def interpolate_timeseries(time, values, new_time_grid):
    """
    Interpolate a time series to a new grid using cubic interpolation.

    This function constructs a cubic spline interpolator for the given
    time series and evaluates it on the specified `new_time_grid`.
    Values outside the original `time` range are set to 0.

    Parameters
    ----------
    time : array_like
        Original time grid (1D, increasing).
    values : array_like
        Values of the time series at the original time grid.
    new_time_grid : array_like
        New time grid where the time series should be interpolated.

    Returns
    -------
    ndarray
        Interpolated values of the time series on `new_time_grid`.

    Notes
    -----
    Uses `scipy.interpolate.interp1d` with:
        kind='cubic', fill_value=0, bounds_error=False
    """
    values_interpolator = interp1d(time, values, kind='cubic', fill_value=0, bounds_error=False)
    value_on_grid = values_interpolator(new_time_grid)
    
    return value_on_grid


def apply_window(timeseries, alpha=0.5):
    """
    Apply a Tukey window to the first portion of a time series.

    A Tukey window is generated for the full series length, then modified so
    that all samples after index `alpha * nsamps` are set to 1 (no tapering).
    The resulting window is multiplied element-wise with the input time series.

    Parameters
    ----------
    timeseries : array_like
        Input time series to be windowed.
    alpha : float, optional
        Fraction of the series length over which the Tukey taper is applied.
        Must be between 0 and 1. The default is 0.5, meaning the first half
        is tapered and the second half remains unchanged.

    Returns
    -------
    ndarray
        Windowed time series.

    Notes
    -----
    The Tukey window shape parameter is left at its default (alpha=0.5 in
    `scipy.signal.windows.tukey`). The modification here controls where the
    taper stops, not the Tukey shape parameter.
    """
    nsamps = len(timeseries)
    window = tukey(nsamps)
    window[int(alpha*nsamps):] = 1.
    return timeseries*window