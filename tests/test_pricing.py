from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from backtester.pricing import MINUTES_PER_YEAR, BlackScholesMerton, brent

BSM = BlackScholesMerton()


def test_known_prices():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert BSM.price(42, 40, 0.5, 0.10, 0.0, 0.20, True) == pytest.approx(4.7594, abs=1e-4)
    assert BSM.price(42, 40, 0.5, 0.10, 0.0, 0.20, False) == pytest.approx(0.8086, abs=1e-4)
    # Haug, The Complete Guide to Option Pricing Formulas: generalized BSM put with a yield.
    assert BSM.price(100, 95, 0.5, 0.10, 0.05, 0.20, False) == pytest.approx(2.4648, abs=1e-4)


def test_known_greeks():
    # Hull's 20-week call: S=49, K=50, r=5%, sigma=20%, T=0.3846.
    g = BSM.greeks(49, 50, 0.3846, 0.05, 0.0, 0.20, True)
    assert g.delta == pytest.approx(0.522, abs=1e-3)
    assert g.gamma == pytest.approx(0.066, abs=1e-3)
    assert g.theta * 365 == pytest.approx(-4.31, abs=1e-2)   # per year in Hull
    assert g.vega * 100 == pytest.approx(12.1, abs=1e-1)     # per 1.00 vol in Hull
    assert g.rho * 100 == pytest.approx(8.91, abs=1e-2)      # per 1.00 rate in Hull


def random_inputs(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    S = rng.uniform(300, 700, n)
    K = S * rng.uniform(0.85, 1.15, n)
    T = rng.uniform(1 / 365, 0.5, n)
    r = rng.uniform(0.0, 0.06, n)
    q = rng.uniform(0.0, 0.03, n)
    sigma = rng.uniform(0.08, 0.8, n)
    call = rng.random(n) < 0.5
    return S, K, T, r, q, sigma, call


def test_put_call_parity_with_dividends():
    S, K, T, r, q, sigma, _ = random_inputs()
    call = BSM.price(S, K, T, r, q, sigma, True)
    put = BSM.price(S, K, T, r, q, sigma, False)
    np.testing.assert_allclose(call - put, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-9)


def test_greeks_match_finite_differences():
    S, K, T, r, q, sigma, call = random_inputs(500)
    g = BSM.greeks(S, K, T, r, q, sigma, call)

    def p(**bump):
        args = dict(S=S, K=K, T=T, r=r, q=q, sigma=sigma)
        args.update(bump)
        return BSM.price(args["S"], args["K"], args["T"], args["r"], args["q"], args["sigma"], call)

    h = 1e-4 * S
    np.testing.assert_allclose(g.delta, (p(S=S + h) - p(S=S - h)) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(g.gamma, (p(S=S + h) - 2 * p() + p(S=S - h)) / h**2, atol=1e-5)
    np.testing.assert_allclose(g.vega, (p(sigma=sigma + 1e-4) - p(sigma=sigma - 1e-4)) / 2e-4 / 100, atol=1e-6)
    np.testing.assert_allclose(g.rho, (p(r=r + 1e-5) - p(r=r - 1e-5)) / 2e-5 / 100, atol=1e-6)
    dT = 1e-5 * T
    np.testing.assert_allclose(g.theta, (p(T=T - dT) - p(T=T + dT)) / (2 * dT) / 365, rtol=1e-5, atol=1e-6)


def test_expired_price_is_intrinsic():
    assert BSM.price(105, 100, 0.0, 0.04, 0.01, 0.2, True) == 5
    assert BSM.price(95, 100, -1e-6, 0.04, 0.01, 0.2, False) == 5
    assert BSM.price(95, 100, 0.0, 0.04, 0.01, 0.2, True) == 0


def test_greeks_are_nan_below_the_floor():
    floor = 15 / MINUTES_PER_YEAR
    g = BSM.greeks(500, 500, [floor * 0.99, floor * 1.01], 0.04, 0.01, 0.2, True)
    assert np.isnan(g.delta[0]) and np.isnan(g.gamma[0]) and np.isnan(g.theta[0])
    assert np.isfinite(g.delta[1]) and np.isfinite(g.gamma[1])
    # A missing volatility gives NaN greeks too.
    assert np.isnan(BSM.greeks(500, 500, 0.1, 0.04, 0.01, np.nan, True).delta)


def test_iv_round_trip():
    S, K, T, r, q, sigma, call = random_inputs()
    price = BSM.price(S, K, T, r, q, sigma, call)
    vega = BSM.greeks(S, K, T, r, q, sigma, call).vega
    iv = BSM.implied_vol(price, S, K, T, r, q, call)
    # European prices of deep in-the-money options can sit below intrinsic value
    # when there's a dividend yield; those get NaN on purpose.
    intrinsic = np.where(call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    assert np.isnan(iv[price < intrinsic]).all()
    well_conditioned = (vega > 1e-3) & (price >= intrinsic)
    assert well_conditioned.mean() > 0.9
    np.testing.assert_allclose(iv[well_conditioned], sigma[well_conditioned], atol=1e-7)
    # Everything that solved reprices to the input.
    solved = np.isfinite(iv)
    np.testing.assert_allclose(BSM.price(S, K, T, r, q, iv, call)[solved], price[solved], atol=1e-8)


def test_iv_round_trip_zero_dte():
    minutes = np.array([20, 60, 180, 360])
    T = minutes / MINUTES_PER_YEAR
    price = BSM.price(500, 501, T, 0.04, 0.012, 0.25, True)
    np.testing.assert_allclose(BSM.implied_vol(price, 500, 501, T, 0.04, 0.012, True), 0.25, atol=1e-8)


def test_iv_nan_cases():
    T = 30 / 365
    # Below intrinsic, zero price, missing price, no solution inside the bounds, under the floor.
    prices = [4.0, 0.0, np.nan, 600.0, 2.0]
    spots = [505.0, 500.0, 500.0, 500.0, 500.0]
    ttes = [T, T, T, T, 10 / MINUTES_PER_YEAR]
    iv = BSM.implied_vol(prices, spots, 500.0, ttes, 0.04, 0.0, True)
    assert np.isnan(iv).all()


def test_brent_matches_scipy():
    S, K, T, r, q, sigma, call = random_inputs(300, seed=7)
    price = BSM.price(S, K, T, r, q, sigma, call)
    ours = BSM.implied_vol(price, S, K, T, r, q, call)
    intrinsic = np.where(call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    for i in np.flatnonzero(price >= intrinsic):
        ref = brentq(lambda v: BSM.price(S[i], K[i], T[i], r[i], q[i], v, call[i]) - price[i], 0.001, 5.0, xtol=1e-12)
        assert ours[i] == pytest.approx(ref, abs=1e-8)


def test_brent_on_plain_functions():
    roots = brent(lambda x: x**3 - np.array([8.0, 27.0, -1.0]), np.array([0.0, 0.0, -5.0]), np.array([5.0, 5.0, 0.0]))
    np.testing.assert_allclose(roots, [2.0, 3.0, -1.0], atol=1e-9)
    # No sign change: NaN.
    assert np.isnan(brent(lambda x: x**2 + 1, np.array([-1.0]), np.array([1.0])))[0]


def test_bad_vol_bounds():
    with pytest.raises(ValueError):
        BlackScholesMerton(vol_bounds=(0.5, 0.1))
