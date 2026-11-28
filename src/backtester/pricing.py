"""Option pricing: Black-Scholes-Merton with a continuous dividend yield, its
greeks, and a vectorized implied-volatility solver (Brent's method).

BSM prices European options. SPY options are American, so IV and greeks from
this model are an approximation: early exercise makes deep in-the-money calls
before ex-dividend dates and deep in-the-money puts worth more than BSM says.
Swap in another model by implementing `Pricer`.

Conventions, all per share (multiply by the contract multiplier for a contract):

- time to expiry `tte` is in calendar years (seconds / (365 * 86400)),
- delta and gamma are per $1 move in the underlying,
- theta is per calendar day,
- vega is per 1 volatility point (0.01), rho per 1 rate point (0.01).

Every function takes NumPy arrays (or scalars) and broadcasts them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import ndtr

SECONDS_PER_YEAR = 365 * 24 * 3600
MINUTES_PER_YEAR = 365 * 24 * 60
_SQRT_2PI = np.sqrt(2 * np.pi)
_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Greeks:
    delta: np.ndarray
    gamma: np.ndarray
    theta: np.ndarray
    vega: np.ndarray
    rho: np.ndarray


class Pricer(Protocol):
    """What the rest of the framework needs from an option model."""

    name: str

    def price(self, spot, strike, tte, rate, div_yield, vol, is_call) -> np.ndarray: ...

    def greeks(self, spot, strike, tte, rate, div_yield, vol, is_call) -> Greeks: ...

    def implied_vol(self, price, spot, strike, tte, rate, div_yield, is_call) -> np.ndarray: ...


class BlackScholesMerton:
    """BSM with a continuous dividend yield.

    `min_tte_years` is the floor below which greeks and IV are NaN instead of
    exploding as expiry nears. `vol_bounds` bracket the IV search; a price that
    needs a volatility outside them has no solution and gets NaN.
    """

    name = "bsm"

    def __init__(
        self,
        *,
        min_tte_years: float = 15 / MINUTES_PER_YEAR,
        vol_bounds: tuple[float, float] = (0.001, 5.0),
        xtol: float = 1e-10,
        max_iter: int = 100,
    ) -> None:
        lo, hi = vol_bounds
        if not 0 < lo < hi:
            raise ValueError(f"vol_bounds must satisfy 0 < low < high, got {vol_bounds}")
        self.min_tte_years = min_tte_years
        self.vol_bounds = (float(lo), float(hi))
        self.xtol = xtol
        self.max_iter = max_iter

    def price(self, spot, strike, tte, rate, div_yield, vol, is_call) -> np.ndarray:
        """Option value. At or after expiry it's the intrinsic value."""
        S, K, T, r, q, sigma, call = _broadcast(spot, strike, tte, rate, div_yield, vol, is_call)
        intrinsic = np.where(call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
        live = T > 0
        Tl = np.where(live, T, 1.0)
        disc_s = S * np.exp(-q * Tl)
        disc_k = K * np.exp(-r * Tl)
        with np.errstate(divide="ignore", invalid="ignore"):
            d1, d2 = _d1_d2(S, K, Tl, r, q, sigma)
            value = np.where(
                call,
                disc_s * ndtr(d1) - disc_k * ndtr(d2),
                disc_k * ndtr(-d2) - disc_s * ndtr(-d1),
            )
            # Zero volatility: the discounted forward's intrinsic value.
            flat = np.where(call, np.maximum(disc_s - disc_k, 0.0), np.maximum(disc_k - disc_s, 0.0))
            value = np.where(sigma > 0, value, flat)
        return np.where(live, value, intrinsic)

    def greeks(self, spot, strike, tte, rate, div_yield, vol, is_call) -> Greeks:
        """Greeks per share; NaN when tte is below the floor or vol isn't a positive number."""
        S, K, T, r, q, sigma, call = _broadcast(spot, strike, tte, rate, div_yield, vol, is_call)
        ok = (T >= self.min_tte_years) & np.isfinite(sigma) & (sigma > 0) & (S > 0) & (K > 0)
        T = np.where(ok, T, 1.0)
        sigma = np.where(ok, sigma, 0.2)
        with np.errstate(divide="ignore", invalid="ignore"):
            d1, d2 = _d1_d2(S, K, T, r, q, sigma)
            sqrt_t = np.sqrt(T)
            disc_q = np.exp(-q * T)
            disc_r = np.exp(-r * T)
            pdf = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
            delta = np.where(call, disc_q * ndtr(d1), -disc_q * ndtr(-d1))
            gamma = disc_q * pdf / (S * sigma * sqrt_t)
            vega = S * disc_q * pdf * sqrt_t
            decay = -S * disc_q * pdf * sigma / (2 * sqrt_t)
            theta = np.where(
                call,
                decay - r * K * disc_r * ndtr(d2) + q * S * disc_q * ndtr(d1),
                decay + r * K * disc_r * ndtr(-d2) - q * S * disc_q * ndtr(-d1),
            )
            rho = np.where(call, K * T * disc_r * ndtr(d2), -K * T * disc_r * ndtr(-d2))
        nan = np.nan
        return Greeks(
            delta=np.where(ok, delta, nan),
            gamma=np.where(ok, gamma, nan),
            theta=np.where(ok, theta / 365.0, nan),
            vega=np.where(ok, vega / 100.0, nan),
            rho=np.where(ok, rho / 100.0, nan),
        )

    def implied_vol(self, price, spot, strike, tte, rate, div_yield, is_call) -> np.ndarray:
        """The volatility that reproduces `price`, by Brent's method within `vol_bounds`.

        NaN when tte is below the floor, the price is missing or below intrinsic
        value, or no volatility within the bounds matches it.
        """
        P, S, K, T, r, q, call = _broadcast(price, spot, strike, tte, rate, div_yield, is_call)
        out = np.full(P.shape, np.nan)
        intrinsic = np.where(call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
        valid = (
            np.isfinite(P) & np.isfinite(S) & (P > 0) & (S > 0) & (K > 0)
            & (T >= self.min_tte_years) & (P >= intrinsic)
        )
        if not valid.any():
            return out
        Pv, Sv, Kv, Tv, rv, qv, cv = (a[valid] for a in (P, S, K, T, r, q, call))

        def residual(sigma: np.ndarray) -> np.ndarray:
            return self.price(Sv, Kv, Tv, rv, qv, sigma, cv) - Pv

        lo = np.full(Pv.shape, self.vol_bounds[0])
        hi = np.full(Pv.shape, self.vol_bounds[1])
        out[valid] = brent(residual, lo, hi, xtol=self.xtol, max_iter=self.max_iter)
        return out


def brent(f, a: np.ndarray, b: np.ndarray, *, xtol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Find a root of f in [a, b] for every element at once (Brent's method).

    `f` maps an array of x values to an array of residuals, element by element.
    Elements whose bracket doesn't change sign, or that don't converge within
    `max_iter` iterations, come back as NaN. This follows the classic algorithm
    (inverse quadratic interpolation, secant, bisection fallback), with every
    element stepping in lockstep.
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    fa = f(a)
    fb = f(b)
    result = np.full(a.shape, np.nan)
    active = np.isfinite(fa) & np.isfinite(fb) & (np.sign(fa) * np.sign(fb) <= 0)
    c, fc = b.copy(), fb.copy()
    d = b - a
    e = d.copy()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(max_iter):
            if not active.any():
                break
            same = ((fb > 0) & (fc > 0)) | ((fb < 0) & (fc < 0))
            c = np.where(same, a, c)
            fc = np.where(same, fa, fc)
            d = np.where(same, b - a, d)
            e = np.where(same, b - a, e)

            swap = np.abs(fc) < np.abs(fb)
            a, b, c = np.where(swap, b, a), np.where(swap, c, b), np.where(swap, b, c)
            fa, fb, fc = np.where(swap, fb, fa), np.where(swap, fc, fb), np.where(swap, fb, fc)

            tol1 = 2 * _EPS * np.abs(b) + 0.5 * xtol
            xm = 0.5 * (c - b)
            done = active & ((np.abs(xm) <= tol1) | (fb == 0))
            result[done] = b[done]
            active &= ~done

            s = fb / fa
            secant = a == c
            qq = fa / fc
            rr = fb / fc
            p = np.where(secant, 2 * xm * s, s * (2 * xm * qq * (qq - rr) - (b - a) * (rr - 1)))
            q = np.where(secant, 1 - s, (qq - 1) * (rr - 1) * (s - 1))
            q = np.where(p > 0, -q, q)
            p = np.abs(p)
            interpolate = (np.abs(e) >= tol1) & (np.abs(fa) > np.abs(fb))
            accept = interpolate & (2 * p < np.minimum(3 * xm * q - np.abs(tol1 * q), np.abs(e * q)))
            e = np.where(accept, d, xm)
            d = np.where(accept, p / q, xm)

            a, fa = b, fb
            b = b + np.where(np.abs(d) > tol1, d, np.copysign(tol1, xm))
            fb = np.where(active, f(b), fb)
    return result


def _broadcast(*arrays):
    out = np.broadcast_arrays(*(np.asarray(a) for a in arrays))
    *numbers, flags = out
    return (*(np.asarray(n, dtype=float) for n in numbers), np.asarray(flags, dtype=bool))


def _d1_d2(S, K, T, r, q, sigma):
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_t
    return d1, d1 - vol_t
