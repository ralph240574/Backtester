"""The base class strategies subclass."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backtester.engine.engine import Context


class Strategy:
    """Subclass this and implement `on_bar`. The engine calls, at the end of each step:

    - `on_session_open(ctx)` on the session's first step, before `on_bar`;
    - `on_bar(ctx)` on every step;
    - `on_session_close(ctx)` on the session's last step, after `on_bar`.

    `ctx` only shows bars that had ended by the step's end. See `Context` for
    what it offers.

    Parameters are public class attributes. `PutSpread(dte=30)` (or
    `run ... -p dte=30`) overrides one for an instance:

        class PutSpread(Strategy):
            short_delta = 0.30
            dte = 45
    """

    #: Underlying whose chain and shares the strategy trades.
    underlying: str = "SPY"

    def __init__(self, **params: Any) -> None:
        known = self.parameters()
        unknown = sorted(set(params) - set(known))
        if unknown:
            raise TypeError(
                f"{type(self).__name__} has no parameter {', '.join(unknown)}; "
                f"its parameters are {', '.join(known) or 'none'}."
            )
        for name, value in params.items():
            setattr(self, name, value)

    @classmethod
    def parameters(cls) -> dict[str, Any]:
        """The class's parameters and their defaults: public class attributes
        that aren't methods or properties, from Strategy down to `cls`."""
        found: dict[str, Any] = {}
        for klass in reversed(cls.__mro__):
            if klass is object:
                continue
            for name, value in vars(klass).items():
                if name.startswith("_") or callable(value):
                    continue
                if isinstance(value, (property, cached_property, staticmethod, classmethod)):
                    continue
                found[name] = value
        return found

    @property
    def params(self) -> dict[str, Any]:
        """This instance's parameter values."""
        return {name: getattr(self, name) for name in self.parameters()}

    @property
    def name(self) -> str:
        return type(self).__name__

    def on_session_open(self, ctx: Context) -> None:
        pass

    def on_bar(self, ctx: Context) -> None:
        pass

    def on_session_close(self, ctx: Context) -> None:
        pass
