"""Opaque-box 4-tier E2E test suite for Cold-Start ML Vehicle Association.

Strict discovery isolation: zero ``test_*.py`` files live in this package so
``python -m unittest discover -s cold_start -p 'test_*.py'`` never triggers
unbuilt or long-running E2E tests.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple, TypeVar, Union

FEATURES: Tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9")
TIERS: Tuple[int, ...] = (1, 2, 3, 4)

_F = TypeVar("_F", bound=Callable[..., object])


def _normalize_features(feature: Union[str, Iterable[str]]) -> Tuple[str, ...]:
    if isinstance(feature, str):
        feats = (feature,)
    else:
        feats = tuple(feature)
    if not feats:
        raise ValueError("e2e_test requires at least one feature ID")
    for f in feats:
        if f not in FEATURES:
            raise ValueError(f"Unknown feature ID {f!r}; expected one of {FEATURES}")
    return feats


def e2e_test(
    feature: Union[str, Iterable[str]],
    tier: int,
    scenario: Optional[str] = None,
    est_seconds: float = 1.0,
) -> Callable[[_F], _F]:
    """Attach canonical E2E metadata to a unittest.TestCase test method."""
    if tier not in TIERS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {TIERS}")
    feats = _normalize_features(feature)
    if tier in (1, 2) and len(feats) != 1:
        raise ValueError(f"Tier {tier} tests must declare exactly one feature, got {feats}")
    if est_seconds < 0:
        raise ValueError(f"est_seconds must be non-negative, got {est_seconds}")

    def decorator(fn: _F) -> _F:
        setattr(
            fn,
            "_e2e_meta",
            {
                "features": feats,
                "primary_feature": feats[0],
                "tier": int(tier),
                "scenario": scenario,
                "est_seconds": float(est_seconds),
            },
        )
        return fn

    return decorator


__all__ = ["FEATURES", "TIERS", "e2e_test"]
