"""Configuration helpers."""

from numbers import Integral
from typing import Any


def positive_int(value: Any, name: str) -> int:
    """Require a positive integer without coercing YAML floats or strings."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def boolean(value: Any, name: str) -> bool:
    """Reject quoted YAML booleans instead of silently treating them as true."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)
