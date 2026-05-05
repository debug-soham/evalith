"""Validators: the things that turn a completion into a score."""

from .base import Validator, ValidatorFn, as_scores, call_validator, validator

__all__ = [
    "Validator",
    "ValidatorFn",
    "validator",
    "as_scores",
    "call_validator",
]
