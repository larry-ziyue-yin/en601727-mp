"""Synthesizers: fitting settings, search over structures, the effect detector, and the language-model loop."""
from .descriptors import band_difference, describe_pair, nonlinear_share, tail_levels
from .param_fit import FitResult, decode, encode, fit_parameters

__all__ = ["FitResult", "band_difference", "decode", "describe_pair", "encode", "fit_parameters", "nonlinear_share",
           "tail_levels"]
