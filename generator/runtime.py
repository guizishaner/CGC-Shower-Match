"""One validated configuration per worker, shared by all Python stages."""

import os

_configuration = None


def configure(configuration):
    global _configuration
    _configuration = configuration


def settings():
    if _configuration is None:
        from .config import load

        load(os.environ["GBW_CONFIG"])
    return _configuration


def root_s():
    return float(settings()["collision"]["sqrt_s_GeV"])


def root_s_decimal():
    from decimal import Decimal

    return Decimal(str(settings()["collision"]["sqrt_s_GeV"]))
