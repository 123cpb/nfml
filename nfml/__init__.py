"""
nfml — Machine learning for ferroelectric nematic liquid crystals.

Property prediction (GNN and XGBoost) and de novo molecule generation (VAE).

Subpackages are imported lazily. ``import nfml`` on its own pulls in nothing
heavy, so a pure-XGBoost or pure-VAE workflow never pays for the parts it does
not use. Access a subpackage as an attribute (``nfml.data``) or import it
directly (``from nfml.data import process_exp_data``) — both work.
"""

__version__ = "2.0.0"

_SUBPACKAGES = frozenset(
    {"data", "models", "train", "predict", "generate", "utils"}
)

__all__ = sorted(_SUBPACKAGES)


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        import importlib

        module = importlib.import_module(f"nfml.{name}")
        globals()[name] = module  # cache, so __getattr__ fires only once
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SUBPACKAGES)
