"""Data loading utilities for HemoScan."""


def load_data(path):
    """Load raw data from ``path``.

    Args:
        path: Path to the dataset file.

    Returns:
        Loaded dataset.
    """
    raise NotImplementedError("Dataset download and loading are not yet configured.")


__all__ = ["load_data"]
