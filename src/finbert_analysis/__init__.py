"""Core package for Financial News Sentiment Analysis with FinBERT."""

from .config import get_device, get_project_root, load_config

__all__ = [
    "get_device",
    "get_project_root",
    "load_config",
]
