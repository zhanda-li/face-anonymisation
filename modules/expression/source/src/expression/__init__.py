"""Facial expression recognition module."""

from __future__ import annotations

from typing import Any

__all__ = ["FERSmallCNN"]


def __getattr__(name: str) -> Any:
    """保持包导入轻量，避免仅使用数据/指标工具时强制安装 torch 和 timm。"""
    if name == "FERSmallCNN":
        from .model import FERSmallCNN

        return FERSmallCNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
