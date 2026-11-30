"""Shared full-resolution budget for desktop display and its analysis tools."""

from dataclasses import replace

from segd_imager.io.segd.reader import Limits


DISPLAY_PREVIEW_LIMITS = Limits(preview_samples=65_536)
ALL_TRACES_PREVIEW_LIMITS = replace(DISPLAY_PREVIEW_LIMITS, preview_traces=16_384,
                                    preview_bytes=128 * 1024 * 1024)
