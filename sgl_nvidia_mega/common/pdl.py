# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Kernel launch options that ask for programmatic dependent launch (PDL).

A HCU has no PDL and this Triton backend rejects the ``launch_pdl`` keyword, so the
options carry nothing there; the kernels run without the dependency hint (HIP-PORT)."""

from __future__ import annotations

import torch


def pdl(**options) -> dict:
    """``options`` plus ``launch_pdl`` where the device has PDL."""
    if torch.version.hip is not None:
        return options
    return {"launch_pdl": True, **options}
