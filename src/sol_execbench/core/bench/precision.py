# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Service-level evaluation precision conditions for the eval driver.

Precision/TF32 flags are part of the evaluation *conditions*, not a
per-request knob. The cudaGym GPU worker derives one preset at service start
(``PRECISION`` / ``ALLOW_TF32`` / ``CUDNN_ALLOW_TF32`` in
``kernelgym.config.settings``), pins it around every reference/candidate
forward and every timing loop (``kernelgym.toolkit.kernelbench.torch_state_guard``),
and records it in the result metadata as ``precision_preset``. The SOL eval
driver runs as a child process of that worker, so it must apply the same
conditions; otherwise reference numbers and candidate timings are measured
under flags that differ from the service preset (invisible score bias).

Only the TF32 flags are consumed here. Dtype casting is not implemented by
either evaluator yet: the service pins ``torch.set_default_dtype(float32)``
regardless of ``PRECISION``, and SOL tensor dtypes come from
``definition.json``. ``bf16``/``fp16`` evaluation conditions are therefore
not expressible in SOL yet and must not be selected for SOL datasets.

The defaults match PyTorch's defaults (fp32 matmul without TF32, cuDNN
convolutions with TF32, default dtype float32), which is also cudaGym's
default preset (``fp32-tf32off-coldl2-shiftptrs``): an eval driver started
without these environment variables behaves exactly as before.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

import torch

#: cudaGym ``kernelgym.config.settings`` environment variable names. The SOL
#: driver intentionally reads the same contract, so both workflows on one GPU
#: worker are judged under one preset.
ENV_ALLOW_TF32 = "ALLOW_TF32"
ENV_CUDNN_ALLOW_TF32 = "CUDNN_ALLOW_TF32"

_TRUTHY = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSY = frozenset({"0", "false", "f", "no", "n", "off"})


def _env_flag(name: str, default: bool, env: Mapping[str, str]) -> bool:
    """Parse one boolean environment flag, falling back to *default* when unset."""
    raw = env.get(name)
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if not value:
        return default
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    raise ValueError(
        f"{name} must be a boolean (true/false/1/0/on/off), got {raw!r}"
    )


def resolve_precision_flags(
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, object]:
    """Resolve the torch flags implied by the service's precision preset.

    ``env`` defaults to ``os.environ`` (the eval driver inherits the GPU
    worker's environment). The returned dict is JSON-friendly so callers can
    log the effective conditions next to the measurement.
    """
    source = os.environ if env is None else env
    allow_tf32 = _env_flag(ENV_ALLOW_TF32, False, source)
    cudnn_allow_tf32 = _env_flag(ENV_CUDNN_ALLOW_TF32, True, source)
    return {
        "matmul_allow_tf32": allow_tf32,
        "cudnn_allow_tf32": cudnn_allow_tf32,
        "float32_matmul_precision": "high" if allow_tf32 else "highest",
    }


def apply_precision_flags(
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, object]:
    """Pin process-global torch precision flags to the service preset.

    Mirrors the subset of cudaGym's ``torch_state_guard`` that changes the
    numerics: matmul/cuDNN TF32 switches, ``float32_matmul_precision`` and the
    default dtype. Called once before user/reference code is imported and
    re-applied before each correctness round and timing loop so import-time or
    mid-run flag flips by the candidate do not leak into the reference or the
    timed region.
    """
    flags = resolve_precision_flags(env)

    cuda_backend = getattr(torch.backends, "cuda", None)
    matmul_backend = getattr(cuda_backend, "matmul", None)
    if matmul_backend is not None and hasattr(matmul_backend, "allow_tf32"):
        matmul_backend.allow_tf32 = bool(flags["matmul_allow_tf32"])

    cudnn_backend = getattr(torch.backends, "cudnn", None)
    if cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
        cudnn_backend.allow_tf32 = bool(flags["cudnn_allow_tf32"])

    torch.set_float32_matmul_precision(str(flags["float32_matmul_precision"]))
    torch.set_default_dtype(torch.float32)
    return flags
