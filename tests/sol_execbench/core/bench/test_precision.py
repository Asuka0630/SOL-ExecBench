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

"""Tests for service-level precision condition resolution and pinning."""

import pytest
import torch

from sol_execbench.core.bench.precision import (
    ENV_ALLOW_TF32,
    ENV_CUDNN_ALLOW_TF32,
    apply_precision_flags,
    resolve_precision_flags,
)

DEFAULTS = {
    "matmul_allow_tf32": False,
    "cudnn_allow_tf32": True,
    "float32_matmul_precision": "highest",
}


def _torch_state():
    state = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "default_dtype": torch.get_default_dtype(),
    }
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if matmul is not None and hasattr(matmul, "allow_tf32"):
        state["matmul_allow_tf32"] = matmul.allow_tf32
    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None and hasattr(cudnn, "allow_tf32"):
        state["cudnn_allow_tf32"] = cudnn.allow_tf32
    return state


def _restore_torch_state(state):
    torch.set_float32_matmul_precision(state["float32_matmul_precision"])
    torch.set_default_dtype(state["default_dtype"])
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if matmul is not None and "matmul_allow_tf32" in state:
        matmul.allow_tf32 = state["matmul_allow_tf32"]
    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None and "cudnn_allow_tf32" in state:
        cudnn.allow_tf32 = state["cudnn_allow_tf32"]


def test_defaults_when_environment_is_empty():
    """Unset preset == PyTorch defaults == cudaGym's default preset."""
    assert resolve_precision_flags({}) == DEFAULTS


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on", " t "])
def test_truthy_allow_tf32(value):
    assert resolve_precision_flags({ENV_ALLOW_TF32: value}) == {
        "matmul_allow_tf32": True,
        "cudnn_allow_tf32": True,
        "float32_matmul_precision": "high",
    }


@pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", "off"])
def test_falsy_cudnn_allow_tf32(value):
    assert resolve_precision_flags({ENV_CUDNN_ALLOW_TF32: value}) == {
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "float32_matmul_precision": "highest",
    }


def test_empty_string_means_default():
    assert resolve_precision_flags({ENV_ALLOW_TF32: "", ENV_CUDNN_ALLOW_TF32: " "}) == DEFAULTS


def test_invalid_value_fails_fast():
    with pytest.raises(ValueError, match="ALLOW_TF32 must be a boolean"):
        resolve_precision_flags({ENV_ALLOW_TF32: "maybe"})


def test_resolution_reads_process_environment(monkeypatch):
    monkeypatch.setenv(ENV_ALLOW_TF32, "true")
    monkeypatch.setenv(ENV_CUDNN_ALLOW_TF32, "false")
    assert resolve_precision_flags() == {
        "matmul_allow_tf32": True,
        "cudnn_allow_tf32": False,
        "float32_matmul_precision": "high",
    }


def test_apply_pins_torch_flags_and_is_idempotent():
    before = _torch_state()
    try:
        flags = apply_precision_flags(
            {ENV_ALLOW_TF32: "true", ENV_CUDNN_ALLOW_TF32: "false"}
        )
        assert flags["matmul_allow_tf32"] is True
        assert flags["cudnn_allow_tf32"] is False
        if "matmul_allow_tf32" in before:
            assert torch.backends.cuda.matmul.allow_tf32 is True
        if "cudnn_allow_tf32" in before:
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.get_default_dtype() == torch.float32
        assert apply_precision_flags(
            {ENV_ALLOW_TF32: "true", ENV_CUDNN_ALLOW_TF32: "false"}
        ) == flags
    finally:
        _restore_torch_state(before)
