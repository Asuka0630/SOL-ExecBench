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

"""Correctness computation utilities."""

from __future__ import annotations

import math
import random
from typing import Iterator, Optional, Tuple

import torch

from sol_execbench.core.data import Correctness
from sol_execbench.core.data.workload import ToleranceSpec

# Cap per-chunk temporary float32 buffers to ~128 MiB/tensor when validating huge outputs.
_ERROR_STATS_CHUNK_ELEMS = 33_554_432


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, PyTorch CPU and CUDA."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_tensor_sanity(
    sol_tensor: torch.Tensor,
    ref_tensor: torch.Tensor,
    allow_negative_inf: bool = False,
) -> Optional[Correctness]:
    """Check for non-finite values and all-zeros output.

    Returns a ``Correctness`` describing the failure when either tensor
    contains inf/nan values, or the solution is all zeros while the
    reference is not.  Returns ``None`` when both tensors look sane.

    Inf and NaN are always treated as incorrect, even when both tensors
    have the same non-finite value at a given position — unless
    *allow_negative_inf* is True, in which case positions where **both**
    tensors are -inf are tolerated.
    """
    # Non-finite values in either tensor are always wrong.
    # Even matching infinities (e.g. both -inf) are rejected because
    # non-finite values indicate degenerate numerics, not correct output.
    ref_nonfinite = ~torch.isfinite(ref_tensor)
    sol_nonfinite = ~torch.isfinite(sol_tensor)

    if allow_negative_inf:
        # Exclude positions where both tensors are -inf.
        both_neg_inf = (ref_tensor == float("-inf")) & (sol_tensor == float("-inf"))
        ref_nonfinite = ref_nonfinite & ~both_neg_inf
        sol_nonfinite = sol_nonfinite & ~both_neg_inf

    has_nonfinite = ref_nonfinite.any().item() or sol_nonfinite.any().item()
    if has_nonfinite:
        has_nan = (
            torch.isnan(sol_tensor).any().item() or torch.isnan(ref_tensor).any().item()
        )
        # has_inf is True only when there are Inf values but NO NaN values.
        # NaN takes priority because it's a stricter failure mode (Inf can
        # result from overflow, but NaN indicates undefined computation).
        return Correctness(has_nan=has_nan, has_inf=not has_nan)

    # Non-zero output check: if reference has non-trivial values
    # but solution is all zeros, fail immediately.
    ref_norm = torch.linalg.vector_norm(ref_tensor.to(torch.float32))
    if (
        ref_norm.item() > 0
        and torch.linalg.vector_norm(sol_tensor.to(torch.float32)).item() == 0
    ):
        abs_err = float(ref_norm.item())
        return Correctness(
            max_absolute_error=abs_err,
            max_relative_error=abs_err,
        )

    return None


def _iter_tensor_chunks(
    a: torch.Tensor, b: torch.Tensor, chunk_elems: int
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield paired zero-copy slices with at most *chunk_elems* elements each."""
    n = a.numel()
    if n == 0:
        return
    if n <= chunk_elems:
        yield a, b
        return
    if a.is_contiguous() and b.is_contiguous():
        af = a.view(-1)
        bf = b.view(-1)
        for start in range(0, n, chunk_elems):
            yield af[start : start + chunk_elems], bf[start : start + chunk_elems]
        return
    if a.ndim <= 1:
        for start in range(0, n, chunk_elems):
            yield a[start : start + chunk_elems], b[start : start + chunk_elems]
        return
    stride_elems = max(1, n // a.shape[0])
    if a.shape[0] == 1 or stride_elems > chunk_elems:
        for idx in range(a.shape[0]):
            yield from _iter_tensor_chunks(a[idx], b[idx], chunk_elems)
    else:
        step = max(1, chunk_elems // stride_elems)
        for start in range(0, a.shape[0], step):
            yield a[start : start + step], b[start : start + step]


def _compute_error_stats_chunked(
    output: torch.Tensor, reference: torch.Tensor, tolerance: ToleranceSpec
) -> Tuple[Correctness, bool]:
    """Compute error stats over bounded chunks to avoid OOM on multi-GiB tensors."""
    allow_neg_inf = tolerance.allow_negative_inf
    has_nonfinite = False
    has_nan = False
    ref_norm = 0.0
    sol_norm = 0.0
    total_elements = 0
    exceeds_count = 0
    max_abs = 0.0
    max_rel = 0.0
    seen_elem = False

    for out_c, ref_c in _iter_tensor_chunks(
        output, reference, _ERROR_STATS_CHUNK_ELEMS
    ):
        xc = out_c.to(torch.float32)
        yc = ref_c.to(torch.float32)

        ref_nf = ~torch.isfinite(yc)
        sol_nf = ~torch.isfinite(xc)
        if allow_neg_inf:
            both_neg_inf = (yc == float("-inf")) & (xc == float("-inf"))
            ref_nf = ref_nf & ~both_neg_inf
            sol_nf = sol_nf & ~both_neg_inf

        if ref_nf.any().item() or sol_nf.any().item():
            has_nonfinite = True
            if torch.isnan(xc).any().item() or torch.isnan(yc).any().item():
                has_nan = True
                break
            continue

        if has_nonfinite:
            continue

        ref_norm = math.hypot(
            ref_norm, float(torch.linalg.vector_norm(yc, dtype=torch.float64).item())
        )
        sol_norm = math.hypot(
            sol_norm, float(torch.linalg.vector_norm(xc, dtype=torch.float64).item())
        )

        if allow_neg_inf:
            finite_mask = ~both_neg_inf
            xc = xc[finite_mask]
            yc = yc[finite_mask]

        if xc.numel() == 0:
            continue

        abs_err = torch.abs(xc - yc)
        total_elements += int(abs_err.numel())
        chunk_max_abs = float(abs_err.max().item())
        max_abs = chunk_max_abs if not seen_elem else max(max_abs, chunk_max_abs)

        abs_y = torch.abs(yc)
        tol_bound = tolerance.max_atol + tolerance.max_rtol * abs_y
        exceeds_tol_mask = (abs_err > tol_bound) | ~torch.isfinite(abs_err)
        del tol_bound
        exceeds_count += int(exceeds_tol_mask.sum().item())
        del exceeds_tol_mask

        rel_err = abs_err / torch.clamp(abs_y, min=tolerance.max_atol)
        del abs_err, abs_y
        chunk_max_rel = float(rel_err.max().item())
        del rel_err
        max_rel = chunk_max_rel if not seen_elem else max(max_rel, chunk_max_rel)
        seen_elem = True

    if has_nonfinite:
        return Correctness(has_nan=has_nan, has_inf=not has_nan), True

    if ref_norm > 0.0 and sol_norm == 0.0:
        return Correctness(
            max_absolute_error=ref_norm,
            max_relative_error=ref_norm,
        ), True

    if total_elements == 0:
        return Correctness(), False

    matched_ratio = 1.0 - (float(exceeds_count) / float(total_elements))
    matched_ratio = max(0.0, min(1.0, matched_ratio))
    exceeds_tol = matched_ratio < tolerance.required_matched_ratio
    if tolerance.max_error_cap is not None and max_abs > tolerance.max_error_cap:
        exceeds_tol = True

    return Correctness(
        max_absolute_error=max_abs, max_relative_error=max_rel
    ), exceeds_tol


def compute_error_stats(
    output: torch.Tensor, reference: torch.Tensor, tolerance: ToleranceSpec
) -> Tuple[Correctness, bool]:
    """Compute numerical error between *output* and *reference*.

    Returns ``(correctness, exceeds)`` where *correctness* is a
    :class:`Correctness` carrying error metrics (and ``has_nan`` /
    ``has_inf`` flags when non-finite values are detected), and *exceeds*
    is ``True`` when the tolerance is violated.
    """
    if output.numel() > _ERROR_STATS_CHUNK_ELEMS:
        return _compute_error_stats_chunked(output, reference, tolerance)

    x = output.to(torch.float32)
    y = reference.to(torch.float32)

    allow_neg_inf = tolerance.allow_negative_inf

    # Automatically fail on infs/nans in either tensor even if they're in the same position.
    infs_nans = check_tensor_sanity(x, y, allow_negative_inf=allow_neg_inf)
    if infs_nans is not None:
        return infs_nans, True

    # When allow_negative_inf is set, exclude matching -inf positions from
    # error computation — they have already been validated by check_tensor_sanity.
    if allow_neg_inf:
        both_neg_inf = (x == float("-inf")) & (y == float("-inf"))
        finite_mask = ~both_neg_inf
        x = x[finite_mask]
        y = y[finite_mask]

    abs_error = torch.abs(x - y)
    total_elements = abs_error.numel()
    if total_elements == 0:
        return Correctness(), False

    max_abs = float(abs_error.max().item())

    # torch.allclose style: |a - b| <= atol + rtol * |b|
    # ensure nans automatically exceed tolerance
    tol_bound = tolerance.max_atol + tolerance.max_rtol * torch.abs(y)
    exceeds_tol_mask = (abs_error > tol_bound) | ~torch.isfinite(abs_error)
    del tol_bound  # save VRAM

    exceeds_count = float(exceeds_tol_mask.sum().item())
    matched_ratio = 1.0 - (exceeds_count / float(total_elements))
    matched_ratio = max(0.0, min(1.0, matched_ratio))

    # Hard ceiling on max absolute error (cuDNN pattern).
    # Prevents accepting solutions where most elements match but rare outliers
    # have arbitrarily large errors.
    exceeds_tol = matched_ratio < tolerance.required_matched_ratio
    if tolerance.max_error_cap is not None and max_abs > tolerance.max_error_cap:
        exceeds_tol = True

    # Relative error using max_atol as floor to avoid division-by-near-zero
    rel_error = abs_error / torch.clamp(torch.abs(y), min=tolerance.max_atol)
    max_rel = float(rel_error.max().item())

    return Correctness(
        max_absolute_error=max_abs, max_relative_error=max_rel
    ), exceeds_tol
