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
"""Frechet cell coordinates and zero-pressure generalized forces.

The final three nodes store N times log(F); the physical cell is H0 @ F.T.
Matrix exponential and VJP use torch float64. No neighbor graph may include
these three virtual optimization nodes.
"""

import torch


def decode(q, reference_cell):
    """Decode undeformed atomic coordinates and scaled log strain into physical geometry."""
    n = q.shape[0] - 3
    F = torch.matrix_exp(q[-3:] / n)
    return q[:-3] @ F.T, reference_cell @ F.T, F


def pullback(q, cell, forces, stress):
    """Pull Cartesian forces and tensile-positive Cauchy stress into Frechet generalized forces."""
    n = q.shape[0] - 3
    with torch.enable_grad():
        L = (q[-3:] / n).detach().requires_grad_(True)
        F = torch.matrix_exp(L)
        volume = torch.linalg.det(cell).abs()
        # Tensile-positive Cauchy stress, eV/A^3; affine atomic motion included.
        dEdF = (volume * stress @ torch.linalg.inv(F).T).detach()
        dEdL = torch.autograd.grad((F * dEdF).sum(), L)[0]
    return torch.cat([forces @ F.detach(), -dEdL / n]).detach()
