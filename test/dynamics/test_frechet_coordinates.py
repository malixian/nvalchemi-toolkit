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
import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from scipy.linalg import expm

from nvalchemi.dynamics.filters.frechet import decode, pullback


def test_pullback_matches_ase():
    for logf in [
        np.zeros((3, 3)),
        np.array([[0.04, 0.03, -0.01], [0.01, -0.02, 0.02], [0, 0.01, 0.03]]),
    ]:
        ref = np.array([[5.0, 0.3, 0], [0, 6.0, 0.2], [0.1, 0, 7.0]])
        u = np.array([[0.2, 0.5, 0.7], [2.0, 2.5, 3.0]])
        a = Atoms("Si2", positions=u, cell=ref, pbc=True)
        flt = FrechetCellFilter(a)
        q = np.vstack([u, logf * 2])
        # Construct the physical deformation independently of ASE's constant
        # log(cell_factor) offset in its stored cell coordinates.
        a.set_cell(ref @ expm(logf).T)
        a.set_positions(u @ expm(logf).T)
        forces = np.array([[0.2, -0.3, 0.1], [-0.1, 0.4, -0.2]])
        stress = np.array(
            [[0.01, 0.002, 0.003], [0.002, -0.005, 0.001], [0.003, 0.001, 0.007]]
        )
        a.calc = SinglePointCalculator(a, energy=0.0, forces=forces, stress=stress)
        tq = torch.tensor(q)
        ref_t = torch.tensor(ref)
        xyz, cell, F = decode(tq, ref_t)
        np.testing.assert_allclose(xyz.numpy(), a.positions, atol=1e-12)
        np.testing.assert_allclose(cell.numpy(), a.cell.array, atol=1e-12)
        actual = pullback(tq, cell, torch.tensor(forces), torch.tensor(stress))
        np.testing.assert_allclose(
            actual.numpy(), flt.get_forces(), rtol=1e-9, atol=1e-11
        )
