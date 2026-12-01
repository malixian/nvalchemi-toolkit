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
import pytest
import torch
from ase import Atoms
from ase.optimize import FIRE

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics.optimizers.ase_fire import ASECompatibleFIRE
from nvalchemi.models.chgnet_frechet import CHGNetFrechet


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ase_update_matches_30_steps():
    pytest.importorskip("chgnet")
    torch.set_num_threads(1)

    model = CHGNetFrechet(device="cuda:0").eval()
    rng = np.random.default_rng(23)
    n = 39
    d = AtomicData(
        positions=torch.zeros(n, 3, dtype=torch.float64),
        atomic_numbers=torch.ones(n, dtype=torch.long),
        atomic_masses=torch.ones(n, dtype=torch.float64),
        velocities=torch.zeros(n, 3, dtype=torch.float64),
        forces=torch.zeros(n, 3, dtype=torch.float64),
        cell=torch.eye(3, dtype=torch.float64)[None],
        pbc=torch.ones(1, 3, dtype=torch.bool),
    )
    b = Batch.from_data_list([d], device="cuda:0")
    actual = ASECompatibleFIRE(model=model, dt=0.1)
    actual._init_state(b)
    a = Atoms(numbers=np.ones(n), positions=np.zeros((n, 3)))
    ref = FIRE(a, logfile=None)
    worst = 0.0
    previous = np.zeros((n, 3))
    for step in range(30):
        forces = rng.normal(size=(n, 3)) * (100 if step < 3 else 1)
        if step > 3 and step % 7:
            forces = previous.copy()
        previous = forces.copy()
        b.forces.copy_(torch.tensor(forces, device="cuda:0"))
        actual.pre_update(b)
        ref.step(f=forces)
        err = np.max(abs(a.positions - b.positions.cpu().numpy()))
        worst = max(worst, err)
        np.testing.assert_allclose(
            a.positions, b.positions.cpu().numpy(), atol=1e-11, rtol=1e-10
        )
        assert abs(ref.dt - float(actual._state.dt[0])) < 1e-12
    print(
        "PASS: 30 updates, first step, clipping, resets, timestep growth; max coordinate difference",
        worst,
    )

    fresh = actual._make_new_state(2, b)
    assert (fresh.n_steps_positive == -1).all()
    assert (fresh.dt == 0.1).all()
