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
"""Opt-in ASE-compatible FIRE; the existing FIRE implementation is unchanged."""

import torch
import warp as wp

from nvalchemi.dynamics._ops.ase_fire import ase_fire_step

from .fire import FIRE


class ASECompatibleFIRE(FIRE):
    """Default ASE FIRE parameters; generalized masses are intentionally unity."""

    def _init_state(self, batch):
        """Initialize adaptive state and mark each system as awaiting its first step."""
        super()._init_state(batch)
        self._state.n_steps_positive.fill_(-1)

    def _make_new_state(self, n, template_batch):
        """Create fresh first-step state for newly admitted systems."""
        s = super()._make_new_state(n, template_batch)
        s.n_steps_positive.fill_(-1)
        return s

    def pre_update(self, batch):
        """Update generalized positions and velocities with whole-system clipping."""
        if batch.positions.dtype != torch.float64:
            raise TypeError("ASECompatibleFIRE currently requires float64 positions")
        counts = batch.num_nodes_per_graph.to(dtype=torch.int32)
        ptr = torch.cat(
            [
                torch.zeros(1, device=counts.device, dtype=torch.int32),
                counts.cumsum(0).to(torch.int32),
            ]
        )
        wp.launch(
            ase_fire_step,
            dim=batch.num_graphs,
            inputs=[
                wp.from_torch(batch.positions, dtype=wp.vec3d),
                wp.from_torch(batch.velocities, dtype=wp.vec3d),
                wp.from_torch(batch.forces, dtype=wp.vec3d),
                wp.from_torch(ptr, dtype=wp.int32),
                wp.from_torch(self._state.dt, dtype=wp.float64),
                wp.from_torch(self._state.alpha, dtype=wp.float64),
                wp.from_torch(self._state.n_steps_positive, dtype=wp.int32),
                wp.float64(self.maxstep),
                wp.from_torch(self._state.dt_max, dtype=wp.float64),
                wp.from_torch(self._state.n_min, dtype=wp.int32),
                wp.from_torch(self._state.f_inc, dtype=wp.float64),
                wp.from_torch(self._state.f_dec, dtype=wp.float64),
                wp.from_torch(self._state.alpha_start, dtype=wp.float64),
                wp.from_torch(self._state.f_alpha, dtype=wp.float64),
            ],
            device=str(batch.device),
        )
