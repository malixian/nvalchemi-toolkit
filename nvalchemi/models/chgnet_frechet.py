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
"""Optional CHGNet adapter evaluating Frechet generalized-coordinate batches.

Requires chgnet and pymatgen at construction; neither is imported eagerly.
The final three generalized nodes must have unit masses and dummy Z=1;
they are excluded from all physical neighbor graphs. Pressure is zero.
"""

import torch
from torch import nn

from nvalchemi.dynamics.filters.frechet import decode, pullback

from .base import BaseModelMixin, ModelConfig


class CHGNetFrechet(nn.Module, BaseModelMixin):
    """Evaluate CHGNet on physical structures decoded from Frechet coordinates."""

    def __init__(self, device="cuda:0"):
        """Load the optional CHGNet model and configure energy and generalized-force outputs."""
        super().__init__()
        from chgnet.model.model import CHGNet

        self.model = CHGNet.load(model_name="0.3.0", use_device=device).eval()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            active_outputs={"energy", "forces"},
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset({"cell"}),
            supports_pbc=True,
            needs_pbc=True,
            neighbor_config=None,
        )

    @property
    def embedding_shapes(self):
        """Return an empty embedding schema for this inference-only adapter."""
        return {}

    def compute_embeddings(self, *args, **kwargs):
        """Reject embedding extraction, which this adapter does not implement."""
        raise NotImplementedError

    def forward(self, data, **kwargs):
        """Predict physical CHGNet properties and return forces on generalized coordinates."""
        from pymatgen.core import Structure

        self.adapt_input(data, **kwargs)
        counts = data.num_nodes_per_graph.tolist()
        structures = []
        geometries = []
        start = 0
        for i, count in enumerate(counts):
            q = data.positions[start : start + count].detach().double()
            xyz, cell, F = decode(q, data.cell[i].double())
            structures.append(
                Structure(
                    cell.detach().cpu().numpy(),
                    data.atomic_numbers[start : start + count - 3].cpu().tolist(),
                    xyz.detach().cpu().numpy(),
                    coords_are_cartesian=True,
                )
            )
            geometries.append((q, cell))
            start += count
        pred = self.model.predict_structure(
            structures, task="efs", batch_size=len(structures)
        )
        if isinstance(pred, dict):
            pred = [pred]
        energies = []
        forces = []
        for (q, cell), p in zip(geometries, pred):
            n = q.shape[0] - 3
            energies.append(float(p["e"]) * n)
            f = torch.as_tensor(p["f"], device=q.device, dtype=q.dtype)
            s = (
                torch.as_tensor(p["s"], device=q.device, dtype=q.dtype)
                * 0.006241509125883258
            )
            forces.append(pullback(q, cell, f, s))
        raw = {
            "energy": torch.tensor(
                energies, device=data.device, dtype=data.positions.dtype
            ).reshape(-1, 1),
            "forces": torch.cat(forces),
        }
        return self.adapt_output(raw, data)
