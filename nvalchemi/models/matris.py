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

"""MatRIS inference adapter using NeighborListHook full COO neighbors.

Outputs total energy (eV) and forces (eV/Angstrom); no stress or training.
Register NeighborListHook(model.model_config.neighbor_config) before compute.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from nvalchemi._optional import OptionalDependency
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import (
    BaseModelMixin,
    ModelConfig,
    NeighborConfig,
    NeighborListFormat,
)


def _build_graph_tensors_torch(
    natoms: int,
    pair: torch.Tensor,
    image: torch.Tensor,
    distance: torch.Tensor,
    line_cutoff: float,
) -> tuple[torch.Tensor, ...]:
    """Assemble reverse-edge and angle topology without leaving the device."""
    device = pair.device
    ne = pair.shape[0]
    if ne == 0:
        return (
            pair.to(torch.int32),
            torch.empty(0, device=device, dtype=torch.int32),
            torch.empty(0, device=device, dtype=torch.int32),
            torch.empty((0, 5), device=device, dtype=torch.int32),
        )
    keys = torch.cat((pair.long(), image.long()), dim=1)
    reverse_keys = torch.cat((pair[:, [1, 0]].long(), -image.long()), dim=1)
    _, inverse = torch.unique(
        torch.cat((keys, reverse_keys)), dim=0, return_inverse=True
    )
    if torch.unique(inverse[:ne]).numel() != ne:
        raise ValueError("Duplicate COO edges are not supported")
    lookup = torch.full((int(inverse.max()) + 1,), -1, device=device, dtype=torch.long)
    lookup[inverse[:ne]] = torch.arange(ne, device=device)
    reverse = lookup[inverse[ne:]]
    if (reverse < 0).any() or (reverse == torch.arange(ne, device=device)).any():
        raise ValueError("Periodic neighbor list is missing a reverse edge")
    u2d, d2u = torch.unique(
        torch.minimum(torch.arange(ne, device=device), reverse),
        sorted=True,
        return_inverse=True,
    )
    by_center = torch.argsort(pair[:, 0], stable=True)
    left = by_center[distance[by_center] <= line_cutoff]
    right = by_center[distance[by_center] < line_cutoff]
    counts = torch.bincount(pair[right, 0], minlength=natoms)
    starts = counts.cumsum(0) - counts
    repeats = counts[pair[left, 0]]
    row_starts = repeats.cumsum(0) - repeats
    source = torch.repeat_interleave(left, repeats)
    target = right[
        torch.arange(repeats.sum(), device=device)
        + torch.repeat_interleave(starts[pair[left, 0]] - row_starts, repeats)
    ]
    distinct = source != target
    source, target = source[distinct], target[distinct]
    line = torch.stack(
        (pair[source, 0], d2u[source], source, d2u[target], target), dim=1
    )
    return tuple(t.to(torch.int32) for t in (pair, d2u, u2d, line))


class MatRISWrapper(nn.Module, BaseModelMixin):
    """Wrap MatRIS for energy/force inference from full COO hook neighbors.

    Parameters
    ----------
    model : nn.Module
        Loaded MatRIS model. Its dtype/device are preserved.
    mode : str
        MatRIS inference implementation: torch (portable) or fast (NVIDIA).
    graph_backend : str
        Topology assembly: torch_reference (device-resident) or cuda.
    skin : float
        Declared neighbor skin; pass the same skin to NeighborListHook.

    Notes
    -----
    Call eval() before inference. Stress, training, and differentiable model
    pipelines are unsupported. CPU/HIP require invertible cells just like CUDA.
    CUDA tests are not evidence of DCU model availability or correctness.
    """

    @OptionalDependency.MATRIS.require
    def __init__(
        self,
        model: nn.Module,
        *,
        mode: str = "torch",
        graph_backend: str = "torch_reference",
        skin: float = 0.0,
    ) -> None:
        """Configure the inference-only adapter and neighbor requirements."""
        super().__init__()
        if mode not in ("fast", "torch"):
            raise ValueError("mode must be fast or torch")
        if graph_backend not in ("torch_reference", "cuda"):
            raise ValueError("graph_backend must be torch_reference or cuda")
        parameter = next(model.parameters())
        if (graph_backend == "cuda" or mode == "fast") and (
            parameter.device.type != "cuda" or torch.version.hip is not None
        ):
            raise ValueError(
                "CUDA graph/fast inference requires NVIDIA CUDA; use torch_reference and mode=torch on HIP/CPU"
            )
        self.graph_backend = graph_backend
        self.model = model.eval()
        self.mode = mode
        self.cutoff = float(model.config["pairwise_cutoff"])
        self.line_cutoff = float(model.config["three_body_cutoff"])
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            active_outputs={"energy", "forces"},
            autograd_outputs=frozenset({"forces"}),
            autograd_inputs=frozenset(),
            required_inputs=frozenset({"cell"}),
            supports_pbc=True,
            needs_pbc=True,
            neighbor_config=NeighborConfig(
                cutoff=self.cutoff,
                format=NeighborListFormat.COO,
                half_list=False,
                skin=skin,
            ),
        )

    @classmethod
    @OptionalDependency.MATRIS.require
    def from_checkpoint(
        cls,
        model_name: str = "matris_4m_matpes_pbev2",
        *,
        device: str | torch.device = "cuda",
        **kwargs: Any,
    ) -> MatRISWrapper:
        """Load a MatRIS checkpoint and forward wrapper options to the constructor."""
        from matris.model import MatRIS

        return cls(
            MatRIS.load(model_name=str(model_name), device=str(device)), **kwargs
        )

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return no embeddings for this inference-only adapter."""
        return {}

    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        """Reject unsupported embedding extraction."""
        raise NotImplementedError("MatRIS embeddings are not supported")

    def forward(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Evaluate total energies and Cartesian forces for the active outputs."""
        from matris.graph import RadiusGraph

        if self.training:
            raise RuntimeError(
                "MatRISWrapper supports eval inference only; call eval()"
            )
        model_device = next(self.model.parameters()).device
        if (self.graph_backend == "cuda" or self.mode == "fast") and (
            model_device.type != "cuda" or torch.version.hip is not None
        ):
            raise ValueError(
                "CUDA graph/fast inference requires NVIDIA CUDA after device migration"
            )
        if data.positions.device != model_device:
            raise ValueError(
                "MatRIS model and input positions must be on the same device"
            )
        if isinstance(data, AtomicData) and not isinstance(data, Batch):
            data = Batch.from_data_list([data], device=data.device)
        self.adapt_input(data, **kwargs)
        pos = data.positions.detach().double()
        cells = data.cell.detach().reshape(-1, 3, 3).double()
        edges = data.neighbor_list.long()
        shifts = getattr(data, "neighbor_list_shifts", None)
        if shifts is None:
            if data.pbc.any():
                raise ValueError("Periodic COO neighbors require neighbor_list_shifts")
            shifts = torch.zeros((len(edges), 3), device=pos.device, dtype=torch.int32)
        counts = data.num_nodes_per_graph.tolist()
        graphs = []
        start = 0
        for index, count in enumerate(counts):
            cell = cells[index]
            if torch.linalg.det(cell).abs() < 1e-12:
                raise ValueError(
                    "MatRIS requires an invertible cell, including for nonperiodic systems"
                )
            mask = (edges[:, 0] >= start) & (edges[:, 0] < start + count)
            pair = edges[mask] - start
            if pair.numel() and ((pair < 0).any() or (pair >= count).any()):
                raise ValueError("COO neighbors cross system boundary")
            image = shifts[mask].to(torch.int32)
            distance = (
                pos[pair[:, 1] + start]
                + image.double() @ cell
                - pos[pair[:, 0] + start]
            ).norm(dim=1)
            keep = distance < self.cutoff
            pair, image, distance = pair[keep], image[keep], distance[keep]
            order = torch.argsort(pair[:, 0], stable=True)
            pair, image, distance = pair[order], image[order], distance[order]
            if self.graph_backend == "cuda":
                from matris.model.op.graph import build_graph_tensors_gpu

                ptr = torch.cat(
                    (
                        torch.zeros(1, device=pos.device, dtype=torch.int64),
                        torch.bincount(pair[:, 0], minlength=count).cumsum(0),
                    )
                )
                tensors = build_graph_tensors_gpu(
                    pair.T.to(torch.int32).contiguous(),
                    ptr.to(torch.int32).contiguous(),
                    image.contiguous(),
                    distance.contiguous(),
                    line_cutoff=self.line_cutoff,
                )
            else:
                tensors = _build_graph_tensors_torch(
                    count, pair, image, distance, self.line_cutoff
                )
            atom_graph, d2u, u2d, line_graph = [t.to(pos.device) for t in tensors]
            dtype = next(self.model.parameters()).dtype
            graphs.append(
                RadiusGraph(
                    graph_id=index,
                    mp_id=None,
                    composition=None,
                    atomic_number=data.atomic_numbers[start : start + count].to(
                        torch.int32
                    ),
                    atom_frac_coord=torch.linalg.solve(
                        cell.T, pos[start : start + count].T
                    ).T.to(dtype),
                    lattice=cell.to(dtype),
                    neighbor_image=image.to(dtype),
                    atom_graph=atom_graph,
                    directed2undirected=d2u,
                    undirected2directed=u2d,
                    line_graph=line_graph,
                    atom_graph_cutoff=self.cutoff,
                    line_graph_cutoff=self.line_cutoff,
                )
            )
            start += count
        with torch.enable_grad():
            prediction = self.model(
                graphs,
                task="ef",
                is_training=False,
                mode=self.mode,
                activation_checkpoint=True,
                tf32=False,
            )
        energy = prediction["e"]
        if self.model.is_intensive:
            energy = energy * prediction["atoms_per_graph"]
        raw = {
            "energy": energy.reshape(-1, 1).detach(),
            "forces": torch.cat(prediction["f"]).detach(),
        }
        return self.adapt_output(raw, data)
