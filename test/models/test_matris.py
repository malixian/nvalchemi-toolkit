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

from __future__ import annotations

import numpy as np
import pytest
import torch

from nvalchemi.models.matris import MatRISWrapper, _build_graph_tensors_torch


def test_graph_reference_matches_matris():
    pytest.importorskip("matris")
    from matris.graph.converter import build_graph_tensors

    pair = torch.tensor([[0, 1], [1, 0], [0, 0], [0, 0]], dtype=torch.long)
    image = torch.tensor(
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=torch.int32
    )
    distance = torch.tensor([1.0, 1.0, 2.0, 2.0])
    actual = _build_graph_tensors_torch(2, pair, image, distance, 3.0)
    expected = build_graph_tensors(
        2,
        pair[:, 0].numpy(),
        pair[:, 1].numpy(),
        image.numpy(),
        distance.numpy(),
        line_cutoff=3.0,
    )
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.numpy(), e.numpy())


def test_missing_reverse_fails():
    with pytest.raises(ValueError, match="reverse"):
        _build_graph_tensors_torch(
            2,
            torch.tensor([[0, 1]]),
            torch.zeros(1, 3, dtype=torch.int32),
            torch.ones(1),
            3.0,
        )


def test_empty_graph():
    result = _build_graph_tensors_torch(
        1,
        torch.empty(0, 2, dtype=torch.long),
        torch.empty(0, 3, dtype=torch.int32),
        torch.empty(0),
        3.0,
    )
    assert [tuple(t.shape) for t in result] == [(0, 2), (0,), (0,), (0, 5)]


@pytest.mark.parametrize(
    "graph_backend,mode,device",
    [
        ("torch_reference", "torch", "cpu"),
        ("torch_reference", "torch", "cuda:0"),
        ("cuda", "fast", "cuda:0"),
    ],
)
def test_real_model_parity(graph_backend, mode, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if graph_backend == "cuda" and torch.version.hip is not None:
        pytest.skip("NVIDIA-only graph backend")
    torch.set_num_threads(2)
    pytest.importorskip("matris")
    from types import SimpleNamespace

    from ase.build import bulk

    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.hooks import NeighborListHook

    wrapper = MatRISWrapper.from_checkpoint(
        device=device, graph_backend=graph_backend, mode=mode
    ).eval()
    atoms = [bulk("Si", "diamond", a=5.43), bulk("Cu", "fcc", a=3.6)]
    atoms[0].positions[0, 0] += 0.08
    data = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.tensor(a.positions, dtype=torch.float32),
                atomic_numbers=torch.tensor(a.numbers),
                cell=torch.tensor(a.cell.array, dtype=torch.float32)[None],
                pbc=torch.tensor(a.pbc)[None],
            )
            for a in atoms
        ],
        device=device,
    )
    NeighborListHook(
        wrapper.model_config.neighbor_config,
        max_neighbors=512,
    )(SimpleNamespace(batch=data), None)
    from pymatgen.io.ase import AseAtomsAdaptor

    graphs = [
        wrapper.model.graph_converter(
            AseAtomsAdaptor.get_structure(a), mode="torch", device=device
        ).to(device)
        for a in atoms
    ]
    prediction = wrapper.model(graphs, task="ef", is_training=False, mode="torch")
    energy = prediction["e"]
    if wrapper.model.is_intensive:
        energy = energy * prediction["atoms_per_graph"]
    expected = {
        "energy": energy.reshape(-1, 1).detach(),
        "forces": torch.cat(prediction["f"]).detach(),
    }
    with torch.no_grad():
        actual = wrapper(data)
    assert set(actual) == {"energy", "forces"}
    for k in actual:
        torch.testing.assert_close(
            actual[k].double(), expected[k].double(), atol=2e-4, rtol=2e-4
        )
    wrapper.model_config.active_outputs = {"energy"}
    assert set(wrapper(data)) == {"energy"}


def test_duplicate_edges_fail():
    with pytest.raises(ValueError, match="Duplicate"):
        _build_graph_tensors_torch(
            2,
            torch.tensor([[0, 1], [0, 1], [1, 0]]),
            torch.zeros(3, 3, dtype=torch.int32),
            torch.ones(3),
            3.0,
        )


def test_cuda_backend_rejects_cpu():
    pytest.importorskip("matris")
    model = torch.nn.Linear(1, 1)
    model.config = {"pairwise_cutoff": 6.0, "three_body_cutoff": 4.0}
    with pytest.raises(ValueError, match="NVIDIA"):
        MatRISWrapper(model, graph_backend="cuda")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA migration check",
)
def test_cuda_options_rejected_after_cpu_migration():
    pytest.importorskip("matris")
    from nvalchemi.data import AtomicData

    model = torch.nn.Linear(1, 1, device="cuda:0")
    model.config = {"pairwise_cutoff": 6.0, "three_body_cutoff": 4.0}
    wrapper = MatRISWrapper(model, mode="fast", graph_backend="cuda").eval().cpu()
    data = AtomicData(
        positions=torch.zeros(1, 3), atomic_numbers=torch.ones(1, dtype=torch.long)
    )
    with pytest.raises(ValueError, match="NVIDIA"):
        wrapper(data)


def test_public_export():
    from nvalchemi.models import MatRISWrapper as public_wrapper

    assert public_wrapper is MatRISWrapper
