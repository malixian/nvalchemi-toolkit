# MatRIS energy/force inference

MatRISWrapper follows MACEWrapper and consumes full COO neighbors supplied by NeighborListHook. It produces total energy (eV) and forces (eV/Angstrom) only. Call eval() before use. No stress, training, embeddings or differentiable pipeline claim.

Default graph_backend="torch_reference" assembles reverse-edge and three-body topology in device-local Torch tensors. Explicit graph_backend="cuda", mode="fast" requires NVIDIA CUDA. CPU/HIP migration is validated at forward entry; there is no silent CPU fallback. Invertible cells are required, including for nonperiodic systems.

External MatRIS reference: HPC-AI-Team/MatRIS SHA37150689e554df771f0cdb6568cbe999f5b9c181. Its declared ops dependency is <0.5, whereas toolkit v0.3.0 requires >=0.5. The wrapper avoids MatRIS neighbor search by consuming toolkit hook COO data; compatibility with ops0.5 is verified by scoped numerical tests, not claimed as clean full-package dependency resolution.

```python
from nvalchemi.models import MatRISWrapper
from nvalchemi.hooks import NeighborListHook
from nvalchemi.dynamics import FIRE, ConvergenceHook, DynamicsStage
model = MatRISWrapper.from_checkpoint(device="cuda:0", graph_backend="cuda", mode="fast").eval()
fire = FIRE(model=model, dt=0.1, n_steps=100, convergence_hook=ConvergenceHook.from_fmax(0.1))
fire.register_hook(NeighborListHook(model.model_config.neighbor_config, max_neighbors=512, stage=DynamicsStage.BEFORE_COMPUTE))
```
