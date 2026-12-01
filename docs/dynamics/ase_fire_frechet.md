# ASE-compatible FIRE with Frechet generalized coordinates

This opt-in extension preserves the existing FIRE optimizer. Import
`ASECompatibleFIRE` from `nvalchemi.dynamics.optimizers.ase_fire`, the optional
`CHGNetFrechet` adapter from `nvalchemi.models.chgnet_frechet`, and `decode` /
`pullback` from `nvalchemi.dynamics.filters.frechet`.

## Data contract

Construct float64 generalized positions `[u; N log(F)]` with three virtual
nodes, initialized to `[initial_positions; zeros(3,3)]`. Store the reference
cell H0 in `cell`, real atomic numbers followed by three dummy hydrogen values,
unit masses and zero generalized velocities. Do not attach a physical neighbor
hook to this generalized batch. The adapter excludes virtual nodes and builds
each physical graph from decoded coordinates. Sampler atom budgets should
count physical atoms only. ConvergenceHook.from_fmax then includes atom and cell
generalized forces. Dynamic admission resets FIRE state for new systems.

## FIRE behavior

Updates are massless, as in ASE geometry optimization. The first update does not
shrink dt. The positive-power counter is tested before increment, and maxstep
limits the norm of the full system displacement, not individual nodes. No dt_min
clamp is applied. Other FIRE state arrays retain user-specified parameters.
Only float64 generalized positions are supported in this initial extension.

## Scope and validation

Cell filtering currently supports zero external pressure, full strain freedom,
and unconstrained atoms. Nonzero pressure, strain masks, fixed-volume constraints
and magnetic-moment assignment are not implemented. CHGNet is optional and must
be installed separately. No claim of bitwise identical relaxation paths is made:
batched float32 model inference and matrix functions can change trajectories.

Tests compare identity/shear generalized forces against ASE and 30 FIRE updates
including clipping, resets and dt growth. A 2576-structure run reduced energy MAE
relative to ASE FIRE/Frechet (100 steps) from 23.338 to 3.700 meV/atom; jointly
converged subset MAE was 0.516 meV/atom. These are endpoint differences, not model
single-point errors. Benchmark data and model checkpoints are not committed.
