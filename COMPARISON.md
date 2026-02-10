# FermiNet vs PeriodicWave: Detailed Comparison

**Reference paper for PeriodicWave:** M. Geier, K. Nazaryan, T. Zaklama, L. Fu, Phys. Rev. B 112, 045119 (2025)

---

## 1. Architectural Changes PeriodicWave Claims Over FermiNet

### 1A. CustomPsiformer: Decoupled Attention and MLP Dimensions

| Aspect | FermiNet Psiformer | PeriodicWave CustomPsiformer |
|--------|-------------------|------------------------------|
| Token/embedding dimension | `num_heads * heads_dim` (e.g., 4×64=256) | `mlp_dim` (e.g., 64 or 128), independent of attention |
| Attention Q/K dimension | `heads_dim` per head | `attn_dim` per head (separate param) |
| Value dimension | Same as `heads_dim` | `value_dim` (separate param, can differ from `attn_dim`) |
| Attention output projection | `num_heads * heads_dim → num_heads * heads_dim` | `num_heads * value_dim → mlp_dim` |
| MLP hidden dims | Tuple of arbitrary sizes (e.g., `(256,)`) | Fixed to `mlp_dim` throughout |
| MLP activation | Hard-coded `tanh` | Configurable: TANH, ELU, or GELU |
| MLP depth per layer | Single hidden layer | Configurable via `num_perceptrons_per_layer` (default 2) |
| Flash Attention | Not used | Uses `jax.nn.dot_product_attention` (auto Flash Attention) |

**Where in code:**
- FermiNet: `ferminet/psiformer.py:71-141` — `make_multi_head_attention` takes `num_heads, heads_dim`, computes `qkv_hiddens = num_heads * heads_dim`, projects Q/K/V all to the same `qkv_hiddens` dimension.
- PeriodicWave: `periodicwave/CustomPsiformer.py:83-134` — `make_multi_head_attention` takes separate `num_heads, embed_dim, attn_dim, value_dim, num_electrons`. Q/K project to `num_heads * attn_dim`, V projects to `num_heads * value_dim`.

**Critical evaluation:**

The decoupling of `attn_dim` from `value_dim` from `mlp_dim` is a genuine architectural improvement. In the original Psiformer, the token dimension is rigidly set to `num_heads * heads_dim`, which couples the attention capacity to the MLP width. For small systems (few electrons), this forces an awkward tradeoff: either you have large attention heads with a wastefully wide MLP, or a small MLP that constrains attention expressiveness. PeriodicWave breaks this coupling, allowing e.g. `attn_dim=16, value_dim=16, mlp_dim=64` — keeping attention lightweight while maintaining MLP capacity.

However, the **practical benefit is modest for the problems studied** (2D electron gas with ~6-12 electrons). The typical configs use `attn_dim=16, value_dim=16, mlp_dim=64` — these are very small networks. The rigidity of FermiNet's Psiformer would only become a real bottleneck at larger scale.

The switch to `jax.nn.dot_product_attention` (Flash Attention) is a straightforward performance optimization. It reduces memory from O(N²) to O(N) and is faster on GPUs, but doesn't change expressiveness. For few-electron systems this is negligible; it matters for larger electron counts.

The configurable activation function (GELU default) is a minor tweak. GELU is smoother than tanh, which may help gradient flow, but this is a marginal effect for these network sizes.

### 1B. SlaterNet: A New Simpler Architecture (No Attention)

**Where in code:** `periodicwave/SlaterNet.py` — entirely new, no FermiNet equivalent.

PeriodicWave introduces `SlaterNet`, a feed-forward MLP-only architecture (no self-attention) that is explicitly designed to represent unrestricted Hartree-Fock wavefunctions when `determinants=1`. This is novel relative to FermiNet.

The architecture is: embed one-electron features → stacked MLP layers with residual connections → optional LayerNorm → project to orbitals → single determinant.

**Critical evaluation:**

This is a **useful baseline** rather than an improvement. Having a cheap Hartree-Fock-level ansatz in the same framework allows:
1. Benchmarking the correlation energy captured by the full Psiformer
2. Generating initial wavefunctions for pretraining (though PeriodicWave doesn't seem to use it this way)
3. Understanding single-particle physics before adding correlations

However, this is not "improving the architecture" — it's adding a deliberately less expressive architecture for a different purpose. Any VMC practitioner could implement this in a few hours. Its main value is convenience.

### 1C. MLP Structure Changes

In FermiNet's `psiformer.py:145-170`, the MLP uses `dims_one_in = [embed_dim, *mlp_hidden_dims]` and `dims_one_out = [*mlp_hidden_dims, embed_dim]` — it goes embed→hidden→embed with tanh activations at every layer including the output.

In PeriodicWave's `CustomPsiformer.py:137-187`, the MLP with `num_perceptrons_per_layer > 1` uses `mlp_dim → mlp_dim` layers throughout (no contraction back to embed_dim, since embed_dim = mlp_dim by construction). The activation function is applied at every layer.

**Critical evaluation:** This is essentially the same computation rewritten with the assumption that token dimension equals MLP dimension. It's cleaner but not fundamentally different. The multiple perceptrons per layer with residual connections only around the block (not per-perceptron) is a standard design choice.

---

## 2. New Features PeriodicWave Introduces

### 2A. 2D Ewald Summation (`pbc/hamiltonian.py`)

**Where in code:** `periodicwave/pbc/hamiltonian.py:62-177`

FermiNet's `pbc/hamiltonian.py` implements **3D Ewald summation** for cubic periodic systems. PeriodicWave completely replaces this with a **2D Ewald summation** (`make_2DCoulomb_potential`), appropriate for quasi-two-dimensional electron systems.

Key differences:
- Uses `erfc(γ^{1/2} |G|/(2γ^{1/2})) / |G|` in reciprocal space instead of `exp(-G²/4γ)/G²` (the 2D vs 3D Ewald kernel)
- Area instead of volume for normalization
- Different Madelung constant calculation with 2D-specific q=0 correction term (`phi_S_q0`)
- No atom-electron or atom-atom potential terms (designed for homogeneous electron gas)

**Critical evaluation:** This is a **necessary and physically correct** adaptation for 2D systems, not just a "nice to have." You cannot use the 3D Ewald sum for a 2D system — the physics is fundamentally different (the 2D Coulomb kernel `1/r` has different long-range behavior in 2D periodic systems than 3D). This is the single most important physics contribution of PeriodicWave.

### 2B. Triangular Moire Potential (`pbc/hamiltonian.py:38-60`)

**Where in code:** `periodicwave/pbc/hamiltonian.py:38-60` — `make_triangular_potential`

This adds a triangular periodic external potential:
```
V(r) = -2V₀ Σᵢ [cos(g₁·rᵢ + φ) + cos(g₂·rᵢ + φ) + cos(g₃·rᵢ + φ)]
```
where g₁, g₂, g₃ are related by 120° rotation on a triangular lattice, V₀ is the potential strength, and φ is a phase controlling the potential shape (honeycomb vs triangular sites).

This is used via the `CoulombMoire` potential type to study electrons in moiré heterostructures.

**Critical evaluation:** This is a **domain-specific but physically important** addition. Moiré physics is a major topic in condensed matter (twisted bilayer graphene, TMD heterobilayers). Having the triangular potential built in makes the code directly applicable to studying Wigner crystallization, Mott insulating states, and other correlated phases in moiré systems. The `phi` parameter that controls the potential shape (whether minima form triangular vs. honeycomb lattice) is a nice touch for studying the full phase diagram.

### 2C. Lattice Utilities (`pbc/lattices.py`)

**Where in code:** `periodicwave/pbc/lattices.py`

New utilities for constructing:
- Square lattice supercells
- Triangular lattice supercells with C6-symmetric choices for N=3,12,21,27 unit cells
- Mapping positions back to the first unit cell (`send_positions_to_first_unit_cell`)

**Critical evaluation:** These are small but useful utilities. The C6-symmetric supercell choices (e.g., the `M = [[1,1],[2,-1]]` matrix for N=3) are physically motivated — they preserve the point group symmetry of the triangular lattice, which matters for avoiding finite-size symmetry-breaking artifacts.

### 2D. Unit Conversion Utilities

**Where in code:** `periodicwave/configs/run_2deg_triangular_potential.py:41-79` and `evaluate-density.py:20-58`

The `convert_moire_scales` function converts experimental moiré system parameters (effective mass, dielectric constant, lattice constant in nm, potential strength in meV) to the dimensionless natural units used internally by the code.

**Critical evaluation:** This is a convenience function, but it's scientifically valuable because it makes the code directly connectable to experiments. Users can input lab-measurable quantities rather than needing to derive dimensionless parameters themselves.

### 2E. Density and Correlation Analysis Tools

**Where in code:**
- `evaluate-density.py` — loads checkpoints, plots electron density and density-density correlation function
- `evaluate-energies.py` — loads training CSV, plots energy convergence

**Critical evaluation:** These are post-processing scripts for visualizing results. The density-density correlator `⟨n(R+dr/2)n(R-dr/2)⟩` is a standard diagnostic for detecting crystallization. These are useful but routine analysis tools.

### 2F. 2D Jastrow Factor with Correct Cusp Conditions

**Where in code:** `periodicwave/jastrows.py:41-52` vs `ferminet/jastrows.py:32-60`

FermiNet's Jastrow uses hard-coded 3D cusp conditions: parallel=1/4, antiparallel=1/2.
PeriodicWave adds dimension-dependent cusp conditions:
- 3D: parallel=U/4, antiparallel=U/2 (standard Kato conditions)
- 2D: parallel=U/3, antiparallel=U

where U is the interaction strength (not necessarily 1 in natural units with moiré scales).

Also adds `SIMPLE_EE_SHORTRANGE` Jastrow type (declared in enum but not fully implemented in the code shown).

**Critical evaluation:** The 2D cusp conditions are **physically necessary** for correct 2D Coulomb systems. In 2D, the cusp condition is different because the wavefunction's behavior near electron coalescence depends on dimensionality. The interaction_strength parameter is also important when using non-atomic units (e.g., moiré natural units). This is a small but essential fix.

### 2G. Forward Laplacian via folx Integration

**Where in code:** `periodicwave/pbc/hamiltonian.py:221-244`

PeriodicWave's PBC local energy directly integrates the `folx` forward Laplacian library as a first-class option (`laplacian_method='folx'`), with explicit handling of both complex and real wavefunctions. The complex-valued folx path decomposes the Laplacian of a complex function into real/imaginary parts using the chain rule.

FermiNet also has folx support in `hamiltonian.py`, but PeriodicWave's PBC version handles it more explicitly with the complex decomposition.

**Critical evaluation:** Using forward Laplacian (`folx`) instead of the default jvp(grad) approach is an O(N) vs O(N²) improvement in computing the kinetic energy. This is standard practice in modern neural-network QMC codes and not specific to PeriodicWave, but the clean integration with complex wavefunctions for PBC is useful.

### 2H. Spin Updates in MCMC

**Where in code:** `periodicwave/mcmc.py:33-96`

PeriodicWave's `mh_accept` takes both positions and spins as arguments, and `mh_update` tracks `spins_new` alongside `x_new`. Although the actual spin-flip logic is set to `spins2 = spins1` (no flips), the infrastructure is set up to support spin-flip MCMC in the future.

FermiNet's MCMC does not update spins at all during sampling.

**Critical evaluation:** The spin-flip infrastructure is forward-looking but currently unused (`spins2 = spins1`). In fixed-magnetization VMC (which both codes do), spin flips are not needed. This would matter if someone wanted to implement grand-canonical or spin-fluctuation sampling in the future.

### 2I. Custom Logging and Config Saving

**Where in code:** `periodicwave/utils/custom_logging.py`, `periodicwave/utils/jax_utils.py`

Adds device info logging and JSON-based config saving/loading. The config is saved before training starts, making runs reproducible.

### 2J. Adaptive MCMC Move Width (Simplified)

**Where in code:** PeriodicWave removes `update_mcmc_width` from mcmc.py and handles adaptive width updates directly in `train.py`.

FermiNet has a dedicated `update_mcmc_width` function in mcmc.py with configurable frequency and thresholds. PeriodicWave simplifies this.

---

## 3. Condensed Matter Theory Tools/Adaptations

PeriodicWave is specifically designed for 2D condensed matter problems. The condensed matter-specific tools are:

1. **2D Ewald summation** (`pbc/hamiltonian.py:62-177`) — Correct long-range Coulomb treatment for 2D periodic electron systems. This is the core physics enabler.

2. **Triangular moiré potential** (`pbc/hamiltonian.py:38-60`) — Directly models TMD moiré heterostructures, enabling study of:
   - Wigner crystallization
   - Mott insulating phases
   - Charge-ordered states
   - Phase transitions tuned by potential strength V₀ and shape φ

3. **Triangular/C6-symmetric supercells** (`pbc/lattices.py:41-79`) — Crucial for preserving lattice symmetries. The hard-coded M matrices for N=3,12,21,27 ensure the supercell has the full point group of the triangular lattice.

4. **SI-to-natural-unit conversion** (`convert_moire_scales`) — Bridges between experimental parameters (effective mass, dielectric constant, lattice constant) and the dimensionless Hamiltonian.

5. **2D cusp conditions in Jastrow** (`jastrows.py:45-51`) — Correct electron coalescence behavior for 2D Coulomb interaction.

6. **Complex wavefunctions as default** — The configs set `cfg.network.complex = True`, which is essential for periodic systems where the Bloch phase makes the wavefunction inherently complex.

7. **Null envelope as default for PBC** — The configs use `make_null_envelope` instead of `make_multiwave_envelope`, appropriate for the homogeneous electron gas where there are no atoms to center envelopes on.

8. **Density/correlation visualization** (`evaluate-density.py`) — Post-processing for detecting crystallization and charge order.

These collectively make PeriodicWave a focused tool for studying **2D correlated electron systems in moiré heterostructures**, which is a specific and active area of condensed matter research.

---

## 4. Features in FermiNet That Were Removed in PeriodicWave

### 4A. Molecular Systems Support (Major)

**Removed files/features:**
- `ferminet/utils/system.py` — Atom/molecule specification (`Atom` dataclass, molecule parsing)
- `ferminet/utils/elements.py` — Periodic table, atomic properties
- `ferminet/utils/gto.py` — Gaussian-type orbital evaluation
- `ferminet/utils/scf.py` — PySCF Hartree-Fock interface
- `ferminet/utils/units.py` — Unit conversion for molecules
- `ferminet/utils/pseudopotential.py` — Effective core potential support
- `ferminet/pseudopotential.py` — Pseudopotential Hamiltonian
- `ferminet/sto.py` — Slater-type orbital evaluation
- All molecule configs: `atom.py, c2h4.py, ch4.py, diatomic.py, h4.py, hcl.py, hn.py, nh3.py, organic.py`

FermiNet supports arbitrary molecules with real atoms. PeriodicWave removed all of this because it focuses exclusively on 2D electron gas systems.

**Worth keeping?** Arguably yes if generality is valued. The molecular infrastructure would be needed for studying real periodic crystals (not just electron gas), such as solid hydrogen, lithium, or any material with atoms in the unit cell. However, for the specific goal of moiré materials, atoms are not needed because the electrons move in a smooth external potential rather than near atomic nuclei.

### 4B. Pretraining (`pretrain.py`) (Major)

FermiNet includes a full pretraining module that initializes the neural network to match Hartree-Fock orbitals from PySCF before VMC optimization begins. This is crucial for convergence on molecular systems.

**Worth keeping?** For PBC electron gas, HF pretraining via PySCF is not directly applicable (PySCF doesn't handle the same Hamiltonian). However, the concept is valuable — PeriodicWave's `SlaterNet` could in principle be trained first and used to initialize the Psiformer. The lack of any pretraining strategy may hurt convergence for larger systems.

### 4C. Excited States Support (Major)

**Removed:**
- `ferminet/loss.py:442-611` — `make_energy_overlap_loss` for excited states via penalty method
- `states` parameter in Psiformer options and network construction
- All excited state configs: `ferminet/configs/excited/`
- `state_scale` parameter handling in forward pass

FermiNet has a full implementation of the penalty-method approach for computing excited states (orthogonality penalty on overlap matrix S_ij).

**Worth keeping?** Absolutely. Excited states are essential for understanding spectroscopy, optical properties, and quasiparticle gaps in condensed matter systems. For moiré materials, the excitation spectrum is directly relevant to understanding correlated insulating gaps and magnon spectra. This is the single most significant capability loss.

### 4D. WQMC Loss (`make_wqmc_loss`) (Moderate)

**Removed from:** `ferminet/loss.py:288-439`

FermiNet includes a Wasserstein Quantum Monte Carlo loss function that uses the gradient of the local energy (∇E_L) to construct a position-space score function for improved optimization. This loss uses `jnp.tanh(jax.lax.stop_gradient(grad_e_l))` as a score estimator.

**Worth keeping?** Potentially. WQMC is a recent innovation (Li et al.) that addresses the high variance of VMC gradients. Whether it helps for periodic systems hasn't been systematically studied, but it's a promising research direction.

### 4E. Envelope Variety (Minor)

**Removed envelopes:**
- `BOTTLENECK` envelope (`make_bottleneck_envelope`) — linear projection of shared envelopes
- `STO` envelope (`make_sto_envelope`) — Slater-type orbital envelope (exp(-σr) × rⁿ)
- `STO_POLY` envelope (`make_sto_poly_envelope`) — polynomial × exponential envelope

PeriodicWave keeps only: ISOTROPIC, DIAGONAL, FULL, NULL.

**Worth keeping?** Not for PBC electron gas (which uses NULL envelope). The STO envelopes are specific to molecular systems with real atoms. The BOTTLENECK envelope is a memory optimization that's irrelevant for the small systems PeriodicWave targets.

### 4F. 3D PBC Support (Moderate)

**Removed:**
- `ferminet/pbc/envelopes.py` — `make_multiwave_envelope`, `make_kpoints` for 3D PBC
- 3D Ewald summation in `ferminet/pbc/hamiltonian.py`
- 3D HEG config (`ferminet/configs/heg.py`)

FermiNet supports 3D periodic boundary conditions with Bloch-wave envelopes. PeriodicWave is strictly 2D.

**Worth keeping?** Yes, if one wants to study 3D periodic systems (bulk metals, 3D crystals). The multiwave envelope `Σ σ_{2i} cos(k_i·r) + σ_{2i+1} sin(k_i·r)` is the correct way to build Bloch symmetry into the wavefunction for 3D PBC.

### 4G. Asymmetric MCMC Proposals (Minor)

**Removed:** `ferminet/mcmc.py:30-46, 127-140` — `_harmonic_mean` and the atom-centered asymmetric move proposal.

FermiNet's MCMC can scale the step size per-electron based on the harmonic mean distance to nuclei, improving acceptance ratios near atoms.

**Worth keeping?** Not for electron gas (no atoms), but yes for any future extension to real periodic materials.

### 4H. Density Matrix Estimation (Minor)

**Removed:** `ferminet/density.py`

FermiNet includes a module for estimating density matrices from the wavefunction.

### 4I. Observables Module (Minor)

**Removed:** `ferminet/observables.py`

General-purpose observable estimation infrastructure.

### 4J. Test Suite (Moderate)

FermiNet has extensive tests: `tests/envelopes_test.py`, `tests/networks_test.py`, `tests/psiformer_test.py`, `tests/train_test.py`, `tests/hamiltonian_test.py`, `pbc/tests/`. PeriodicWave has no test files.

**Worth keeping?** Obviously yes. The lack of tests makes PeriodicWave harder to validate and maintain.

### 4K. `max_vmap_batch_size` in Loss (Minor)

FermiNet's `make_loss` supports `max_vmap_batch_size` via `folx.batched_vmap` for memory-constrained devices. PeriodicWave hardcodes `jax.vmap` without batching.

### 4L. `rescale_inputs` Option (Minor)

FermiNet supports `rescale_inputs` (log-scaling of distances) for numerical stability. Removed in PeriodicWave.

### 4M. `full_det` Option (Minor)

FermiNet's `BaseNetworkOptions` has a `full_det` flag to use full (not block-diagonal) determinants. PeriodicWave removes this parameter (behavior depends on config but the option is gone).

---

## 5. Summary

**PeriodicWave is a specialization of FermiNet for 2D condensed matter**, not a general improvement. Its genuine contributions are:

1. **Physics**: 2D Ewald summation, triangular moiré potential, 2D Jastrow cusps
2. **Architecture**: Decoupled attention/MLP dimensions, Flash Attention, configurable activations
3. **Tooling**: Moiré unit conversion, lattice construction, density visualization

Its genuine losses relative to FermiNet are:

1. **Molecules**: All atomic/molecular support removed
2. **Excited states**: Penalty method for orthogonal states removed
3. **3D PBC**: Bloch-wave envelopes and 3D Ewald removed
4. **Pretraining**: HF initialization removed
5. **Testing**: No test suite
6. **WQMC**: Alternative loss function removed

The architectural changes (decoupled dimensions, Flash Attention, GELU) are real but **incremental** — they don't represent a fundamentally new ansatz design. The physics contributions (2D Ewald, moiré potential, 2D cusps) are the most valuable and non-trivial parts of PeriodicWave.
