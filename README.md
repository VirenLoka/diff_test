# GEOM Joint 3D + Graph Diffusion

An unconditional molecular diffusion model for the GEOM dataset. The denoiser is an
E(3)-equivariant **graph attention transformer**, and the training objective unrolls
multiple reverse diffusion steps and backpropagates through the whole chain at once, so
the model is optimised for *where the trajectory lands* rather than only for local
denoising quality.

All commands below are run from the `geom_diffusion/` project root.

---

## 1. Install

```bash
pip install -r requirements.txt
```

No `torch_geometric` / DGL dependency: batches are dense and padded, which is what the
all-pairs attention and the `[B, N, N]` bond diffusion want anyway.

## 2. Get the data

```bash
cd data && wget https://dataverse.harvard.edu/api/access/datafile/4327252 && tar -xzf 4327252
```

That produces `data/rdkit_folder/` (~47 GB compressed):

```
rdkit_folder/
  summary_drugs.json      # smiles -> {"pickle_path": "drugs/xxx.pickle", ...}
  summary_qm9.json
  drugs/*.pickle          # {"conformers": [{"rd_mol": <rdkit Mol>, "boltzmannweight": ...}, ...]}
  qm9/*.pickle
```

`data.geom_root` accepts either that directory or its parent.

## 3. Verify the install (do this first)

```bash
python smoke_test.py --device cuda
```

Runs in seconds on synthetic data — no download needed. It checks forward shapes, E(3)
equivariance, bond-head symmetry, that a single backward through the unrolled rollout
reaches every parameter, and that sampling works. **Run this before spending hours on
preprocessing.**

## 4. Preprocess

```bash
python preprocess.py --config configs/default.yaml
```

Reading ~300k pickles per epoch would dominate training, so this makes one parallel
streaming pass and writes flat binary arrays that training opens with `np.memmap`.
Nothing is fully materialised in RAM, so it runs in a few GB regardless of archive size.
It also computes the dataset marginals and molecule-size histogram the diffusion needs.

Smoke-test the data path on a small slice first:

```bash
python preprocess.py --set data.limit_molecules=2000 data.cache_dir=data/geom_tiny
```

Splits are hashed **per molecule**, so conformers of the same molecule never straddle
train/val/test.

## 5. Train

```bash
python train.py --config configs/default.yaml
```

Anything is overridable inline:

```bash
python train.py --set training.batch_size=16 rollout.steps=8 model.d_model=384
```

Outputs land in `runs/<run_name>/`: `train.log`, `metrics.csv`, `history.jsonl`,
TensorBoard events, plus `last.pt` / `best.pt`.

## 6. Sample

```bash
python inference.py --checkpoint runs/geom_drugs/best.pt --num-samples 1000
```

Writes `samples.sdf` (with 3D coordinates), `samples.smi` and `metrics.json`
(validity / uniqueness / connectivity / novelty). Uses EMA weights by default.

---

## Design

### What gets diffused

Three variables, jointly, in one model:

| Variable | Shape | Process |
|---|---|---|
| positions | `[B, N, 3]` | Gaussian DDPM in a **zero centre-of-mass subspace** (translation invariant) |
| atom types | `[B, N]` | discrete D3PM whose limit is the **dataset marginal**, not uniform |
| formal charges | `[B, N]` | same discrete process |
| bond types | `[B, N, N]` | same, applied symmetrically over unordered pairs |

Because bonds are an explicit diffused variable, "is this a chemically valid molecule" is
a question you can ask of the model's own output — no distance-threshold bond inference.

The discrete kernel is `Q_t = a_t·I + (1 − a_t)·1·mᵀ`. That family is closed under
composition, so the posterior stays closed-form for **strided** jumps `t → s`, not just
`s = t − 1`, and never needs a materialised `K × K` matrix per step. This is what makes
a 5-step rollout across a 500-step schedule cheap. (`diffusion.marginal_posterior`; it is
checked against the explicit D3PM matrices to ~1e-7.)

### The denoiser (`model.py`)

Each layer carries three interacting tracks:

- **nodes** `[B, N, D]` — multi-head attention over all atom pairs, with a per-head
  additive bias from the edge track, plus an edge-message pathway that pulls bond
  identity directly into the node update.
- **edges** `[B, N, N, De]` — updated from a *symmetric* function of the endpoint node
  states (`h_i + h_j`, `|h_i − h_j|`) and a learnable radial basis over the distance. The
  bond head is therefore symmetric by construction, not by post-hoc averaging.
- **coordinates** `[B, N, 3]` — updated only along relative vectors `x_i − x_j`, scaled by
  rotation-invariant weights.

The accumulated coordinate displacement *is* the predicted noise, so it is rotation
**equivariant** and translation **invariant** by construction. No rotation augmentation is
needed (`data.random_rotation` defaults to `false` for exactly this reason), and the
smoke test asserts the property numerically.

Time conditioning is AdaLN, and every residual branch has a zero-initialised gate so each
block starts as the identity.

### The multi-step rollout objective

This is the part that differs from a standard diffusion trainer.

Per optimizer step (`training.mode: rollout`, `backprop.mode: every_n_steps` — both
defaults):

1. Noise a real molecule to a random `t_start`.
2. Unroll `rollout.steps` reverse steps **with the autograd graph kept live** across all
   of them.
3. Compute the loss and call `backward()` **once**, through the entire chain.

`rollout.schedule: strided_to_zero` spreads those jumps evenly from `t_start` down to
`t = 0`, so every rollout terminates on a *complete* molecule. That is what makes the
terminal chemistry penalty meaningful: gradients from "the molecule you ended up with is
over-valent" propagate back through every step that produced it.

**Crossing discrete sampling.** Categorical variables are carried as distributions, and
each step samples with straight-through Gumbel-softmax (`rollout.categorical_sampler:
gumbel_st`) — hard one-hot forward, soft gradient backward. A hard `argmax` would sever
the chain and defeat the objective. `soft` (no sampling) and `hard` (no gradient) are also
available.

**Memory.** Keeping `n` transformer forwards live is the cost. `rollout.grad_checkpointing`
(on by default) recomputes each step's forward during backward instead of storing it. If
you still OOM, in order of preference: lower `rollout.steps`, lower `training.batch_size`,
enable `model.layer_checkpointing`, then lower `model.d_model`.

**The fallback.** `backprop.mode: per_step` backpropagates and steps the optimizer after
each reverse step, detaching in between. Cheap in memory, but gradients never cross a step
boundary, so the model cannot learn how an early step shapes the final molecule.
`training.mode: single_step` drops to the plain DDPM objective, useful as a baseline or a
warm-up.

### The validity objective

`loss.valency_weight` adds a differentiable over-valence penalty on the final rollout
state. Expected valence per atom is `Σ_j Σ_b p(bond_ij = b) · order(b)`; the allowance is
the type-expectation of the max valence, shifted by expected formal charge (so `N⁺` may
take 4 bonds and `O⁻` only 1). Only the *excess* is penalized — correctly unsaturated
atoms are never pushed toward saturation. Kekulized bonds (`data.kekulize: true`) keep
bond orders integral so this stays exact.

`loss.isolated_weight` (off by default) additionally discourages disconnected atoms.

RDKit validity / uniqueness / connectivity / novelty are logged as *metrics* every
`training.sample_every_epochs`, and are never part of the loss.

### Conditioning hook

Unconditional today, but wired end to end:

- Preprocessing already stores per-conformer scalars (`relativeenergy`,
  `boltzmannweight`, `totalenergy`, `ensembleenergy`), so **turning on conditioning does
  not require re-preprocessing**.
- Set `data.conditioning.enabled: true` and list `properties`; the dataset emits a
  normalized vector, the model projects it and adds it to the time embedding that drives
  every AdaLN.
- `data.conditioning.dropout_prob` trains the unconditional branch for classifier-free
  guidance; `sampling.guidance_scale` uses it.

For a different conditioning signal (a protein pocket, a target property), the only new
code needed is producing a `cond` vector in the dataset — the model side already accepts
arbitrary `cond_dim`.

---

## Layout

| File | Role |
|---|---|
| `config.py` | YAML loading, `_base_` inheritance, dotted CLI overrides |
| `chem.py` | vocabularies, valence tables, RDKit interop, differentiable valency penalty |
| `preprocess.py` | GEOM `rdkit_folder` → flat memmap cache + dataset statistics |
| `dataset.py` | memmap-backed `Dataset`, dense collation, statistics |
| `model.py` | the E(3)-equivariant graph attention transformer |
| `diffusion.py` | schedules, forward/reverse process, rollout objective, sampler |
| `train.py` | training loop, EMA, AMP, checkpointing, logging |
| `inference.py` | sampling CLI + `generate_molecules` used by training-time eval |
| `smoke_test.py` | synthetic-data correctness checks |
| `configs/default.yaml` | GEOM-Drugs, heavy-atom |
| `configs/qm9_debug.yaml` | small/fast pipeline shakedown |

## Knobs worth knowing

| Key | Default | Why you'd change it |
|---|---|---|
| `rollout.steps` | `5` | More steps = longer credit assignment, quadratically more memory |
| `rollout.schedule` | `strided_to_zero` | `consecutive` matches true DDPM step sizes but never finishes a molecule |
| `backprop.mode` | `every_n_steps` | `per_step` if memory-bound and you accept weaker credit assignment |
| `loss.valency_weight` | `0.1` | Raise to push harder on validity; `0` disables |
| `loss.every_step_weight` | `0.0` | `>0` also averages the denoising loss over all unrolled steps |
| `loss.pos_snr_gamma` | `5.0` | min-SNR cap on the position loss; lower if geometry loss dominates |
| `diffusion.position_scale` | `1.0` | Rescale Ångströms toward unit variance if coordinate loss is unstable |
| `diffusion.x0_clip` | `30.0` | Bound (Å) on the `x0` reconstruction in the reverse process; keeps the rollout from diverging. `0` disables |
| `data.max_conformers_per_molecule` | `5` | More conformers per molecule = more geometry, larger cache |

## Notes and caveats

- **Untrained-model expectations.** Validity starts near zero and the terminal penalty
  only becomes informative once the graph heads are producing near-chemical outputs. If
  you want a faster start, train a few epochs with `training.mode: single_step`, then
  switch to `rollout` via `training.resume`.
- **Position loss framing.** The position term is computed in `x0` space weighted by
  `min(SNR_t, γ)`, which is algebraically the usual ε-MSE with the small-`t` blow-up
  capped. This matters more here than in standard DDPM because mid-rollout states come
  from the model itself rather than from a sampled Gaussian.
- **Frame drift.** The rollout is seeded from a noised *real* molecule and every update is
  equivariant, so the predicted and target frames stay aligned and no Kabsch superposition
  is applied. If you push `rollout.t_start_max_frac` to 1.0 with very few steps and see the
  position loss plateau high, that assumption is the first thing to re-examine.
- **Aromatic bonds.** `data.kekulize: true` is strongly recommended; with aromatic bonds as
  their own class the valency penalty has to use order 1.5 and stops being exact.
- **Trajectory divergence (`diffusion.x0_clip`).** Recovering `x0` from `x_t` divides by
  `sqrt(alpha_bar_t)`. At `t = T` the cosine schedule puts `alpha_bar` on its `1e-5` floor,
  so that is a ~316× amplification: a rollout starting near `t = T` would push coordinates
  from ~3 Å to ~1000 Å on the *first* step and never recover, sending every loss to NaN.
  `x0_clip` bounds the reconstruction on the trajectory (the loss path stays unclamped, so
  the denoising gradient is untouched). Training logs the measured data extent at startup
  and warns if the bound would ever truncate a real target.
- **NaN never silently becomes 0.** Non-finite batches are counted and reported, an
  optimizer step with non-finite gradients is skipped rather than written into the weights
  (under bf16 there is no `GradScaler` to catch it, and poisoning AdamW's moments is
  unrecoverable), and a NaN epoch can never be promoted to `best.pt`.
