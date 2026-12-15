# VelPCA

VelPCA finds stellar streams in simulated stellar halos. It combines two ideas:

1. **Shape.** Around each star (tracer), local principal component analysis (PCA)
   asks whether the neighbouring tracers are stretched along one direction,
   as they are in a thin stream.
2. **Velocity.** Tracers in a stream move together. VelPCA fits smooth local
   velocity models to neighbouring tracers, checks them on held-out neighbours,
   and uses them to extend the spatial selection. Proposed additions are also
   screened for local track coherence.

The method is described in

> H. Singh, *VelPCA: a new method for stellar-stream detection using spatial PCA
> and local velocity coherence*, manuscript (2026).

This repository holds the exact code that produced the catalogues in that
paper for the eleven Bullock–Johnston stellar halos (02, 05, 07, 08, 09, 10,
12, 14, 15, 17 and 20).

## Requirements

- Linux (tested on Ubuntu 24.04 under WSL2) and Python 3.12, 3.13, 3.14 or
  3.15. On Ubuntu 24.04 under WSL2, Halo 02 gave the same catalogue with
  CPython 3.12.3, 3.13.18, 3.14.11 and 3.15.3. Before the runner runs a
  numerical function in parallel, it checks a fingerprint of that function and
  stops if the fingerprint is not in `config/execution_functions.json`, which
  lists the fingerprints for these four versions. `scripts/setup.sh` accepts
  only these versions.
- About 16 GB of RAM for one halo at a time
- The Python packages pinned in `requirements.txt`

```bash
bash scripts/setup.sh          # makes .venv and installs requirements.txt
```

`setup.sh` uses `python3`, or the interpreter given with
`PYTHON=/path/to/python3 bash scripts/setup.sh`. `PYTHON` is used only when
`.venv` is created; if `.venv` already exists, the script keeps it, so remove
`.venv` first to switch versions. On a minimal Ubuntu or Debian install you
may need the matching venv package (for example `python3.12-venv`).

## Input data

The inputs are prepared from the public Bullock & Johnston (2005) stellar-halo
models, as distributed with the Galaxia data release. Each halo needs four
files in `data/halos/Halo_XX/`. The prepared files are not online yet.
[`data/README.md`](data/README.md) describes what they contain and where the
original models come from.

## Running

One halo:

```bash
.venv/bin/python run.py --halo 02
```

All eleven halos (at most two at a time, as RAM allows):

```bash
.venv/bin/python run.py --all
```

Useful options:

| Option | What it does |
|---|---|
| `--plan` | print what would run, then stop |
| `--check-only` | check inputs and code, then stop |
| `--resume` | continue an interrupted run with the same code and inputs |
| `--workers N` | total number of CPU threads to use |
| `--halo-jobs N` | how many halos may run at the same time |
| `--detection-only` | stop after the selection, without plots and chemistry tables |
| `--movies` | also render rotating 3D movies (needs `imageio-ffmpeg`) |

On a 6-core laptop CPU (Ryzen 5 8540U, 12 threads, 16 GB RAM) Halo 02 takes
about 13 minutes, and the eleven halos take about 1 h 45 min of run time in total.

## Output

Results go to `results/run_001/Halo_XX/`:

- `catalogues/PCA_PLUS_VELOCITY_final_catalogue.csv.gz`: the selected tracers,
  one row per tracer, with a `candidate_id` that labels each connected structure
- `component_summary.csv`: one row per structure
- `components/`: plots for each structure with at least 200 tracers (change
  with `--min-component-particles`)
- `HaloXX_PCA_velocity_spatial.png` and `HaloXX_full_shell_spatial.png`: whole-halo views
- `chemistry/`: [Fe/H] and [α/Fe] tables and figures for the selection
- `stages/`: the selection after each stage of the method
- `decision_flags/`: compressed records of which tracers each rule tested and what it decided
- `completion.json` and `recipe.json`: hashes of the inputs, the code and the
  main outputs, so a finished result can be traced back to the exact code and
  inputs that produced it

## Where each step of the paper lives

| Paper section | Step | Code |
|---|---|---|
| 3.1 | Two-scale spatial PCA | `src/science/upstream/Halo_XX/halo_pca.py` |
| 3.2 | Density, isolation and component checks | `halo_pca.py`, `clean_streams_knn.py`, `final_stream_island_veto.py` |
| 3.3 | Velocity support, track check and cleanup | `velocity_extension_v2.py`, `velocity_track_guard.py`, `phase_space_cleanup.py` |
| 3.4 | Extent, continuity and the protected selection | `path_filter_original.py`, `g5_multiscale_original.py` |
| 3.5 | Supported continuation through the catalogue | `src/science/continuation/` |
| 3.6 | Implementation (run order, parallel execution, checks) | `run.py`, `src/pipeline.py`, `src/execution/` |
| 4 | Chemistry and component diagnostics used in the results | `src/diagnostics/` |

The PyMGC3 runs used for the comparison in the paper are not part of this
repository.

The order of the steps is set in `src/pipeline.py` and
`src/science/upstream/Halo_XX/run_velocity_v21.py`.

**Settings.** All halos use the same settings except one: the percentile of
the twelfth-neighbour distance used in the isolation check (Table 2 of the
paper). The settings are in `config/upstream/Halo_XX/` and
`config/continuation/`. The science code in each `src/science/upstream/Halo_XX/`
folder is the same for all eleven halos (`Halo_02` also has one extra check
script and one extra comment line); only the files in `config/upstream/Halo_XX/`
differ.

Some file names keep the labels they had during development (for example
`v21`, `g5`, `original`). They are only names.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Tests that need the input data are skipped until the data is in `data/halos/`.

## How the code was written

Most of the code was written with generative AI tools (ChatGPT and Claude)
under the author's direction. The author designed the method and the tests,
tested the code and checked its outputs. See Section 3.6 of the paper.

## Citation

If you use VelPCA, please cite the paper above. Citation details are in
[`CITATION.cff`](CITATION.cff).

## Contact

Questions about the code or the method: Harsh Singh, astrophysicist1804@gmail.com.
Bug reports and suggestions are also welcome as GitHub issues.

## Licence

The VelPCA code is under the MIT licence, see [`LICENSE`](LICENSE). The two
DejaVu font files in `src/science/plotting/fonts/` have their own licence, see
[`LICENSE_DEJAVU`](src/science/plotting/fonts/LICENSE_DEJAVU).
