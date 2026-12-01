# FieldSmith

[![Python versions](https://img.shields.io/pypi/pyversions/fieldsmith)](https://pypi.org/project/fieldsmith/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://github.com/FraunhoferMEVIS/FieldSmith/tree/main/tests)
[![PyPI version](https://img.shields.io/pypi/v/fieldsmith.svg)](https://pypi.org/project/fieldsmith/)

FieldSmith is a PyTorch-based framework for designing, optimizing, and evaluating permanent-magnet arrays. It provides differentiable magnetic-field models, reusable geometry and sampling components, gradient-based optimization workflows, and tools for checking designs under realistic physics and manufacturing tolerances.

The repository currently focuses on Halbach rings and multi-ring systems, the ROMA geometry, and open-cap/dome arrays for low-field MRI applications.

![FieldSmith differentiable magnet optimization pipeline](data/imgs/fieldsmith_optimization_pipeline.png)

## Disclaimer

The software is not qualified for use as a medical product or as part thereof. Provided 'as is' without specific verification or validation.


## Capabilities

- Build and optimize geometries such as Halbach rings, multi-ring, ROMA, and dome magnet arrays.
- Calculate differentiable fields with fast dipole or finite cuboid models.
- Run gradient-based optimization of magnet orientations, positions, and other parameters within the PyTorch framework.
- Evaluate field strength, peak-to-peak homogeneity, and RMS deviation.
- Run Monte Carlo studies of manufacturing tolerances.
- Move magnets within bounded boxes under a clearance penalty, and export a design as printable plates with seats, lids and fastening rails.


## Installation

FieldSmith requires Python 3.11 or newer. Choose one of the mutually exclusive
PyTorch backends when installing the environment.

Using pip install:

```bash
pip install fieldsmith
```

For development using [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/FraunhoferMEVIS/fieldsmith.git
cd fieldsmith
uv sync --extra cpu
```

For CUDA 12.8 instead, run:

```bash
uv sync --extra cu128
```

Include the same extra in subsequent `uv run` commands, for example
`uv run --extra cpu python scripts/example_system_optimization.py`. The CPU
installation avoids the CUDA runtime packages. GPU execution is recommended for
dense three-dimensional or cuboid calculations; use double precision for results
around 1,000 ppm or below.

By default, uv also installs the `dev` dependency group for the repository's
paper scripts, notebooks, and tests. A pip install of the built package uses
the runtime requirements from `[project]` in `pyproject.toml`. To try those
runtime requirements from a clone, run `uv sync --locked --no-dev --extra cpu`.

## Available workflows

| Workflow | Entry point |
| --- | --- |
| Generic Halbach system example | `scripts/example_system_optimization.py` |
| Single Halbach ring angle optimization | `scripts/paper/run_fast_halbach_ring_optimisation.py` |
| Three-stage small Halbach system optimization | `scripts/paper/run_small_halbach_optimisation.py` |
| ROMA multi-ring system optimization | [From a least-squares seed](scripts/paper/roma_from_lsq_seed.sh) or [refine at the published seats](scripts/paper/roma_refined_at_seats.sh) |
| Open-cap/dome system optimization | `scripts/run_dome_optimisation.py` |
| Printable plates, lids and rails | `scripts/export_plates.py` |
| Manufacturing Monte Carlo | `scripts/run_monte_carlo_evaluation.py` |

See [docs/examples.md](docs/examples.md) for command examples and the geometry
verification workflow.

## Reproducing the paper

Every optimization reported in the paper can be rerun from this repository. The
[reproduction guide](docs/reproduction.md) gives each command with its parameters,
random seeds and expected numbers.

| Paper result | Entry point |
| --- | --- |
| Single-ring orientation benchmark | `scripts/paper/run_fast_halbach_ring_optimisation.py` |
| Ring-radius comparison of GA, DE and gradient descent | `scripts/paper/lumc/` |
| Small Halbach demonstrator | `scripts/paper/run_small_halbach_optimisation.py` |
| ROMA after least-squares initialization, 321 ppm | `scripts/paper/roma_from_lsq_seed.sh` |
| ROMA refinement at the published seats, 332 ppm | `scripts/paper/roma_refined_at_seats.sh` |
| Cylinder opened along one side, 672 ppm | `scripts/paper/opened_cylinder.sh` |
| Dome-shaped head array, 980 ppm | `scripts/paper/dome_head_array.sh` |

Paper experiment entry points live in `scripts/paper/`, with the LUMC comparison
scripts in `scripts/paper/lumc/`. Run them from the repository root using the
commands in the reproduction guide. Shared optimization, input-building, and
stage helpers remain in `scripts/` and `scripts/stages/`.
The four shell scripts in `scripts/paper/` run without arguments and build their own inputs.
The four reported designs are in `data/paper/` as `.pt` configurations.

## Outputs and checkpoints

Runs write to timestamped directories below `logs/` unless an output directory is
specified. `TrainLoop` stores periodic `MagnetConfiguration` checkpoints as
`configurations/epoch_<N>.pt`, including when W&B logging is disabled. Specialized
workflows may also write a final configuration, summary JSON, CSV history, and
plots; the command prints the selected output directory. The four shell scripts in
`scripts/paper/` write their stages and the final design to `runs/<name>/`.

## Documentation

- [Architecture and component responsibilities](docs/architecture.md)
- [Field models and their mathematical formulation](docs/field_models.md)
- [Workflow examples](docs/examples.md)
- [Reference experiment reproduction](docs/reproduction.md)
- [Magnet configuration and checkpoint conventions](docs/conventions.md)
- [Testing guide](docs/testing.md)

The kernels preserve PyTorch gradients and support point chunking to control memory use. Field points can come from a Cartesian grid, a masked region of interest, or an arbitrary point cloud. Optimization objectives include exact and smoothed peak-to-peak homogeneity, RMS deviation, field-strength constraints, and collision penalties.


## Development

Run the tests from the repository root:

```bash
uv run --extra cpu pytest
```

To generate an HTML coverage report, run:

```bash
uv run --extra cpu pytest tests --cov=fieldsmith --cov-report=html
```

## License and third-party data

**FieldSmith** software lies under the [*FRAUNHOFER »fieldsmith« LICENSE FOR SCIENTIFIC NON-COMMERCIAL RESEARCH PURPOSES*](LICENSE).

The additional notice for the utilized software in [`docs/licences/`](docs/licences/) summarizes the:

- [MIT License](docs/licences/LUMC-LowFieldMRI.txt) for the `scripts/paper/lumc/homogeneityOptimization.py` and `scripts/paper/lumc/lumc_halbach.py`. Corresponding repository: [HalbachOptimization](https://github.com/LUMC-LowFieldMRI/HalbachOptimisation).
- [CERN Open Hardware Licence Version 2](docs/licences/OSII_rc2.1.txt) for the files describing the ROMA arrangement in `data/osii_rc2.1/`. Corresponding repository: [OSII/rc/2.1](https://gitlab.com/osii/magnet/30cm-halbach-magnet/-/tree/rc/2.1?ref_type=heads)

## Citing

As soon as the paper is published the citing template of the software-related paper will be added here.

## Support or contact

For support with regard to the **FieldSmith** software please contact:

- Kostiantyn Lavronenko: [kostiantyn.lavronenko@mevis.fraunhofer.de](mailto:kostiantyn.lavronenko@mevis.fraunhofer.de)
- Marian Frei: [marian.frei@lfb.rwth-aachen.de](mailto:marian.frei@lfb.rwth-aachen.de)
