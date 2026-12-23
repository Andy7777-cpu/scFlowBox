# Software environments

The reference CPU configuration uses 64-bit Linux and Python 3.12. It was
tested with JAX and jaxlib 0.4.38, Flax 0.10.4 and Optax 0.2.4. The package
also permits Python 3.11. The full dependency snapshot below is specific to
the tested Python 3.12 environment.

## CPU with pip

From the repository root, create a clean environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/cpu-py312-linux.txt
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q
python examples/run_test_dataset.py
```

[requirements.txt](../requirements.txt) lists the direct runtime pins used
by the package and [environment.yml](../environment.yml). The optional
`dev` group adds tests and YAML parsing. If the full Linux snapshot is
incompatible with your platform, start with the direct requirements in a
new environment. Keep the checkout for scripts, test data and examples.
The installed package exposes the `scflowbox` modules.

## GPU

Use a separate environment for a full benchmark. Follow the
[JAX installation instructions](https://docs.jax.dev/en/latest/installation.html)
for a plugin and runtime matching the driver and JAX version on the host.
Keep the versions aligned with the CPU requirements whenever possible.
Check device discovery in the same shell that will launch the job.

```bash
python -c "import jax; print(jax.__version__, jax.default_backend(), jax.devices())"
python -m pip check
python examples/run_test_dataset.py --out-dir outputs/device-check
```

Save the device output, driver information, `git rev-parse HEAD`, command line
and `python -m pip freeze` with each experiment. GPU execution and historical
timings have not been validated with this CPU environment. Full datasets may
require substantial host and accelerator memory. First-time compilation
contributes to wall-clock time.
