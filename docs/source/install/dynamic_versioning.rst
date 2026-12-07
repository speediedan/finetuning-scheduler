.. _dynamic_versioning:

Dynamic Versioning
==================

Overview
--------

The Dynamic Versioning system in Fine-Tuning Scheduler (FTS) enables constrained self-modification of
the ``finetuning-scheduler`` package itself. The initial application of this feature is to dynamically orchestrate
management of Lightning package imports, making it easy to switch between the unified ``lightning`` package and the
standalone ``pytorch-lightning`` package.

This feature is particularly useful for:

- Adapting existing code to work with different Lightning package import styles
- Testing compatibility with both unified and standalone Lightning
- Migrating projects from one import style to another

Toggling Lightning Import Styles
---------------------------------

After installing FTS, you can switch between unified and standalone imports using the ``toggle-lightning-mode``
command-line tool:

.. code-block:: bash

    # Switch to standalone imports (pytorch_lightning)
    toggle-lightning-mode --mode standalone

    # Switch back to unified imports (lightning.pytorch)
    toggle-lightning-mode --mode unified

The tool performs the following actions:

1. Checks if the requested package is installed
2. Scans all Python files in the FTS package
3. Updates import statements to match the requested style
4. Preserves functionality while changing only the import paths

.. note::
    You must have the target package installed before toggling. For example, to toggle to unified mode,
    the ``lightning`` package must be installed, and to toggle to standalone mode, the ``pytorch-lightning``
    package must be installed.

Implementation Details
----------------------

The dynamic versioning system:

- Uses pattern matching to identify Lightning imports
- Excludes certain files from modification to prevent self-modification
- Supports both source and installed package directories
- Automatically handles all import variations (direct imports, from imports, etc.)

The conversion operations are individually idempotent and mutually reversible, making it safe to run the toggle
command multiple times.

Using Lightning CI Commit Pinning
----------------------------------

For development and testing, FTS supports pinning to a specific Lightning commit via the ``UV_OVERRIDE``
environment variable. This is handled automatically by the build scripts and CI workflows.

**Using the build script (recommended):**

.. code-block:: bash

    # The build_fts_env.sh script automatically sets up Lightning commit pinning
    # and optionally installs a PyTorch prerelease (if configured in `requirements/ci/torch-pre.txt`)
    ./scripts/build_fts_env.sh --repo-home=${PWD} --target-env-name=fts_latest

To configure the PyTorch prerelease the build scripts use, edit ``requirements/ci/torch-pre.txt``:

- line 1: the torch version (for example ``2.16.0`` for test/RC or ``2.17.0.dev20261201`` for nightly);
- line 2: the CUDA target (for example ``cu132``; CI uses ``cpu``);
- line 3: the channel, ``test`` or ``nightly``.

**Manual installation with Lightning commit pin:**

.. code-block:: bash

    git clone https://github.com/speediedan/finetuning-scheduler.git
    cd finetuning-scheduler

    # Set UV_OVERRIDE to use the pinned Lightning commit
    export UV_OVERRIDE=${PWD}/requirements/ci/overrides.txt
    uv pip install -e ".[all]"

**Manual installation with a PyTorch prerelease (nightly/test):**

When using a PyTorch prerelease (nightly or test), use a two-step installation approach:

.. code-block:: bash

    git clone https://github.com/speediedan/finetuning-scheduler.git
    cd finetuning-scheduler

    # Step 1: Install a PyTorch prerelease (adjust version and CUDA target as needed; see configuration in requirements/ci/torch-pre.txt)
    # Example (nightly):
    uv pip install --prerelease=allow torch==2.16.0 --index-url https://download.pytorch.org/whl/test/cu132

    # Step 2: Install FTS with Lightning commit pin (torch already installed, will be skipped)
    export UV_OVERRIDE=${PWD}/requirements/ci/overrides.txt
    uv pip install -e ".[all]"

The prerelease version is configured via ``requirements/ci/torch-pre.txt``. The `lock_ci_requirements.sh` and
`build_fts_env.sh` scripts will read that file to determine whether to pre-install a PyTorch prerelease during builds.
The specific Lightning commit is defined in ``requirements/ci/overrides.txt``.
