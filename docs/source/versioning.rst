.. _versioning:

Fine-Tuning Scheduler Versioning
#################################

This document describes the versioning policy for Fine-Tuning Scheduler (FTS) and its relationship to upstream dependencies, particularly PyTorch and PyTorch Lightning.

Release Versioning
******************

Fine-Tuning Scheduler minor releases are aligned with **core PyTorch** minor releases rather than Lightning releases. This enables FTS to more flexibly integrate with the latest core PyTorch functionality that is increasingly important in research and reduces maintenance burden while continuing to support a stable API and robust Lightning integration.

Motivation for PyTorch Alignment
=================================

This alignment is driven by:

1. **Evolving Lightning Release Cadence**: The Lightning project's release cadence has evolved, with minor releases increasingly driven by key upstream PyTorch deprecations and features rather than synchronized with PyTorch minor releases. See `Lightning Issue #21073 <https://github.com/Lightning-AI/pytorch-lightning/issues/21073>`_ and the associated `versioning documentation update PR #21107 <https://github.com/Lightning-AI/pytorch-lightning/pull/21107>`_ for details.

2. **PyTorch API Evolution**: There are substantial composable distributed API changes across recent PyTorch versions (e.g., 2.4 and 2.5) that require version-specific code paths. Aligning with PyTorch allows FTS to adopt new capabilities more rapidly while reducing technical debt from maintaining compatibility layers.

3. **Research Flexibility**: Aligning with PyTorch enables faster integration of cutting-edge research capabilities and best practices, which is particularly valuable for foundation model experimentation.

4. **Reduced Maintenance Burden**: Supporting a defined range of PyTorch versions provides clearer deprecation and breaking change opportunities.

PyTorch Compatibility Policy
=============================

Fine-Tuning Scheduler strives to officially support **at least the latest 4 PyTorch minor releases**. This provides a balance between API stability and the ability to leverage new PyTorch features while reducing maintenance overhead.

For example, with PyTorch 2.16 released, FTS is guaranteed to support PyTorch >= 2.13 at a minimum. In practice, FTS may support additional earlier PyTorch versions (e.g. FTS 2.13 supports PyTorch 2.7), but support for the most recent 4 versions is the target commitment.

.. note::
   This is a target policy rather than a strict requirement, providing the project latitude to support additional versions when feasible.

Python Compatibility
====================

FTS raises its minimum supported Python version when the newest PyTorch minor release in its support window drops a
Python version. Beginning with FTS 2.15, Python >= 3.11 is required, in step with PyTorch 2.15 (which drops Python
3.10). FTS 2.14.x is the last release line supporting Python 3.10.

Lightning Compatibility Policy
===============================

While FTS versioning is aligned with PyTorch, it continues to maintain compatibility with Lightning. This is expected to be transparent to, or a net benefit for, the vast majority of Lightning ecosystem users.
FTS will continue to:

- Support the stable Lightning API
- Provide clear documentation of compatible Lightning versions
- Maintain backwards compatibility within major version series (2.x)

Compatibility Matrix
====================

The following table shows the compatibility between Fine-Tuning Scheduler, PyTorch, Python, and Lightning versions (the Lightning
range is that of the series' latest release):

.. list-table::
   :widths: 18 18 22 18 24
   :header-rows: 1

   * - FTS Version
     - Min PyTorch
     - Max PyTorch (tested)
     - Min Python
     - Compatible Lightning
   * - 2.16.x (in development)
     - 2.13.0
     - 2.16.0 (RC)
     - 3.11
     - >= 2.6.0, < 2.7.0
   * - 2.15.x
     - 2.12.0
     - 2.15.0
     - 3.11
     - >= 2.6.0, < 2.7.0
   * - 2.14.x
     - 2.11.0
     - 2.14.1
     - 3.10
     - >= 2.6.0, < 2.7.0
   * - 2.13.x
     - 2.7.0
     - 2.13.0
     - 3.10
     - >= 2.6.0, < 2.7.0
   * - 2.10.x
     - 2.6.0
     - 2.10.0
     - 3.10
     - >= 2.6.0, < 2.6.1
   * - 2.9.x
     - 2.5.0
     - 2.9.0
     - 3.9
     - >= 2.5.0, < 2.6.1
   * - 2.5.x
     - 2.2.0
     - 2.8.0
     - 3.9
     - >= 2.5.0, < 2.5.4
   * - 2.4.x
     - 2.1.0
     - 2.4.0
     - 3.9
     - >= 2.4.0, < 2.4.1
   * - 2.3.x
     - 2.0.0
     - 2.3.0
     - 3.8
     - >= 2.3.0, < 2.3.4
   * - 2.2.x
     - 1.13.0
     - 2.2.0
     - 3.8
     - >= 2.2.0, < 2.2.5
   * - 2.1.x
     - 1.12.0
     - 2.1.0
     - 3.8
     - >= 2.1.0, < 2.1.5
   * - 2.0.x
     - 1.11.0
     - 2.0.0
     - 3.8
     - >= 2.0.0, < 2.0.10

.. note::
   Rows prior to 2.9.x reflect FTS's earlier policy, under which each minor release was paired with a Lightning minor release (e.g., FTS 2.0 → Lightning 2.0). From 2.9.x onward the table reflects PyTorch alignment.

Version Numbering
*****************

Fine-Tuning Scheduler follows `Semantic Versioning <https://semver.org/>`_:

- **Major version** (e.g., 2.x.x → 3.x.x): Breaking API changes
- **Minor version** (e.g., 2.12.x → 2.13.x): New features, aligned with PyTorch minor releases when significant features are added
- **Patch version** (e.g., 2.13.0 → 2.13.1): Bug fixes and minor improvements

API Evolution Policy
********************

For API removal, renaming, or other forms of backward-incompatible changes, FTS follows this deprecation process:

1. A deprecation process is initiated at version X, producing warning messages at runtime and in the documentation.
2. Calls to the deprecated API remain unchanged in their function during the deprecation phase.
3. Two minor versions in the future at version X+2, the breaking change takes effect.

The "X+2" rule is a recommendation and not a strict requirement. Longer deprecation cycles may apply for some cases.

Breaking Changes
================

Since version 2.0.0, any breaking API change (within supported PyTorch versions) will occur at ``(MAJOR+1).0.0`` (e.g., 3.0.0), unless it is fixing a critical bug. This provides strong API stability guarantees within major version series.

.. _versioning_optional_dependencies:

Moving a Dependency Behind an Extra
-----------------------------------

Moving an install-time dependency behind an optional extra is a packaging change, not an API change, provided that:

- it is announced at least two minor releases ahead, including with a runtime ``FutureWarning``;
- the extra exists before the move, so it can be adopted early;
- after the move, using the affected functionality without the extra fails with an ``ImportError`` naming the exact install command;
- with the extra installed, the API is unchanged.

Such a move may therefore happen within a major version series; the ``(MAJOR+1).0.0`` rule above covers API changes.

.. note::
   **Lightning will become an optional dependency, no earlier than FTS 2.17.** Until then Lightning remains a base dependency, so a plain ``pip install finetuning-scheduler`` keeps the Lightning integration working as before, and the ``finetuning-scheduler[lightning]`` extra (``finetuning-scheduler[pytorch-lightning]`` for the standalone ``pytorch_lightning`` package), accepted from 2.15, installs nothing more. The extra matters only at the change itself: a requirement that names it keeps installing Lightning afterwards, with no edit. The PyTorch API does not need Lightning.

   The Lightning callback announces the change once per process with a ``FutureWarning``. A project that already depends on the extra can silence it:

   .. code-block:: python

      import warnings

      warnings.filterwarnings("ignore", message="Lightning will become an optional dependency", category=FutureWarning)

API Stability Classifications
==============================

New API and features are declared as:

- **Experimental**: Anything labeled as *experimental* or *beta* in the documentation is considered unstable and should not be used in production. The community is encouraged to test the feature and report issues directly on GitHub.

- **Stable**: Everything not specifically labeled as experimental should be considered stable. Reported issues will be treated with priority.

Testing and Continuous Integration
***********************************

Fine-Tuning Scheduler is rigorously tested across multiple CPUs, GPUs, and against the supported range of PyTorch and Python versions.

The project maintains:

- **Continuous Integration**: Testing on Linux, macOS, and Windows across supported Python versions
- **GPU Testing**: Multi-GPU testing on consumer hardware (RTX 4090, RTX 2070)
- **Distributed Training Testing**: FSDP and DDP testing with various PyTorch versions
- **Standalone Test Suite**: Comprehensive tests for distributed training scenarios

See the `README <https://github.com/speediedan/finetuning-scheduler>`_ for current build status details.

Upstream Dependency Management
*******************************

PyTorch Version Management
==========================

FTS testing includes:

- **Minimum supported PyTorch version**: Tested in CI to ensure compatibility
- **Latest PyTorch stable**: Tested to ensure forward compatibility
- **PyTorch nightly**: Periodically updated and monitored for upcoming changes (not guaranteed to be stable)

Lightning Version Management
============================

FTS maintains compatibility with Lightning by:

- Testing against the Lightning development branch to catch breaking changes early
- Supporting Lightning's stable API surface
- Providing clear documentation when Lightning-specific features are required

For development and CI, FTS may pin Lightning to a specific commit (similar to PyTorch's approach with Triton). This ensures reproducible builds while maintaining compatibility with released Lightning versions.

Release Cadence
***************

- **Minor releases** are typically aligned with significant PyTorch minor releases that introduce features relevant to fine-tuning workflows
- **Patch releases** occur as needed for bug fixes and minor improvements
- The release cadence prioritizes stability and thorough testing over rapid iteration

This approach balances the need for timely access to PyTorch features with the stability requirements of production users.


See Also
********

- `Lightning Versioning Policy <https://lightning.ai/docs/pytorch/stable/versioning.html>`_
- `PyTorch Release Process <https://github.com/pytorch/pytorch/blob/main/RELEASE.md>`_
- :ref:`Fine-Tuning Scheduler Governance <governance>`
- :ref:`Contributing Guidelines <contributing>`
