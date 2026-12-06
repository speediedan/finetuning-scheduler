.. _plain-pytorch-loop:

##################################################
Scheduled Fine-Tuning in a Plain PyTorch Loop
##################################################

.. warning::
   :class:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler` is **experimental** in 2.15 (see the
   :ref:`API stability classifications<versioning>`): its API may still change. The Lightning callback
   (:class:`~finetuning_scheduler.fts.FinetuningScheduler`) is unaffected and remains fully supported.

Overview
********
:class:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler` brings Fine-Tuning Scheduler's multi-phase
schedules to a training loop you write yourself, with no Lightning ``Trainer`` involved. It shares its scheduling logic
with the Lightning callback: the same schedule format, the same phase thawing and parameter-group growth, the same
optimizer and lr scheduler reinitialization and the same plateau criteria. A parity test suite runs scenarios on both
and requires the same phase path, trainable-parameter counts and learning rates.

The loop stays yours. The tuning scheduler owns three things: which parameters are trainable, the optimizer's parameter
groups, and when the next phase starts. You call it at a few well-defined points:

- :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.setup` once, before training;
- :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.epochs` to iterate over epochs (or
  :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.epoch_start` and
  :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.epoch_end` if you drive epochs yourself);
- :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.epoch_end` with the epoch's validation metrics;
- :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.step_end` after each optimizer step, only when a
  phase should end at a step count rather than at an epoch boundary.

The PyTorch API does not import Lightning or jsonargparse.

A Minimal Loop
**************
The schedule below, saved as ``my_schedule.yaml``, thaws the classifier head first, then the layers beneath it.
Phase 0 runs for two epochs (``max_transition_epoch``); later phases end when validation loss stops improving
(:class:`~finetuning_scheduler.core.transitions.PlateauTransition`). In the final phase, a plateau ends training.

.. code-block:: yaml

    0:
      params:
      - 4.weight
      - 4.bias
      max_transition_epoch: 2
    1:
      params:
      - 2.weight
      - 2.bias
      lr: 1.0e-3
    2:
      params:
      - 0.weight
      - 0.bias
      lr: 1.0e-4

.. code-block:: python

    from functools import partial

    import torch
    from torch import nn

    from finetuning_scheduler import TuningScheduler, PlateauTransition
    from finetuning_scheduler.core.checkpoint import BestCheckpoint

    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    fts = TuningScheduler(
        model,
        "my_schedule.yaml",
        optimizer=partial(torch.optim.AdamW, lr=1e-2),
        transition=PlateauTransition(monitor="val_loss", patience=2, min_delta=0.01),
        checkpoint=BestCheckpoint("checkpoints", monitor="val_loss"),
    )
    fts.setup()
    for epoch in fts.epochs(max_epochs=30):
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            fts.optimizer.step()
            fts.optimizer.zero_grad()
        fts.epoch_end({"val_loss": evaluate(model)})

A few things to note:

- **Pass an optimizer instance or factory.** This example passes a factory
  (``partial(torch.optim.AdamW, lr=1e-2)``), which the tuning scheduler calls with phase 0's parameter groups; it then
  adds groups as later phases thaw parameters. A factory is preferred, and phase 0's ``pg_overrides`` requires one. An
  optimizer instance also works: unless ``enforce_phase0_params=False``, it is reconfigured to optimize exactly phase
  0's parameters.
- **Use** ``fts.optimizer`` **in the loop**, not a reference taken before ``setup()``: a schedule can replace the
  optimizer at a phase transition (see :ref:`optimizer reinitialization<optim-reinit-overview>`), and the retired one
  refuses to step.
- **Phases advance at epoch boundaries.** A decision reported by ``epoch_end`` takes effect at the start of the next
  epoch, and at most one phase starts per epoch.
- **With a checkpoint policy, the best state is restored at each phase boundary** (``restore_best``, on by default
  when ``checkpoint`` is given), as the Lightning callback does: the next phase starts from the model and optimizer
  state of the run's best checkpoint so far, which may be an earlier phase's. The lr state stays the latest. A phase's
  ``restore`` key changes what it starts from (see :ref:`phase-stages`).
- **The schedule** may be the path to a schedule YAML file in the :ref:`usual format<specifying schedule>`, as above,
  the same schedule as a mapping (``{0: {"params": ["4.weight", "4.bias"], "max_transition_epoch": 2}, ...}``), or
  ``None``, which generates the default schedule (parameters thawed in pairs, starting from the last registered
  parameter).

Transitions
***********
A phase ends when any of these is due:

- the phase's ``max_transition_epoch`` (an epoch count) or ``max_transition_step`` (a global optimizer-step count,
  checked in ``step_end``);
- one of the ``transition`` policies decides so.

The policies are :class:`~finetuning_scheduler.core.transitions.PlateauTransition`,
:class:`~finetuning_scheduler.core.transitions.EpochTransition`,
:class:`~finetuning_scheduler.core.transitions.StepTransition`, and
:class:`~finetuning_scheduler.core.transitions.CallableTransition`, which wraps a function of the
:class:`~finetuning_scheduler.core.transitions.TransitionContext`. Pass several as a list, or compose them with
:class:`~finetuning_scheduler.core.transitions.AnyOf`. Each policy returns a
:class:`~finetuning_scheduler.core.transitions.Decision` (``CONTINUE``, ``ADVANCE``, ``STOP`` or ``VETO``). In a
distributed run, the decisions are agreed across ranks, and the greatest wins, so every rank advances together.

Without any policy, every phase but the final one must set ``max_transition_epoch`` or ``max_transition_step``.

Schedule Keys for the PyTorch API
*********************************
The PyTorch API reads these per-phase keys. The Lightning callback reads ``phase_config`` and ``pg_overrides`` too (except
phase 0's ``pg_overrides``, whose groups ``configure_optimizers`` builds), and refuses the others rather than ignoring
them:

- ``max_transition_step``: end the phase at a global optimizer-step count (call ``step_end()`` after each step);
- ``phase_config``: a mapping handed to phase hooks and gates for that phase (for example a per-phase loss weight).
  ``phase_config_type`` validates it (it is called with the mapping's items as keyword arguments, so a dataclass
  works);
- ``pg_overrides``: optimizer options applied to the parameter group the phase adds, for example
  ``{"weight_decay": 0.0}`` (``params`` and ``lr`` have their own keys);
- ``refreeze`` and ``restore``: see :ref:`phase-stages`;
- ``promote``: see :ref:`tunable-views-promotion`;
- ``grad_transforms``: see :ref:`tunable-views-gradient-transforms`.

.. _phase-stages:

Phases as Stages: ``refreeze`` and ``restore``
**********************************************
Phases accumulate by default: each thaws more, and nothing is refrozen. Two keys let a phase stand for a stage of an
experiment, so a schedule can say "train something else" as well as "train more":

.. code-block:: python

    schedule = {
        0: {"params": ["role:adapter"], "max_transition_epoch": 2},
        # hold the adapter fixed and train the masks over it, from the state the adapter phase ended with
        1: {"params": ["role:latent:masks"], "refreeze": ["role:adapter"], "restore": "none"},
    }

``refreeze`` names what the phase refreezes when it starts, as names, regexes or addresses, resolved the way
``params`` is (with the view's coupled tensors that are still trainable). The tensors stop requiring grad, their
gradients are cleared, and they and their state leave the optimizer. Setting ``requires_grad=False`` in a phase hook
does not do this: the tensors stay in the optimizer, and a resumed run would not replay it. A parameter group left with
no parameters is removed, with its entry in the lr schedulers' per-group state. A phase may refreeze without thawing
anything, as long as something stays trainable.

A later phase may thaw a refrozen tensor again: it joins that phase's parameter groups with fresh optimizer state, and
a phase after it may refreeze it again. What is refused, when the schedule compiles, is a step that does not change
whether a tensor trains: thawing a tensor that is already trainable, refreezing one that is not (never thawed, or
refrozen and not thawed since), a phase that both thaws and refreezes a tensor, and a phase that leaves nothing
trainable. The compiled schedule's :meth:`~finetuning_scheduler.core.compile.CompiledSchedule.trainable_at` says what
each phase trains, and the schedule digest and configuration hash see the key.
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.load` replays each phase's thaw and refreeze in
order, so a run resumed at any point matches an uninterrupted run.

``restore`` says what the phase starts from, overriding ``restore_best`` for that boundary:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - ``restore``
     - The phase starts from
   * - ``"best"``
     - The best checkpoint, as ``restore_best=True`` does at every boundary. It is restored before the ended phase's end
       hooks and gates, so they see it. The lr state stays the latest, as it does under ``restore_best``.
   * - ``"best:<depth>"``
     - The best checkpoint saved in phase ``<depth>``, which must be an earlier phase. The checkpoint policy keeps
       that phase's own best even when it never is the run's best, so a stage can continue from the phase that just
       ended (``"best:1"`` in phase 2) at its best rather than at its last state, without an earlier phase's better
       score discarding it. Restored the way ``"best"`` is.
   * - ``"none"``
     - The state the previous phase ended with.
   * - ``"initial"``
     - The state when phase 0 started, saved during :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.setup`
       and kept for the whole run: the model, the optimizer (momentum starts over) and the lr schedulers (decay starts
       over). It is restored after the ended phase's end hooks and gates, which judge that phase's outcome, and before the
       new phase's start hooks.
   * - ``{"choose": <name>, "candidates": [...]}``
     - Whichever of the candidates (the forms above; ``["best", "none"]`` by default) a restore chooser picks at the
       boundary: see :ref:`chosen-restore`.

Without the key, a boundary follows ``restore_best``, which keeps its defaults: the Lightning callback restores the best
checkpoint at every boundary, and ``TuningScheduler`` does when given a checkpoint policy. ``"best"``,
``"best:<depth>"`` and ``"initial"`` need a ``checkpoint`` policy (``"best:<depth>"`` one that can keep each phase's
best, as :class:`~finetuning_scheduler.core.checkpoint.BestCheckpoint` does). Judging stages has the same shape: a
:class:`~finetuning_scheduler.core.transitions.PlateauTransition` keeps its best score across phases by default, and
``reset_best_on_phase=True`` judges each phase against its own best instead, for a stage that starts worse than an
earlier stage's best. Restoring does not thaw anything: the tensors a phase has refrozen stay frozen at their
restored values, and the phases since the restored state are replayed onto its parameter groups. The epoch and step
counters and the random streams keep going, so ``max_transition_epoch`` still counts epochs of the whole run.

One starting point for several conditions, each refrozen when the next starts, then needs one schedule rather than one
process per condition:

.. code-block:: python

    schedule = {
        0: {"params": ["layers.0.adapter.*"], "max_transition_epoch": 2},
        1: {
            "params": ["layers.1.adapter.*"],
            "refreeze": ["layers.0.adapter.*"],
            "restore": "initial",
            "max_transition_epoch": 4,
        },
        2: {"params": ["layers.2.adapter.*"], "refreeze": ["layers.1.adapter.*"], "restore": "initial"},
    }
    fts = TuningScheduler(model, schedule, optimizer=factory, checkpoint=BestCheckpoint("ckpts", monitor="val_loss"))
    fts.add_phase_hook(lambda event: record(event.depth, evaluate(model)), when="end")

An end hook sees each condition's outcome before the next one restores. Both keys work under FSDP2 and tensor
parallelism, through the same checkpoints as the best-checkpoint restore.

.. _chosen-restore:

Choosing the Restore at the Boundary
====================================
When what a stage should start from depends on how the run went (the best of several earlier stages by a recorded
measure, or the state a gate's record points to), a phase's ``restore`` names a restore chooser and the states it may
choose among. The chooser is a function registered under a name, through the ``restore_choosers`` argument or
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.add_restore_chooser`, or named by its fully
qualified import path:

.. code-block:: python

    def lowest_loss(event):
        scored = {state: score for state, score in event.scores.items() if score is not None}
        return min(scored, key=lambda state: float(scored[state]))


    schedule = {
        0: {"params": ["head.*"], "max_transition_epoch": 2},
        1: {"params": ["layers.1.*"], "refreeze": ["head.*"], "max_transition_epoch": 5},
        2: {
            "params": ["head.*"],
            "refreeze": ["layers.1.*"],
            "restore": {"choose": "lowest_loss", "candidates": ["best:0", "best:1"]},
        },
    }
    fts = TuningScheduler(
        model,
        schedule,
        optimizer=factory,
        checkpoint=BestCheckpoint("ckpts", monitor="val_loss"),
        restore_choosers={"lowest_loss": lowest_loss},
    )

At the boundary, after the ended phase's end hooks and gates (which see its last state, as with ``"none"``), the chooser
gets a :class:`~finetuning_scheduler.core.transitions.RestoreEvent`: the candidates, each one's recorded score (the
run's best for ``"best"``, that phase's best for ``"best:<depth>"``), the last metrics, every gate record so far, the
earlier phases' ``phase_config`` payloads and the run's metadata. It returns one of the candidates, which the phase then
restores as that form would; any other value is refused. The chooser runs on global rank zero, its choice broadcast,
with the training random streams isolated under ``isolate_rng``.

Each choice is recorded (:attr:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.restore_choices`, and in
every checkpoint's metadata) and saved with the tuning scheduler's state, so a resumed run keeps the choices it made and
calls the chooser only at boundaries it has not crossed. The schedule hash covers the chosen restore, and the
configuration hash each registered chooser's import path. Candidates need what their fixed forms need: a checkpoint
policy for any but ``"none"``, one that keeps each phase's best for ``"best:<depth>"``. The Lightning callback refuses
the ``restore`` key in any form.

Phase Hooks and Gates
*********************
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.add_phase_hook` runs a function when a phase starts
or ends. Hooks receive a :class:`~finetuning_scheduler.core.tuning_scheduler.PhaseEvent` and run with the training
random streams isolated, so a hook that samples data does not change the training run.

:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.add_gate` registers a check that accepts or vetoes
each completed phase. A gate receives a :class:`~finetuning_scheduler.core.transitions.GateEvent` and returns a
:class:`~finetuning_scheduler.core.transitions.GateResult` (or a ``bool``). A veto on any rank stops training and
restores the best checkpoint as of the vetoed phase's start, when there is one (for phase 0, only with
``BestCheckpoint(..., save_initial=True)``):

.. code-block:: python

    from finetuning_scheduler import GateResult


    def no_regression(event):
        ok = event.best_score is not None and event.best_score.item() < 0.6
        return GateResult(accept=ok, reason=None if ok else f"phase {event.depth} best val_loss too high")


    fts.add_gate(no_regression)

Gate outcomes are kept in ``fts.gate_records`` and, after a veto, ``fts.stop_reason`` says why training stopped. A
gate that judges the module itself, rather than the logged metrics, reaches it through ``event.tuning_scheduler``
(``event.tuning_scheduler.model``), with the best checkpoint already restored when ``restore_best`` is set.

Gates and hooks can also be given to the constructor, which registers them in order before ``setup()``. That is how a
tuning scheduler built from configuration has them, and how a phase-0 start hook is in place before ``setup()`` runs
it. Each entry is a callable, or a mapping that also carries the registration options:

.. code-block:: python

    fts = TuningScheduler(
        model,
        schedule,
        optimizer=partial(torch.optim.AdamW, lr=1e-4),
        gates=[no_regression, {"gate": expensive_probe, "rank_zero_only": True}],
        phase_hooks={"start": [refresh_buffers], "end": [{"hook": log_phase, "isolate_rng": False}]},
    )

Checkpoints and Resuming
************************
:class:`~finetuning_scheduler.core.checkpoint.BestCheckpoint` keeps the ``save_top_k`` best checkpoints by a monitored
metric (one by default), optionally saving only the scheduled parameters (``include="scheduled"``), and pins the best at
each phase boundary as the rollback point for a gate's veto. Each checkpoint gets a new name and is never rewritten.
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.save` and
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.load` save and restore the full training state for an
exact resume: the model, optimizer and lr scheduler; the tuning scheduler's own state; every random stream; and anything
registered with :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.register_stateful` (a sampler or a
data position, for example):

.. code-block:: python

    fts.register_stateful("sampler", sampler)  # anything with state_dict() and load_state_dict()
    fts.save("run/last.pt")

    # later, in a fresh process, after building the same model, schedule and tuning scheduler
    fts.setup()
    fts.load("run/last.pt")

A save keeps the checkpoints it refers to until the next save, so resuming from the latest save always finds them, even
when the run went on to write newer best checkpoints before it stopped. An older save can be resumed while its
checkpoints remain; if its best checkpoint or rollback point has been removed,
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.load` raises ``FileNotFoundError`` rather than
restoring the wrong state later.

A training loop that writes its own checkpoint (the model, the optimizer and whatever else the loop owns) keeps the
tuning scheduler's part of it with
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.resume_state` rather than writing a second file:
everything :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.save` writes beside the model and
optimizer, which are left to the loop. It marks the resume point as a save does. To resume, call
:meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.load_resume_state` after ``setup()`` and before
loading the model and optimizer state, which go into the optimizer it rebuilt (``fts.optimizer``):

.. code-block:: python

    torch.save(
        {"model": model.state_dict(), "optimizer": fts.optimizer.state_dict(), "fts": fts.resume_state()}, "run/last.pt"
    )

    # later, in a fresh process, after building the same model, schedule and tuning scheduler
    fts.setup()
    ckpt = torch.load("run/last.pt", weights_only=False)
    fts.load_resume_state(ckpt["fts"])
    model.load_state_dict(ckpt["model"])
    fts.optimizer.load_state_dict(ckpt["optimizer"])

Pass ``rng=False`` to :meth:`~finetuning_scheduler.core.tuning_scheduler.TuningScheduler.resume_state` when the loop's
checkpoint already holds the random streams.

Distributed Training
********************
Shard the model yourself with FSDP2 (``torch.distributed.fsdp.fully_shard``, or a plan through
:func:`~finetuning_scheduler.strategies.plan.shard_model`), tensor parallelism
(``torch.distributed.tensor.parallel.parallelize_module``, or a plan through
:func:`~finetuning_scheduler.strategies.plan.parallelize_model`) or both, before handing it to the tuning scheduler, and
call the tuning scheduler on every rank. Transition decisions and gate results are agreed across ranks. For sharded models,
checkpoints are written with ``torch.distributed.checkpoint``.

Apply ``fully_shard`` to the root module too, last, so FSDP2 manages every parameter: a parameter no FSDP module
manages has its gradients synchronized by nothing, so each data-parallel rank would train its own copy. The tuning
scheduler warns about scheduled parameters left that way. The
:ref:`model-parallel example for the PyTorch API<model-parallel-plain-loop>` shards a Llama model this way, and also
runs it with tensor parallelism, mapping each part of the Lightning model-parallel example's configuration to its
plain-loop equivalent.

Two configurations are currently refused:

- ``DistributedDataParallel``, on the model or any submodule, and torch's composable ``replicate()``. DDP registers
  only the parameters that require grad when it is built (``replicate()`` builds it at the first forward, after the
  tuning scheduler has frozen the model), so parameters thawed in later phases would never be gradient-synchronized. The
  Lightning callback, which owns its DDP wrapper, rebuilds it at each transition instead. With FSDP2, parameters
  thawed in later phases stay synchronized;
- ``ZeroRedundancyOptimizer``.

The Lightning callback's distributed support is unchanged; see
:doc:`model-parallel scheduled fine-tuning (FSDP2 and tensor
parallelism)<../distributed/model_parallel_scheduled_fine_tuning>` and :doc:`FSDP1 scheduled
fine-tuning<../distributed/fsdp_scheduled_fine_tuning>`.

Relationship to the Lightning Callback
**************************************
The callback and the tuning scheduler share one scheduling core (``finetuning_scheduler.core``), so features land in
both and the parity tests keep their behavior aligned. The differences are in what each interface owns: under Lightning,
the ``Trainer`` runs the loop, checkpoints through
:class:`~finetuning_scheduler.fts_supporters.FTSCheckpoint` and early-stops through
:class:`~finetuning_scheduler.fts_supporters.FTSEarlyStopping`; in a plain loop, you run the loop and the tuning
scheduler provides the equivalents.

Lightning remains a base dependency of Fine-Tuning Scheduler until it becomes an optional dependency, no earlier than
2.17 (see :ref:`versioning`). Until then, a plain install keeps the Lightning integration working as before. Naming
``finetuning-scheduler[lightning]`` (or ``finetuning-scheduler[pytorch-lightning]`` for the standalone package) in a
Lightning-based project's requirements now means that change needs no further edit.
