# FAIL-009: Two-process DDP training hung forever at the first validation pass

- **Date:** 2026-12-18
- **Category:** bug (distributed training)
- **Severity:** blocked work; on Kaggle it would have burnt GPU quota until the session limit

## Symptom

`test_ddp_training_run` (two gloo processes on the CPU) never finished. Both worker processes sat
at 0 % CPU with no error and no log line after the first epoch's training steps.

## How it was detected

The test itself, run before any real training. `sample` on the two workers showed rank 0 inside
`c10d::broadcast_coalesced` (called from `DistributedDataParallel.forward`) and rank 1 waiting
in a gloo `allreduce`.

## Root cause

Two things together:

1. The validation images are split between ranks by striding (`range(rank, n, world)`), without
   padding, so every held-out image is counted exactly once. With an odd count, rank 0 gets one
   more image, and in the test it got one batch while rank 1 got none.
2. Validation ran through the DDP wrapper. A DDP forward is itself a collective: by default it
   broadcasts the module's buffers from rank 0 on every call. Rank 0 entered that broadcast for
   its extra batch; rank 1 had already moved on to the `all_reduce` that averages the loss. Each
   waited for the other forever. NCCL behaves the same way.

## Fix

- Validation runs on the unwrapped student module, which issues no collectives; only the final
  loss average is reduced across ranks (`gutteil.distill.train.evaluate_loss`).
- DDP is built without the per-forward buffer broadcast (`no_buffer_sync()`): the student's only
  buffers are the constant input normalisation, so there is nothing to synchronise, and every
  training step saves one collective. The keyword is chosen by signature, because PyTorch 2.16
  renamed `broadcast_buffers` to `forward_sync_buffers` and Kaggle images ship older versions.

## Prevention

`tests/test_distill_ddp.py::test_ddp_training_run` runs the real training loop under two
processes with an odd number of validation images, and checks that both replicas end with
identical weights (`weights_sha256`), that each rank saw its half of the training images, and
that only rank 0 wrote checkpoints. Rule kept in the module docstring: under DDP, anything that
may run a different number of times on different ranks must not go through the wrapper.
