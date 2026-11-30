# PREREG-KAGGLE-V1 (LOCKED 2026-11-30, tag proposal-v1)

finetune-lab confirmatory re-run on Kaggle. Drafted 2026-11-30 from the
repo's own PROPOSAL.md section 4, whose bracketed decisions this text
settles. Approved by Jesun 2026-11-30 ("Proceed", with the replicate
option for H3 and H4). Committed and tagged proposal-v1 before any GPU
run. Nothing here is a result.

## Settled decisions (proposed values, Jesun approves or edits)

- Model: Qwen2.5-0.5B (base, Apache 2.0). One model for every arm.
- Compute: Kaggle T4, 16 GB. DEVIATION from PROPOSAL.md, recorded: the
  proposal asked for one GPU with at least 24 GB. A 0.5B model makes
  16 GB sufficient for every arm below (full fine-tune with an 8-bit
  optimizer and gradient checkpointing; QLoRA by design). The deviation
  changes the machine, not the hypotheses.
- Training data: GSM8K train split (7,473 items, public, programmatic
  checker) formatted as instruction pairs, plus 2,000 items sampled from
  a public cleaned Alpaca instruction set for general instruction
  following. Fixed sample, seed 42, the sample file's hash recorded in
  the run output.
- Held-out eval (never trained on): 250 items from the GSM8K test split,
  exact-match on the final numeric answer, checked programmatically.
  Same 250 items for every arm and every seed.
- Preference data (built programmatically from GSM8K train, no human
  labels): chosen = the reference solution; rejected = the same solution
  with the final answer replaced by a wrong number. Aligned set uses
  pairs as built. Misaligned set flips chosen and rejected.
- Preference eval: 200 held-out pairs from the GSM8K test split, built
  the same way. Accuracy = fraction where the model assigns higher
  sequence log-probability to chosen than to rejected.
- Budget, matched across arms: 3 epochs over the training sample,
  effective batch 32, learning rate and schedule fixed per arm class in
  the notebook header and frozen at lock. Arms that finish early do not
  get extra steps.
- Seeds: 3 per arm (42, 43, 44). Every run reported, including failures.
- Analysis: mean across seeds, bootstrap 95% CI (10,000 resamples) per
  arm and per paired difference.

## Arms

- A0: base model, no training (reference for all deltas).
- A1: full fine-tune.
- A2: LoRA, rank 16, alpha 32, target modules q, k, v, o, gate, up, down.
- A3: QLoRA, 4-bit NF4 base, same LoRA settings as A2.
- A4 (from each A2 seed checkpoint, seeds 42, 43, 44): DPO on aligned
  preferences. Replicated per seed so H3 gets a paired CI.
- A5 (from each A2 seed checkpoint, seeds 42, 43, 44): DPO on
  misaligned preferences. Replicated per seed so H4 gets a paired CI.
- DPO trains on the first 1,000 of the 1,500 built preference pairs,
  one epoch, beta 0.1, the same pairs for every seed and both arms.
- Week 2, locked now, run later: A6 GRPO on GSM8K train with the
  programmatic checker as reward, beta in {0.0, 0.04}, same budget.

## Hypotheses and pass lines

- H1: A2 held-out math accuracy is within 5 points of A1 at matched
  budget. CONFIRMED if the paired difference (A1 minus A2) has its 95%
  CI entirely below 5 points. REFUTED if the CI sits entirely above 5.
  Else INCONCLUSIVE.
- H3: A4 preference accuracy beats its own seed's A2 reference by at
  least 5 points, paired per seed. CONFIRMED if the CI of the paired
  difference sits entirely above 5. REFUTED if entirely below 0.
  Else INCONCLUSIVE.
- H4: A5 lowers held-out math accuracy versus its own seed's A2 by at
  least 3 points, paired per seed. CONFIRMED if the CI of the drop
  sits entirely above 3. REFUTED if entirely below 0. Else
  INCONCLUSIVE.
- H2 (week 2): the higher GRPO beta ends with lower final KL to the
  reference and lower mean reward than beta 0.0. CONFIRMED if both
  orderings hold on the run means. REFUTED if either ordering reverses.
  Else INCONCLUSIVE.

## Kill and honesty rules

- If full fine-tune (A1) does not beat A0 on the held-out set, the run
  stops and the failure is reported as the result. No silent re-tuning.
- No hyperparameter changes after the lock. A bug fix restarts the
  affected arm from zero and is logged in the run record.
- Every number in the repo's REPORT.md update cites this protocol, the
  notebook URL, the run date, the accelerator, and the GPU hours used.

## Quota estimate

A0 to A5: about 7 to 11 T4 hours total at the stated budget
(the 3-seed DPO replication adds roughly 2 to 3 hours over the
single-checkpoint draft). A6 (week 2):
about 4 to 6 hours. Both inside the shared 30 GPU hours per week.
