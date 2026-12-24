---
name: hpc-submit
description: Write or submit a Polaris PBS job (or a Midway SLURM one) safely, and diagnose a job that is not starting. Use before any qsub/sbatch, when writing a new submission script, choosing a queue, chaining jobs, or when a queued job seems stuck.
---

# Submitting jobs on Polaris (and Midway)

Never run training, inference or tests on a login node; everything goes through the scheduler. On the Polaris login
node, check `qstat -x <id>` at most once per user request, never in a loop.

## 1. Before submitting

- **Ask first:** `debug` 1-node jobs are pre-authorized. Surface `capacity` and `preemptable` submissions to the user
  before running them.
- **Dry run:** the makani submitters take `-n` (print the summary and the `qsub` line, submit nothing):
  `polaris/submit_december_model.sh`, `thirty_year_test/submit_thirty_year_test.sh`, `simulate/submit_simulation.sh`.
- **Worktree:** a queued makani job imports `$PBS_O_WORKDIR/src` at start and restart. Submit from a worktree nobody
  will edit until the job ends.
- **Disk:** `lfs quota -p 11644 /lus/eagle` before jobs that write large outputs.

## 2. A Polaris PBS script

Required directives:
```
#!/bin/bash -l
#PBS -A lighthouse-uchicago
#PBS -l select=<N>:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle        # jobs are rejected without it
#PBS -l walltime=<hh:mm:ss>
#PBS -r y                             # needed for preemptable / requeue; resume must be proven for the run
```
- **Env:** copy the env-bootstrap block verbatim from the same model's existing script. For makani that means
  `source polaris_env.sh`, then `makani_sfno/polaris/polaris_makani_env.sh`, then `source "$SFNO_VENV/bin/activate"`.
- **Launcher:** `python -m torch.distributed.run`, never bare `torchrun` (the venv has none, so it resolves to the
  wrong Python) and never `srun`.
- **Job id:** `${PBS_JOBID%%.*}`.
- **Output:** end the script with one PASS token or `ERROR <reason>` line; callers key on it, not on `rc`.
- **New cluster script:** add a `polaris_*` sibling of a Midway script; never edit the Midway script in place.

## 3. Choosing a queue (`polaris_pbs_notes.md` §1b)

| queue | walltime | nodes | limit | use for |
|---|---|---|---|---|
| `debug` | ≤ 1 h | 1–2 | 1 running + 1 queued **per user**; no `-W depend` | smokes, CPU audits, short tests |
| `capacity` | ≤ 168 h | 1–4 | 1 job **per project**, running and queued together | long uninterrupted training |
| `preemptable` | ≤ 72 h | 1–10 | 10 running per project; start latency depends on load | concurrency, chained successors |

- Who holds `capacity`: `qstat -a | awk 'NR>5 && $3 ~ /capacity/ {print $2, $10}'`.
- `qalter` is refused for every attribute. Size walltime with margin at submit time. Use `qhold` / `qrls` to
  stagger, and `qsub -W depend=afterok:<id>` at submit time to chain.
- `.o<jobid>` appears when the job starts; wait for its end token.

## 4. A job that is not starting: diagnose once, then decide

```bash
qstat -x -f <jobid> | grep -E "^ +comment|^ +eligible_time|^ +job_state"
qstat -Q | grep -E "^Queue|^preemptable|^debug "
```
Anchor the grep: a bare `eligible_time` matches the `wfp_` exponent first.

| comment | meaning | what helps |
|---|---|---|
| `Insufficient amount of resource: queue_tags` | the queue has no nodes | nothing you control: not walltime, not priority, not resubmitting. Wait, or move the work to `debug` in ≤ 1 h chunks |
| `Insufficient amount of resource: <other>` | that resource is unavailable | reduce it |
| state `H` | dependency or hold | check `depend` |

A large, growing `eligible_time` means the job is eligible and waiting for nodes. A resubmit resets it to zero:
never resubmit without this diagnosis.

## 5. Midway (SLURM), archived models only

`sbatch --account=pi-pedramh -p pedramh-gpu --nodes=1 --gres=gpu:4` (4× H100 NVL); job id `$SLURM_JOB_ID`. Copy the
env block from the model's existing `midway_*` script: S2S `module purge`s, the Lightning port must not.
