# makani-SFNO Training Speed on Polaris (August–December 2026)

This report gathers what we measured about training makani-SFNO on E3SM on Polaris, from August to December 2026, and
what it led us to. Each node has 4 NVIDIA A100 GPUs (40 GB) and connects to the others over the HPE Slingshot 11
network. The companion reports are:
- `polaris_bench_report.md` (PanguWeather);
- [`polaris_nccl_metrics.md`](polaris_nccl_metrics.md) and [`polaris_nccl_debug_info.md`](polaris_nccl_debug_info.md),
  for network bandwidth and transport evidence;
- `si/bench_midway_notes.md` (SI).

For the science results of the models trained this way, see the experiments overview in
[`makani_sfno/docs/2026-12-14_experiments_overview/`](makani_sfno/docs/2026-12-14_experiments_overview/README.md).

The report has two parts:
- **Part I (Studies 1–11), August and September:** the scaling campaign and the move to small batches. All of it ran
  before we discovered that our multi-node runs were not using Slingshot, so its multi-node numbers are TCP results.
- **Part II (Studies 12–15), September to December:** putting makani on Slingshot, what that changed, and the
  four-node configuration we train with now.

Every number comes from **one run per configuration**; none is an average over repeats. The raw data are in
`/eagle/projects/lighthouse-uchicago/members/mehta5/bench/` (`makani_multinode_scaling.csv`, `makani_production.csv`, `makani_spatial.csv`) and in the job
logs `makani_sfno/makani_mn_scaling.o<job>`. The longer narrative behind each result is in `CHANGELOG.md`.

## Summary

We set out to learn how makani-SFNO scales across Polaris nodes. The first answer changed how we train. At a fixed
batch size, adding nodes made each step slower. The 128-node production run (batch 512, one sample per GPU) bought
only 8,500 optimizer updates, while a single node at batch 32 ran 332,424 updates in 46.3 node-hours, against 216, and
reached a validation loss 29.8% lower. The learning rate cannot rescue large batches: the model's stable ceiling lies
between 2e-3 and 3e-3 at both batch 32 and batch 48, and a run that crosses it collapses irreversibly.

In September we found that the 128-node run had never used Slingshot. Our network plugin silently fell back to TCP,
which moved data 5.2× slower. With the system's older plugin and HPE's rendezvous settings, makani now crosses nodes
over Slingshot. Its 4-node step became 2.47× faster than on the TCP stack, and ACE2 weak-scaled at 95.9% to 16 nodes.
Therefore the network is no longer the reason to prefer few nodes; the batch size is. A batch of 32 fills only a few
nodes usefully.

We now train on **4 nodes** at batch 32: fp32 training on the model's own forecasts for 4 extra steps fits only 2
samples per GPU, so batch 32 needs 16 GPUs. In November we found that this configuration was limited by the data
loader, not by the GPUs or the network. A loader fix plus a step without host synchronisation made it 1.66× faster,
to about 447 ms per step. That is how the December model trained 40 epochs in about 7.7 hours.

## How We Measured

| item | value |
|---|---|
| hardware | Polaris, 4 × A100-SXM4-40GB per node, HPE Slingshot 11 network |
| software | torch 2.8.0, NCCL 2.28.3 (CUDA 12.9), torch_harmonics 0.9.2a, makani 0.2.0, h5py 3.16.0 |
| environment | `polaris_makani_env.sh` (the `module load conda` route was broken from 2026-08-20 until ALCF fixed it on 2026-09-16) |
| launcher | `makani_sfno/polaris/polaris_makani_multinode_scaling.pbs`, one script for every node count |
| model | SFNO with embedding width 384 and 8 layers, on the 180 × 360 E3SM grid: 147,818,882 parameters with 53 channels, 147,863,863 with 101 |
| gradient synchronisation | makani sums gradients in one bucket of about 591 MB (fp32) per step |
| scaling mode | weak scaling: 1 sample per GPU, so the global batch is 4 × nodes |

**Table 1.** The measurement setup.

| pack | channels | training samples |
|---|---|---|
| `e3sm_makani` | 53 (smoke test) | 400 |
| `e3sm_makani_scaling` | 53 in and out, plus forcing (58 in / 53 out), 2 years | 2,920 |
| `e3sm_makani_alldata_production` | 101, matching PanguWeather and ai-rossby, 30 years | 43,800 |

**Table 2.** The three data packs. They are not interchangeable: changing the pack alone moved the single-node step
time by 41% (Study 1).

Two network-plugin stacks were in use, and the stack is part of the configuration even though it is not a CSV column:
- **The old plugin:** the system's aws-ofi-nccl 1.6.0 with libfabric 2.3.1. It was the only system pairing that
  initialised at all, in 1 of 6 tried (probe job 7553823).
- **The new plugin:** our own build of aws-ofi-nccl 1.21.1 with `OFI_NCCL_PROGRESS_MODEL=AUTO`. As Study 2 shows, it
  silently fell back to TCP instead of using the Slingshot network.

The columns used throughout:

| column | unit | meaning |
|---|---|---|
| `step_ms` | milliseconds per optimizer step | the mean step time of the **final epoch** (see the first pitfall below) |
| samples/s (total) | samples per second, all GPUs | global batch ÷ step time |
| samples/s per GPU | samples per second per GPU | total ÷ GPUs |
| samples/GPU | samples per GPU per step | the local batch |
| sample-equivalents/GPU | full samples per GPU per step | global batch ÷ GPUs; a GPU holding 8 samples on a quarter of the globe carries 2 |
| weak efficiency | percent | step time at 1 node ÷ step time at N nodes, at 1 sample per GPU |
| wireup | seconds, once per job | process-group setup before the first step |
| node-hours | nodes × wall-clock hours | |
| updates | optimizer steps | steps per epoch × epochs |
| memory | gibibytes (2³⁰ bytes) per GPU | compare against the card's 39.49 GiB; see Study 6 for which memory figure to trust |

**Table 3.** Column units.

Four pitfalls have already caused mistakes:
1. **`step_ms` is the final epoch's mean.** For a one-epoch, 60-step benchmark it includes warmup; for a multi-epoch
   run it does not. The difference, 60–100 ms per step, is larger than most effects measured here (Study 2).
2. **The network stack is part of the configuration.** Rows from different stacks must never share a table. It is
   printed in the launcher header, not stored in the CSV.
3. **A run counts only if it prints `MAKANI_MN_SCALING_OK` and writes a CSV row with a timing.** The exit code means
   nothing; half the rows carry no timing on purpose (see "Failures the Harness Refused to Time").
4. **Throughput on split-domain rows was overstated before 2026-09-01.** The parser multiplied by the number of GPUs
   instead of the number of data groups, which overstated those rows by exactly the split factor. It was fixed and the
   five affected rows were corrected; divide any older copy of such a row by `h_par × w_par`.

# Part I — August and September, Before the Network Was Fixed

In this part, every multi-node run on the "new plugin" crossed nodes over TCP, not Slingshot (Study 2). That
includes the 128-node production run. The "old plugin" rows did use Slingshot, but without the settings that
later made it reliable (Study 12).

## Study 1 — On One Node, How Much Do Single Measurements Vary?

### What We Compared

Six single-node runs (4 GPUs, global batch 4) of the same model on the same kind of node. They differed in data pack,
network plugin, communication protocol, number of epochs and logging.

### Results

| job | step_ms | plugin | `NCCL_PROTO` | pack | epochs × steps | wandb |
|---|---|---|---|---|---|---|
| 7553836 | 196.5 | old | default | smoke (400) | 1 × 60 | off |
| 7553890 | 114.9 | old | default | scaling | 1 × 60 | off |
| 7554222 | 144.7 | old | Simple | scaling | 1 × 60 | off |
| 7564184 | 115.3 | new | Simple | scaling | 1 × 60 | off |
| 7564401 | 147.7 | old | Simple | scaling | 1 × 60 | on |
| 7564492 | 65.3 | old | Simple | scaling | 2 × 60 | on |

**Table 4.** Six single-node runs, spanning a 3.0× range in step time.

### What We Found

Warmup was the largest effect. Reading the second epoch instead of the first cut the step time by 55%, from 147.7 to
65.3 ms with logging held on. Therefore one-epoch benchmarks measure mostly warmup.

The data pack mattered next. The 400-sample smoke pack starved the data loader: input rate 0.52 against 0.88 GB/s,
and steps 41.5% slower (196.5 against 114.9 ms). Therefore every table must name its pack.

Forcing `NCCL_PROTO=Simple` on the old plugin cost 25.9% on one node (114.9 to 144.7 ms), because the faster protocols
help inside a node. That setting is needed for 3 or more nodes on the old plugin.

The old and new plugins differed by 20.3% on one node (144.7 against 115.3 ms), with no mechanism: on one node NCCL
never leaves the node, and the plugin is not used. Both are single runs on different hosts. Therefore we treat about
20% as the noise floor for single-node rows until repeats are run.

## Study 2 — What Happens When We Add Nodes at One Sample per GPU?

### What We Compared

The same 53-channel model on 1, 2, 4 and 8 nodes, one sample per GPU. We ran three versions:
- the old plugin with one-epoch runs;
- the new plugin with one-epoch runs;
- the old plugin with two-epoch runs, reading the warmup-free second epoch.

### Results

| nodes | GPUs | job | step_ms | vs 1 node | samples/s (total) | weak efficiency | wireup (s) | input (GB/s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 7554222 | 144.7 | — | 27.6 | 100% | 2.76 | 0.70 |
| 2 | 8 | 7554241 | 145.7 | +0.7% | 54.9 | 99.3% | 8.54 | 1.39 |
| 4 | 16 | 7554216 | 199.5 | +37.9% | 80.2 | 72.5% | 21.38 | 2.03 |
| 8 | 32 | 7564288 | 215.3 | +48.8% | 148.6 | 67.2% | 25.14 | 3.77 |

**Table 5.** Old plugin, one-epoch runs (warmup included). Job 7554216 is the run that discovered the need for
`NCCL_PROTO=Simple`, so the setting was passed by hand and is not echoed in its log header.

| nodes | GPUs | job | step_ms | vs 1 node | samples/s (total) | weak efficiency | wireup (s) | input (GB/s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 7564184 | 115.3 | — | 34.7 | 100% | 3.17 | 0.88 |
| 2 | 8 | 7564264 | 490.7 | +326% | 16.3 | 23.5% | 14.03 | 0.41 |
| 4 | 16 | 7564185 | 460.5 | +299% | 34.7 | 25.0% | 12.50 | 0.88 |
| 8 | 32 | 7564137 | 545.0 | +373% | 58.7 | 21.2% | 13.41 | 1.49 |

**Table 6.** New plugin, one-epoch runs. These runs crossed nodes over TCP, not Slingshot (see below).

| nodes | job | step_ms (epoch 2) | vs 1 node | weak efficiency | Table 5 minus this (ms) |
|---|---|---|---|---|---|
| 1 | 7564492 | 65.3 | — | 100% | +79.4 |
| 2 | 7564493 | 88.4 | +35.4% | 73.9% | +57.3 |
| 4 | 7564555 | 101.5 | +55.4% | 64.3% | +98.0 |
| 8 | 7564566 | 138.3 | +111.8% | 47.2% | +77.0 |

**Table 7.** Old plugin, two-epoch runs, warmup-free. Logging was on, so these are upper bounds on the step time.

### What We Found

On the old plugin, the slowdown appeared at 4 nodes and then levelled off. As Table 5 shows, 4 nodes were 37.9% slower
per step than 1, and 8 nodes only 7.9% slower again. Wireup grew from 2.8 to 25.1 s, and throughput never went
backwards. Therefore the extra cost of more nodes is roughly fixed once the network is involved.

Read without warmup, the same stack scaled worse than it first appeared. Warmup added 57–98 ms to every rung of Table
5, which compressed the relative penalty. As Table 7 shows, the warmup-free efficiency at 8 nodes was 47%, not 67%,
and 2 nodes were 35% slower, not 0.7%. Table 7 also turned logging on, so it changes two things at once. Therefore
neither efficiency curve should be quoted until a warmup-free run with logging off settles it. Both agree on the
shape: a jump, then saturation.

The new plugin was fastest on one node and far slower everywhere else. As Table 6 shows, the slowdown appeared at the
first extra node and stayed roughly flat, and at 4 nodes 16 GPUs delivered the throughput of 4. With about 115 ms of
compute per step, about 430 ms of the 8-node step was communication.

We later found the cause: these runs never used Slingshot. The new plugin never opened the Slingshot (CXI) network.
Its own log reads `No eligible providers were found`, `Selected provider is tcp`, `GDR not supported`. So every new-plugin
row crossed nodes over TCP without GPU-direct transfers, while the old-plugin rows print `Selected Provider is cxi`.
Measured directly with `nccl-tests` on identical nodes, CXI moved 18.03 GB/s against TCP's 3.46, a factor of 5.2
(job 7629082). The root cause is a missing `FI_MR_PROV_KEY` in the plugin's memory-registration hints, which CXI
requires (`polaris_nccl_debug_info.md`).

An earlier hypothesis, that the plugin's progress threads were starved of CPU, was wrong and is retired. The plugin
also forced `NCCL_PROTO=Simple` itself, so Study 1's "Simple costs 26%" mixes the protocol with the TCP fallback.

The two plugins were a trade:
- **The old plugin** used the real network, but could not split the globe across GPUs and sometimes deadlocked on
  certain message sizes.
- **The new plugin** worked everywhere and never deadlocked, because it had quietly stopped using the fast network.

Production ran on the new plugin, so the 128-node result in Study 3 is a TCP result.

## Study 3 — The 128-Node Production Run

### What We Compared

Job **7566145** (`prod128_alldata_v2`) trained the 101-channel model on 128 nodes (512 GPUs) for 100 epochs. It was the
first full makani training on E3SM in this project.

### Results

| item | value |
|---|---|
| shape | 512 GPUs × 1 sample = global batch 512, all data-parallel |
| network | new plugin, so TCP, not Slingshot (log lines 1832–1844) |
| data | the 30-year pack, 43,800 samples; 85 steps per epoch |
| wall time | 5,749.2 s training + 315.7 s wireup, about 216 node-hours (limit 774) |
| cost per epoch | 57.5 s, 2.04 node-hours |
| step time | 576.5 ms at epoch 100; median 603.6, range 552.5–666.8 over 100 epochs |
| throughput | 888 samples/s at epoch 100; median 848 |
| memory | 8.36 GB per GPU (end-of-epoch figure; see Study 6) |
| outputs | the best checkpoint (epoch 100) and 3 versioned checkpoints of 1.77 GB |

**Table 8.** The 128-node production run.

| epoch | 1 | 2 | 10 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|---|---|
| training loss | 0.3072 | 0.0834 | 0.0336 | 0.0244 | 0.0186 | 0.0172 | **0.01598** |
| validation loss | 0.1080 | 0.0678 | — | — | — | — | **0.018297** |
| gradient norm | 0.432 | — | 0.0485 | — | 0.0195 | — | 0.0117 |

**Table 9.** Training of the 128-node run. Absolute losses are not comparable across codebases.

| nodes | GPUs | job | step_ms | samples/s (total) |
|---|---|---|---|---|
| 8 | 32 | 7565972 | 492.7 | 64.9 |
| 128 | 512 | 7566145 | 576.5 (median 603.6) | 888.1 |

**Table 10.** The only like-for-like pair on the 101-channel pack: same data, network stack and logging, both
warmup-free.

### What We Found

The run trained cleanly to the end, but had not converged. As Table 9 shows, the loss fell monotonically, and the
lowest validation loss came at the last epoch, with no sign of overfitting. Therefore the run stopped because the
schedule ended, not because the model had finished learning. The batch of 512 at the shipped learning rate was a
change made on instruction, without a science sign-off.

From 8 to 128 nodes, efficiency was high. As Table 10 shows, the weak-scaling efficiency was 85.5% (81.6% against the
median), for 16× the GPUs and 13.7× the throughput. That is far better than Study 2's 21%, because the 101-channel
model has the same parameter count, so the same gradient size, but about 3.5× the compute per step. Therefore makani
scaled well because its production step was long, not because the network was fast, and any speedup to the step
gives back some of that efficiency.

The 591 MB gradient also explains why makani never hit the tree all-reduce corruption that blocked ai-rossby, which
synchronises 4.73 GB. That is above the roughly 1 GB point where NCCL switches algorithm. Therefore makani needs no
`NCCL_ALGO=Ring` setting.

## Study 4 — Does Splitting the Globe Across GPUs Help?

### What We Compared

Spatial parallelism splits each sample's grid across GPUs, with `h` splits north–south and `w` splits east–west. We
tried four splits at global batch 32 on 4 nodes, then compared sharded and unsharded runs at equal work per GPU.

### Results

| job | nodes | h × w | split factor | grid points per GPU | result |
|---|---|---|---|---|---|
| 7580122 | 4 | 4 × 1 | 4 | 15 × 120 | trains, 626.8 ms |
| 7580162 | 4 | 2 × 2 | 4 | 30 × 60 | trains, 576.6 ms |
| 7580127 | 4 | 2 × 4 | 8 | 30 × 30 | hangs during setup |
| 7580084 | 4 | 4 × 4 | 16 | 15 × 30 | hangs in the first step |

**Table 11.** Which splits work, at global batch 32 on the 101-channel pack.

| configuration | job | nodes | GPUs | samples/GPU | sample-equivalents/GPU | step_ms | samples/s (total) | samples/s per GPU |
|---|---|---|---|---|---|---|---|---|
| not split | 7565972 | 8 | 32 | 1 | 1 | **492.7** | 64.9 | 2.03 |
| split 2 × 2 | 7580297 | 8 | 32 | 4 | 1 | **707.7** | 45.2 | 1.41 |
| split 2 × 2 | 7580162 | 4 | 16 | 8 | 2 | 576.6 | 55.5 | 3.47 |
| split 4 × 1 | 7580122 | 4 | 16 | 8 | 2 | 626.8 | 51.1 | 3.19 |
| not split, 2 samples per GPU | 7580312 | 4 | 16 | 2 | 2 | **409.5** | — | — |
| not split, 8 samples per GPU | 7580338 | 1 | 4 | 8 | 8 | **365.4** | — | — |

**Table 12.** Throughput at global batch 32. The first two rows are the controlled pair: same nodes, GPUs and work per
GPU, differing only in whether the grid is split.

### What We Found

Every split with `w = 4` failed, and every split with `w ≤ 2` worked, including `h = 4` (Table 11). The hang in the
2 × 4 run was diagnosed from flight-recorder dumps of all 16 ranks. Ranks 3, 7, 11 and 15, the last rank of each
4-member `w` group, waited on a different collective from their peers. So one rank per group takes a different path
through parameter synchronisation, and the collectives can never pair up. Of 192 collectives on rank 0, 191 completed.
Therefore this is a difference in the program the ranks run, not a network failure. Upstream makani never uses `w = 4`
in its deterministic recipe either.

Splitting the grid costs time; it does not save it. In the controlled pair of Table 12, splitting made the step
**43.6% slower** (707.7 against 492.7 ms). The same cost measured +40.8% at 4 nodes (576.6 against 409.5 ms) and +80.8%
on 1 node, where there is no network at all (job 7580404). An earlier version of this report claimed that splitting
beat unsplit training by 1.71× per GPU. That comparison changed both splitting and work per GPU at once, and job
7580297 refuted it.

What pays is more work per GPU. Halving the GPUs and doubling each GPU's work made the step faster outright: 707.7 to
576.6 ms, so twice the work in 0.82 of the time. From that we predicted an untried configuration, unsplit training on 4
nodes with 2 samples per GPU, at about 400 ms; it measured **409.5 ms**, within 2.4%. The trend continued to one node
with 8 samples per GPU, at **365.4 ms** (3 repeats, spread 0.2%). Therefore the fixed cost per step dominates this
model at batch 32, and the right lever is fewer GPUs each doing more.

Older split rows, from the old plugin at batch 1 and 4, are not quotable. Two runs with identical recorded settings
differed by 1.69× (371.5 against 219.5 ms, jobs 7554351 and 7563780). Splitting across nodes is impossible on the old
plugin, which loses progress under bursts of small messages on subgroups (jobs 7554253, 7554367, 7563723). The new
plugin fixed that (job 7564035, 569.9 ms).

## Study 5 — What Does It Cost to Train 100 Epochs at Batch 32?

### What We Compared

The configurations of Study 4, each costed for 100 epochs of 1,368 steps. Wall time is steps per epoch × step time ×
epochs × 1.17. The factor 1.17 is the 128-node run's measured overhead for validation and checkpointing, which the
step time excludes.

### Results

| plan | nodes | step_ms | wall (h) | node-hours | updates |
|---|---|---|---|---|---|
| **1 node, not split** | **1** | **365.4** | **16.3** | **16.3** | **136,800** |
| 1 node, split 2 × 2 | 1 | 660.6 | 29.4 | 29.4 | 136,800 |
| 2 nodes, not split | 2 | 627.1 | 27.9 | 55.8 | 136,800 |
| 4 nodes, not split | 4 | 409.5 | 18.2 | 72.8 | 136,800 |
| 4 nodes, split 2 × 2, GPU order reversed | 4 | 536.3 | 23.8 | 95.4 | 136,800 |
| 4 nodes, split 2 × 2 | 4 | 576.6 | 25.6 | 102.5 | 136,800 |
| 4 nodes, split 4 × 1 | 4 | 626.8 | 27.9 | 111.5 | 136,800 |
| 8 nodes, not split | 8 | 492.7 | 21.9 | 175.2 | 136,800 |
| 8 nodes, split 2 × 2 | 8 | 707.7 | 31.5 | 251.7 | 136,800 |
| *the 128-node run, batch 512* | *128* | *576.5* | *1.7* | *216* | *8,500* |

**Table 13.** Projected cost of 100 epochs at batch 32, against what the 128-node run cost.

### What We Found

One node without splitting was both the cheapest and the fastest plan (Table 13): 16× the optimizer updates of the
128-node run for 7.5% of its node-hours. The ordering follows work per GPU, not the way the work is split. The
128-node run spent its parallelism on a larger batch, which buys fewer updates rather than more learning. Therefore we
moved production to one node.

The only cost was wall time. 16.3 hours exceeds the `debug` queue's limit, and `prod` will not take a single node, so
the run needed the `capacity` queue (1–4 nodes, up to 168 hours, one running job per project). The 1.17 factor was
borrowed from a 512-GPU run, where validation is spread much more widely; Study 6 measures the real figure.

## Study 6 — How Far Are Benchmark Timings from Production, and How Much Memory Is Needed?

### What We Compared

The one-node, 8-samples-per-GPU configuration, as a 60-step benchmark and at real production settings: full epochs,
512 validation samples, checkpointing. We then measured GPU memory at several batch sizes, with a corrected memory
measurement.

### Results

| setting | step_ms | epoch wall (s) | memory (GB) |
|---|---|---|---|
| 60-step benchmark (job 7580338) | 365.4 | — | 10.33 |
| production settings (jobs 7582088, 7585080) | **475** | **665–676** | 16.0 |

**Table 14.** Benchmark against production settings, one node at batch 32.

| run type | samples per GPU | global batch | peak PyTorch memory (GiB) | other GPU memory (GiB) | total (GiB) | share of the card |
|---|---|---|---|---|---|---|
| single-step | 8 | 32 | 19.23 | 8.01 | **27.24** | 69% |
| single-step | 12 | 48 | 27.69 | 8.04 | **35.73** | 90% |
| single-step | 16 | 64 | not measured | not measured | about 44 (predicted) | out of memory |
| two-step rollout | 4 | 16 | 18.21 | 8.00 | **26.21** | 66% |

**Table 15.** GPU memory per configuration with the corrected measurement. "Other GPU memory" is the CUDA context,
library workspaces and NCCL buffers. The card holds 39.49 GiB.

### What We Found

Production steps were about 30% slower than the benchmark: 475 against 365.4 ms (Table 14). The cause is input, not
logging. A twin run with logging off measured 474.9 ms against 475.6 with it on. A real epoch reads 43,776 samples
from 30 files, while a 60-step benchmark rereads a 1,920-sample window that stays cached. Therefore the ranking of
configurations from benchmarks holds, because they all carry the same bias, but planning should use 475 ms.

makani's own memory figure was misleading. It is sampled at the end of each epoch, after the step's temporary memory
has been freed, so it understates the real requirement more and more as the batch grows. That made a smooth curve
look like a cliff: 16.04 GB at 8 samples per GPU and 18.97 at 12, then out of memory at 16. The out-of-memory failure
at batch 64 (job 7580362) was not fragmentation: only 276.76 MiB was reserved but unused. It happened in the loss
computation, where the forward graph and the loss intermediates are alive at once. About 7.7 GB of the card was outside
PyTorch.

On 2026-09-02 we added two per-epoch log entries: the peak memory PyTorch reserved, reset each epoch, and the other GPU
memory. The CSV is unchanged, so no earlier row is invalidated.

With the corrected measurement, memory follows a simple model. Peak PyTorch memory in GiB is about **2.31 + 2.12 ×
(samples per GPU)**, plus a near-constant 8.0 GiB outside PyTorch (Table 15). It predicts the batch-64 failure: 16
samples per GPU need 36.2 + 8.0 = 44.2 GiB, more than the card's 39.49. A two-step rollout doubles the per-sample term:
it predicts 19.3 GiB at 4 samples per GPU, against 18.21 measured. Therefore a rollout fine-tune at 8 samples per GPU
would need about 44 GiB and cannot run, while 4 samples per GPU fits. This is a two-point fit with one check, and the
three earlier memory models were each refuted by the next measurement. Therefore measure each new configuration rather
than extrapolate.

## Study 7 — Does Placing Each Process Next to Its GPU Help?

### What We Compared

On Polaris the GPUs are wired to the processor sockets in reverse order (GPU 0 to socket 3, and so on, job 7531456),
while the mandatory CPU binding puts local rank 0 on socket 0. By default every process is therefore as far as
possible from its own GPU. `GPU_ORDER=reverse` undoes that. We measured it at 1 node unsplit (3 repeats each) and at 4
nodes split.

### Results

| configuration | GPU order | step_ms (repeats) | median | change |
|---|---|---|---|---|
| 1 node, batch 32, not split | default | 365.1 / 365.9 / 365.4 | **365.4** | — |
| 1 node, batch 32, not split | reversed | 366.7 / 368.6 / 369.7 | 368.6 | **+0.88% (slower)** |
| 4 nodes, batch 32, split 2 × 2 | default | single run | 576.6 | — |
| 4 nodes, batch 32, split 2 × 2 | reversed | single run | 536.3 | **−7.0% (faster)** |

**Table 16.** The effect of process placement.

### What We Found

The effect changed sign with the configuration (Table 16). Reversing helped by 7.0% when split traffic crossed the
network, and cost 0.88% on one node. The one-node difference is real. The default runs spread by only 0.2%, and a
default and a reversed run on the same node differed by +1.17% (jobs 7580482 and 7580507). The reversed repeats drift
upward, though, so 0.88% is not precise. Therefore placement cannot be applied as a rule, and the default order is
correct for the one-node production configuration.

## Study 8 — What Learning Rate Can This Model Train At?

### What We Compared

First a sweep at batch 32: four learning rates, 3 full epochs each, with a selection rule fixed before most arms
existed. Then the failures at higher rates at batches 32 and 48. Finally a pre-registered test of whether two
optimizer settings, the second-moment decay β₂ and the gradient clip, could raise the ceiling.

### Results

| learning rate | validation loss at epoch 3 | gradient norm at epoch 3 | verdict |
|---|---|---|---|
| 4.0e-4 (upstream FCN3's batch-32 value) | 0.03237 | 0.04966 | worst of the first three |
| 1.0e-3 (our shipped value) | 0.02655 | 0.02616 | |
| **2.0e-3 (square-root scaled from batch 8)** | **0.02352** | **0.01830** | **best** |
| 4.0e-3 (job 7585996) | 0.10703 | 0.00913 | 4.5× worse |

**Table 17.** The learning-rate sweep at batch 32.

| arm | job | validation, epoch 1 | epoch 2 | epoch 3 on | gradient norm, epoch 2 | outcome |
|---|---|---|---|---|---|---|
| batch 32, 4.0e-4 | 7584861 | 0.2302 | 0.0382 | 0.0324 | 0.1855 | trains |
| batch 32, 1.0e-3 | 7584961 | 0.1312 | 0.0319 | 0.0265 | 0.1142 | trains |
| **batch 32, 2.0e-3** | 7585026 | 0.0944 | 0.0299 | **0.0235** | 0.1013 | **trains, best** |
| batch 32, 4.0e-3 | 7585996 | 0.0724 | **0.1072** | 0.1070 | **1.05e7** | collapsed |
| batch 48, 2.0e-3 | 7586382 | 0.1120 | 0.0327 | 0.0263 → 0.0211 | 0.1399 | trains |
| batch 48, 3.0e-3 | 7586383 | 0.0923 | **0.1071** | 0.1069 | **6.30e7** | collapsed |
| batch 48, 4.5e-3 | 7586384 | 0.0816 | **0.1071** | 0.1070 | **3.22e11** | collapsed |

**Table 18.** Survival and collapse at batches 32 and 48.

| batch | β₂ | gradient clip | job | best validation loss | largest gradient norm | epoch of collapse |
|---|---|---|---|---|---|---|
| 32 | 0.95 | 32 | 7587776 | 0.08100 | 8.78e7 | 2 |
| 32 | 0.999 | 32 | 7587777 | 0.10686 | 7.86e12 | 2 |
| 32 | 0.95 | 1.0 | 7587778 | **0.01895** | 16.3 | **6** |
| 32 | 0.999 | 1.0 | 7587779 | — | — | 2 |
| 48 | 0.95 | 32 | 7587738 | 0.02477 | 738 | 4 |
| 48 | 0.999 | 32 | 7587739 | 0.10691 | 3.31e12 | 2 |
| 48 | 0.95 | 1.0 | 7587740 | **0.02013** | 1.03e8 | **6** |
| 48 | 0.999 | 1.0 | 7587741 | 0.10696 | 2.41e8 | 2 |
| 48 (learning rate 4.5e-3) | 0.999 | 1.0 | 7587742 | 0.10612 | 4.03e9 | 2 |

**Table 19.** The pre-registered test: every arm at learning rate 3.0e-3 (one at 4.5e-3), with β₂ and the clip varied.

### What We Found

The best learning rate at batch 32 is **2.0e-3**, bracketed on both sides (Table 17). The pre-registered rule picked it
from an open-ended range. Our stated prior, upstream's 4.0e-4, came third. A low gradient norm is not a health signal
on its own: the 4.0e-3 arm had the lowest norm and the worst loss.

Above the ceiling, training collapses within one epoch and never recovers (Table 18). Higher rates were strictly
better in the first epoch, but the runs first meet the full learning rate in epoch 2, and died there. The gradient
norm jumped by orders of magnitude, more for higher rates. All three collapsed runs settled into the same state,
validation 0.1067–0.1072 with a gradient norm about 30× below a healthy run's, from which cosine annealing cannot bring
them back. The 4.5e-3 collapse repeated in a second run at epoch 2, with the same final loss. Therefore crossing the
ceiling is an irreversible failure, not a setback.

The ceiling did not move with batch size: it lies between 2e-3 and 3e-3 at both batch 32 and batch 48. Linear scaling
of the learning rate with batch predicts that 3e-3 should have been safe at batch 48, and it was not. We hypothesised
that the ceiling is set by the curvature of the loss surface rather than by gradient noise. In that case averaging
more samples cannot raise it.

The pre-registered test upheld that hypothesis: **all 9 arms collapsed** (Table 19). Neither setting prevented
collapse; they only changed how long it took.
- **β₂ = 0.999 was the fastest route to collapse:** 5 of 5 arms died at epoch 2, with the largest gradient excursions
  measured. We had predicted this direction in advance, against the standing recommendation to raise β₂. An outlier
  gradient enters Adam's second-moment estimate with weight 1 − β₂, which is 0.05 at 0.95 but 0.001 at 0.999, so the
  longer memory barely damps the next step.
- **A clip of 1.0 delayed collapse** to epoch 6 at both batch sizes and gave the best loss of each batch before it
  died.

Of the nine predictions, 4 were right, 3 wrong, 1 ambiguous and 1 void. The two made against the prevailing
expectation were both right.

The pre-registered survival rule was too short. It judged survival at epoch 3, and the clip-1.0 arms passed it, then
collapsed at epoch 6. Under warm restarts, which return the learning rate to its peak every cycle, a survival test
must span several cycles. Had these arms stopped at epoch 3, we would have concluded that a tighter clip fixes the
ceiling, the opposite of the truth.

Therefore the ceiling is a property of the model, not of the optimizer settings, and production keeps learning rate
2.0e-3 with β₂ = 0.95. The fork's clip of 32 never engaged in production, whose largest gradient norm in 243 epochs
was 0.30; makani's own default of 1.0 is worth adopting, because it delays a collapse. Production runs one step below
an irreversible cliff, and its schedule returns to the peak rate every 20 epochs without re-warming. It has done so
safely every time.

## Study 9 — The One-Node Production Run

### What We Compared

Job **7585080** trained the 101-channel model on one node at batch 32 and learning rate 2.0e-3 for 243 epochs, in 46
hours 20 minutes (exit status 0). We compared it with the 128-node run.

### Results

| quantity | 128-node run (7566145) | **1-node run (7585080)** |
|---|---|---|
| nodes / GPUs | 128 / 512 | **1 / 4** |
| node-hours | 216 | **46.3** |
| global batch | 512 | **32** |
| optimizer updates | 8,500 | **332,424** |
| epochs | 100 | **243** |
| best validation loss | 0.018297 | **0.01284** |
| epoch of best validation loss | 100 (still improving) | 243 |
| checkpoints usable for an ensemble | 1 | **12** |
| throughput per GPU (samples/s) | 1.73 | **16.95** |
| samples per node-hour | 20,267 | **229,753** |

**Table 20.** The one-node and 128-node production runs.

| epoch | checkpoint | validation loss | training loss | gradient norm | change from previous cycle (×1e-5) |
|---|---|---|---|---|---|
| 23 | `ckpt_mp0_v22.tar` | 0.01402 | 0.01222 | 0.0043 | — |
| 43 | `ckpt_mp0_v42.tar` | 0.01341 | 0.01120 | 0.0040 | −61.8 |
| 63 | `ckpt_mp0_v62.tar` | 0.01316 | 0.01070 | 0.0039 | −24.7 |
| 83 | `ckpt_mp0_v82.tar` | 0.01304 | 0.01040 | 0.0039 | −11.7 |
| 103 | `ckpt_mp0_v102.tar` | 0.01299 | 0.01019 | 0.0039 | −5.6 |
| 123 | `ckpt_mp0_v122.tar` | 0.01295 | 0.01003 | 0.0040 | −4.0 |
| 143 | `ckpt_mp0_v142.tar` | 0.01291 | 0.00991 | 0.0037 | −3.8 |
| 163 | `ckpt_mp0_v162.tar` | 0.01289 | 0.00981 | 0.0042 | −2.4 |
| 183 | `ckpt_mp0_v182.tar` | 0.01288 | 0.00973 | 0.0037 | −0.7 |
| 203 | `ckpt_mp0_v202.tar` | 0.01286 | 0.00966 | 0.0040 | −1.8 |
| 223 | `ckpt_mp0_v222.tar` | 0.01285 | 0.00959 | 0.0036 | −1.4 |
| **243** | **`ckpt_mp0_v242.tar`** | **0.01284** | **0.00954** | **0.0037** | −0.8 |

**Table 21.** One checkpoint per 20-epoch cycle of the one-node run.

### What We Found

The one-node run reached a validation loss **29.8% lower** at 46.3 node-hours against 216 (Table 20). That is not a
claim that one node trains better. The 128-node run was still improving when its schedule ended, so this is not a
converged-against-converged comparison. The defensible claim is about cost. The one-node run did 9.8× the throughput
per GPU and 11.3× the samples per node-hour, because batch 512 on 512 GPUs leaves one sample per GPU, which starves the
hardware. Processing the same 10.64 million samples on 128 nodes would take 525 node-hours. Matching the same 332,424
updates would take 3,888 epochs, or 8,398 node-hours, 181× more.

The usual large-batch remedy is closed for this model. A larger batch normally gets a proportionally larger learning
rate, but linear scaling from batch 32 to 512 would want about 3.2e-2, an order of magnitude past a ceiling that
collapses irreversibly (Study 8). The 128-node run also had no warmup at all, because makani's warmup setting raises an
error under the plateau schedule it used. Therefore the decision was about batch size, not node count. Once the batch
is 32, 128 nodes cannot be used: that would be a sixteenth of a sample per GPU. We never ran the 128-node
configuration longer, so whether batch 512 could ever reach 0.01284 is untested.

The run was steady and converged well before it ended (Table 21). It ran at 683.6 s per epoch (5.27 epochs per hour):
645.8 s of training and 33.5 s of validation, 472.1 ms per step, and 67.79 samples per second. The rate was stable to
0.85% from first to last. Training and validation loss fell together for all 243 epochs, so stopping earlier would not
have helped. Every cycle-end gradient norm lay between 0.0036 and 0.0043, against 1e7 to 1e13 in the collapsed arms. The
last 54 epochs bought only 0.3%: a forecast of 0.01286 for epoch 243, made at epoch 189, landed within 2e-5 of the
measured value. Therefore the final cycles are worth running for their ensemble members, not for the loss.

## Study 10 — Batch 32 or Batch 48?

### What We Compared

Batches 32 and 48 at learning rate 2.0e-3, with the same schedule and the same 43,776 samples per epoch. We compared
them at equal data and at equal optimizer steps early in training. Late in training, we forked both from the same
epoch-74 checkpoint (jobs 7588118 and 7588120).

### Results

| what is held fixed | batch 32 | batch 48 | difference |
|---|---|---|---|
| equal data, early training | 0.02352 at 131,328 samples | 0.02627 | batch 48 is 11.7% worse |
| equal optimizer steps, early training | 0.02994 at 2,736 steps | 0.02627 | batch 48 is 12.3% better |
| equal data, late training (fork from epoch 74) | 0.01338 / 0.01331 | 0.01330 / 0.01328 | batch 48 is 0.57%, then 0.25%, better |

**Table 22.** Validation loss at batches 32 and 48.

### What We Found

The two early rows are one measurement read two ways (Table 22). More samples per update does improve progress per
update, by 55.1% at 1,824 steps, then 12.3%, 4.7% and 3.1%, decaying fast. But batch 48 takes 33% fewer updates for the
same data, and that dominates. Late in training, where gradient noise should matter most, batch 48 led by only
0.25–0.57%, and the lead was shrinking. That is the same size as batch 32's own gain per epoch (0.52%). Batch 48 cost
765.96 and 859.41 s per epoch against 682.42 and 675.10 for the same data, and used 90% of the card (35.73 of 39.49
GiB). The fork reproduced its parent: at epoch 76 the batch-32 arm read 0.01338 against production's 0.01336. Therefore
batch 32 stays.

## Study 11 — Where Does the GPU Time Go?

### What We Compared

A kernel-level profile (Nsight Systems, all 4 GPUs, steps 30–40) of the exact one-node production configuration (job
**7591822**). It is the first kernel-level measurement of makani in this project.

### Results

| category | share of kernel time | ms per step | kernel launches per step |
|---|---|---|---|
| **copy and layout changes (compute nothing)** | **27.1%** | **71.68** | 448 |
| other elementwise and reductions | 23.3% | 61.62 | 703 |
| matrix multiplications | 19.2% | 50.67 | 190 |
| NCCL all-reduce | 13.3% | 35.23 | 2 |
| Fourier transforms (spherical) | 5.6% | 14.78 | 36 |
| batch normalisation | 4.6% | 12.07 | 64 |
| other | 3.6% | 9.42 | 90 |
| **memory fills (compute nothing)** | **3.4%** | **8.89** | 95 |

**Table 23.** GPU kernel time on rank 0, 264.4 ms per step.

| rank | kernel time (ms per step) | kernels that compute nothing (% of compute) | matrix multiplications + Fourier transforms (% of compute) |
|---|---|---|---|
| 0 | 264.4 | 35.2 | 28.6 |
| 1 | 236.3 | 34.9 | 28.5 |
| 2 | 297.9 | 34.8 | 28.6 |
| 3 | 313.7 | 34.9 | 28.4 |
| **mean** | — | **34.9** | **28.5** |

**Table 24.** Compute time by rank, excluding NCCL. NCCL time is mostly one GPU waiting for the others, and it varies
from 3.4% to 27.2% across ranks.

### What We Found

makani spends more GPU time moving data than computing. As Table 24 shows, **34.9% of compute time is spent in kernels
that compute nothing**: copies, precision conversions, layout transforms and fills. Matrix multiplications and Fourier
transforms take 28.5%, a ratio of 1.23 to 1, and the four GPUs agree within half a percentage point. The largest single
kernel is a float copy (15.2%), and the third largest a complex-number copy (6.1%), consistent with real–complex
conversions around the spherical transform. PanguWeather on the same GPUs showed the same pattern: 47% of compute in
copies, 68% elementwise against 17% matrix multiplication (`polaris_bench_report.md` §4.3). Therefore this is a
property of the SFNO implementation, and the likely fix is a change of memory layout.

This is one 10-step capture under profiler overhead, so quote the milliseconds, not the shares. Kernel time (264.4 ms)
is also not wall time (472.1 ms per step); the gap is launch overhead and synchronisation, which this capture does
not attribute. No speedup is claimed. Any change to a hot path must first pass a numerical-equivalence check against a
captured baseline (DESIGN §4).

# Part II — September to December, on Slingshot

## Study 12 — Putting makani on Slingshot

### What We Compared

NCCL reaches Slingshot through a chain: NCCL, then the aws-ofi-nccl plugin, then libfabric, then its CXI provider,
then the network card. So the plugin, not any NCCL setting, decides whether Slingshot is used. We first tested the
network without makani, using NVIDIA's `nccl-tests` on identical nodes and changing one thing at a time. We then
added HPE's recommended rendezvous settings, and finally re-ran the makani node ladder on the fixed stack.

### Results

| arm | what changed | result |
|---|---|---|
| M1 | our build of aws-ofi-nccl **1.21.1** | fails: `No eligible providers were found` |
| M2 | 1.21.1 + `FI_PROVIDER=cxi` | fails the same way |
| M3 | 1.21.1 + `OFI_NCCL_PROTOCOL=SENDRECV` | fails |
| M4 | 1.21.1 + `OFI_NCCL_PROTOCOL=RDMA` | fails |
| M5 | the system's aws-ofi-nccl **1.6.0** | **works: 18.03 GB/s**, `Selected Provider is cxi` |
| M6 | `NCCL_NET=Socket` (TCP control) | works: 3.46 GB/s |

**Table 25.** Plugin comparison with `nccl-tests` all-reduce, 2 nodes, 8 ranks (job 7629082).

| message size (bytes) | without HPE settings (7629096) | with HPE settings (7630227) | change |
|---|---|---|---|
| 8,388,608 | 24.22 | 23.01 | −5.0% |
| 33,554,432 | 30.75 | 27.73 | −9.8% |
| 134,217,728 | 28.67 | 25.16 | −12.2% |
| 1,073,741,824 | 28.53 | 23.34 | −18.2% |

**Table 26.** The cost of HPE's rendezvous settings: 4-node all-reduce bus bandwidth (GB/s), plugin 1.6.0 with
`NCCL_PROTO=Simple`.

| nodes | GPUs | job | step_ms | vs 1 node | weak efficiency | samples/s | wireup (s) |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 7630420 | 118.6 | — | 100% | 33.73 | 2.81 |
| 2 | 8 | 7630443 | 146.9 | +23.9% | 80.7% | 54.46 | 14.18 |
| 4 | 16 | 7630472 | 186.4 | +57.2% | 63.6% | 85.84 | 21.96 |

**Table 27.** The makani ladder re-measured on Slingshot: the 53-channel scaling pack, 60 steps, 1 sample per GPU, the
same harness as Table 5. Every row records `provider=cxi`.

### What We Found

Our own plugin build could not use Slingshot at all. As Table 25 shows, every variant of version 1.21.1 failed, while
the system's version 1.6.0 worked at 18.03 GB/s, 5.2× the TCP control. The root cause is in the plugin's source:
1.21.1 omits a memory-registration flag (`FI_MR_PROV_KEY`) that the CXI provider requires, so no environment variable
can fix it. Under `nccl-tests` it fails loudly. Inside our training it silently fell back to TCP, which is how the
128-node run trained over TCP without an error. Therefore the working stack is the system plugin 1.6.0.

Plugin 1.6.0 alone was not reliable: it deadlocked on some message sizes, for example an all-gather at 512 KB. HPE's
rendezvous settings fixed that. They are `FI_CXI_RDZV_PROTO=alt_read`, `RDZV_EAGER_SIZE=0`, `RDZV_THRESHOLD=0`,
`RDZV_GET_MIN=0`, `DEFAULT_TX_SIZE=2048` and `RX_MATCH_MODE=hybrid`. With them, all-gather and reduce-scatter ran to 1
GiB with no errors. As Table 26 shows, they cost 5–18% of all-reduce bandwidth, still about 7× the TCP fallback.
Therefore we accept that cost in exchange for collectives that finish. HPE's `--disable_rdzv_get` option cannot be used
on Polaris: its `mpiexec` rejects it (job 7630201).

On the fixed stack, makani's 4-node step became **2.47× faster** than on the TCP stack: 186.4 ms against 460.5 (Tables
27 and 6). It was also slightly faster than the old-plugin ladder's 199.5 ms. These rows are one-epoch runs that
include warmup, so the efficiencies are the flattering read (Study 2). The absolute step times and the gap to TCP do
not depend on that.

GPU-direct transfers also need one library in place. libfabric looks for an unversioned `libcudart.so`. An environment
built only from pip wheels has just `libcudart.so.12`, so libfabric cannot register GPU memory, and connection setup
fails with `cxil_map: write error` (SQG job 7815096). makani's environment puts the CUDA toolkit's libraries on the
path, which ship that file. With a shim link, 2-node all-reduce reached 31.5 GB/s, against 17.2 GB/s when the data was
staged through host memory: GPU-direct is about 1.8× faster (job 7815637). Therefore a run counts as GPU-direct only
when its log shows `/GDRDMA` together with a bandwidth line. `Selected Provider is cxi` prints before the connection
is set up, so it proves nothing on its own.

## Study 13 — Does the Network Still Limit Scaling?

### What We Compared

Two questions. First, how well does a model scale on Slingshot? ACE2 had enough staged data to test this at 16 nodes;
makani did not. Second, now that the fabric works, would a large-batch run on many nodes become competitive with the
small-batch run? We answered the second by analysis, not by a 128-node job.

### Results

| | 1 node, 4 GPUs (7633560) | **16 nodes, 64 GPUs (7633410)** |
|---|---|---|
| global batch | 8 | **128** |
| median step (ms) | 716.2 | **746.5 (+4.2%)** |
| samples/s, total | 11.17 | **171.47 (15.35× for 16× the GPUs)** |
| weak-scaling efficiency | — | **95.9%** |
| node-seconds per sample | 0.08952 | 0.09331 (+4.2%) |
| GPU busy fraction | 0.9431 | 0.9412 |

**Table 28.** ACE2 weak scaling on Slingshot.

### What We Found

On Slingshot, the network costs almost nothing for a model with a long enough step. As Table 28 shows, ACE2 ran 16
nodes at 95.9% efficiency, costing 4.2% more node-hours per sample. In the TCP era, 8 nodes cost 109% more. The ladder
was not monotonic: the 2-node rung (815.3 ms) was 9.2% slower than the 16-node rung. This "2-node trough" has now
appeared on three unrelated models. It fits how ring all-reduce works: each GPU's share of the message shrinks as
nodes are added, while bandwidth between nodes stays flat, so the smallest multi-node world is the worst case.
Therefore efficiency at 2 nodes is a poor guide to efficiency at scale.

We could not repeat this test on makani, and we learned something from trying. Only one year of makani data was staged
for it, which caps a real-data run at 400 samples. A synthetic-data run made communication look worse, not better. At
1 node synthetic and real data agreed within 4.4% (123.8 against 118.6 ms). At 4 nodes synthetic data was 35% slower
(252.6 against 186.4 ms, job 7633729), apparently because real data's loading stalls hide part of the all-reduce.
makani's synthetic mode also uses a fixed set of 384 samples whatever the requested epoch size. Therefore synthetic and
real rows must not be compared across node counts, and two projections built on synthetic numbers were withdrawn.

The fabric fix does not change the case for few nodes. The quantity that decides it is measured on one node, where
there is no network. Batch 512 on 128 nodes means 1 sample per GPU, and to beat the one-node run's 229,753 samples per
node-hour it would need a single-node step under 62.7 ms at 1 sample per GPU. Two independent estimates for the
101-channel model put that step near 229–233 ms, 3.6–4.6× too slow. In optimizer updates per node-hour, one node at
batch 32 gives 7,180 against 39.4 for 128 nodes at batch 512, 182× better. Even the full 2.47× fabric gain leaves 74×.
Therefore the reason to use few nodes is now purely the batch size, a statistical question, not the network. With the
batch at 32, the remaining lever is the time per step.

We prepared an update-matched retrain of the depth-4 model on 128 nodes over Slingshot (batch 512, 1,008 epochs, so
the learning-rate curve matches per update). Its 45-minute smoke test, job 7809252, was submitted and released in
November, but no result was recorded and the job has aged out of the scheduler's history. At batch 512 each update costs
16× the samples, so even at perfect scaling the retrain would cost about 1,500 node-hours. We did not pursue it.

## Study 14 — Splitting the Grid Across GPUs, on Slingshot

### What We Compared

All four grid splits again, now on the fixed Slingshot stack: 2 nodes (8 GPUs), global batch 32, 4 sample-equivalents
per GPU in every arm (job 7669001). Part I's split runs had all used the TCP stack.

### Results

| split | step_ms | vs not split | epoch-2 training loss | epoch-2 validation loss |
|---|---|---|---|---|
| not split (h1w1) | **225.2** | — | 0.1098–0.1112 | 0.0879–0.0915 |
| 2 × 2 | 417.9 | +85.6% | in that range | in that range |
| 4 × 1 | 283.8 | +26.0% | in that range | in that range |
| 2 × 4 | 616.3 | +173.7% | **0.1394** | **0.1043** |

**Table 29.** Grid splits on Slingshot, 2 nodes, batch 32 (epoch 2 of 2 × 60 steps). The loss ranges cover the three
arms other than 2 × 4.

### What We Found

Splitting still costs time on Slingshot (Table 29). The unsplit run was fastest. The 4 × 1 split cost 26.0% and the
2 × 2 split 85.6%. Part I already found an 80.8% cost on one node, where there is no network at all. Therefore
splitting is a memory tool for this model, not a speed tool.

The 2 × 4 split, which hung on the TCP stack, now trains, but its loss is about 26% higher than the other three:
training 0.1394 against 0.1098–0.1112. A run that does not hang is not necessarily computing the same thing. Part I
diagnosed the hang as one rank per group taking a different path through parameter synchronisation. Therefore `w = 4`
must pass an equivalence check before any production use.

The unsplit 2-node run at batch 32 took 225.2 ms, against 627.1 ms for the same shape over TCP and 365.4 ms for one node
at batch 32. That is 81.1% of one node's per-GPU throughput.

## Study 15 — The Four-Node Configuration, and Where Its Time Went

### What We Compared

In October we moved to training on the model's own forecasts for 4 extra steps (`MULTISTEP=5`, `n_future` 4), in
fp32. At 2 samples per GPU that needs 31.4 GB per GPU (probe 7731736); 4 samples per GPU would not fit in 40 GB. So
batch 32 needs 16 GPUs, which is **4 nodes at 2 samples per GPU**. We then asked where that configuration's time went:
- **a speed review** of the literature and the code;
- **Tier 1:** removing host synchronisations from the training step;
- **Tier 2:** a kernel-level profile at 4 nodes, to decide whether CUDA graphs were worth building;
- **the data loader**, plus CUDA graphs on the real model.

Every speedup had to pass an equivalence check before adoption: after a fixed number of steps, its weights must sit
within the run-to-run noise of a seeded repeat (the "within noise" rule; bitwise identity is not required).

### Results

| what | measured | job | outcome |
|---|---|---|---|
| the depth-4 run before any speedup | median 922–924 ms per step, 1,306 s per epoch; 63 epochs about 91 node-hours, 22.9 h | G4D training log | baseline |
| removing host stalls (Tier 1) | speedup 1.0018 at 4 nodes | 7887868 | no gain: the GPU was not waiting on the host |
| reversed GPU order | speedup 1.0283, then 1.0157, at 1 node | 7889066, 7891026 | no gain |
| kernel profile (Tier 2), steps 30–40 | 500.1 ms per step; GPU idle 10.6%, exposed NCCL 8.1% of the step; copies and fills 24.1% and matrix multiplications 23.5% of kernel time | 7894158 | CUDA graphs not worth building (idle below the 20% bound) |
| loader state slicing | speedup 1.5695 at 4 nodes | 7902227 | **adopted** |
| sync-free fast train step | speedup 1.0554 at 4 nodes | 7902320 | **adopted** |
| CUDA graphs on the real model | speedups 1.0139 and 1.0131 | 7902471, 7902528 | no gain |
| combined | **1.6565: 696–738 to about 447 ms per step** (steps 101–300, 4 nodes) | | **adopted, on by default** |
| the December models in training | about 518 ms per step in the masked variants' first epoch (7950165, 7950166); the December model trained 40 epochs in 7 h 40 min (7980289) | | — |

**Table 30.** The four-node configuration and the speed work of November 2026.

| item | before | after |
|---|---|---|
| reading one sample (fancy channel index on the HDF5 state field) | 2,227 ms | 294 ms (whole frame, then select channels in numpy; bitwise the same) |
| GPU memory outside PyTorch (about 12 four-rank NCCL communicators) | about 8 GB per GPU | 2.3 GB with `NCCL_BUFFSIZE=1048576`, `NCCL_MAX_NCHANNELS=8` |

**Table 31.** The two concrete fixes found along the way.

### What We Found

The four-node configuration was limited by the data loader, not by the GPUs or the network. The kernel profile of
steps 30–40 found the GPUs busy 89% of the time, at 500.1 ms per step, but the full training log ran at a median of
922 ms. The difference came later in each epoch: in the one-node screens, the loader fell behind after about step 40,
once the 32-sample prefetch buffer had drained. The cause was a single read pattern. Picking channels out of the HDF5 state field
with a fancy index took 2,227 ms per sample; reading the whole frame and selecting channels in numpy took 294 ms, with
bitwise-identical data (Table 31). Therefore the largest speedup came from the loader, 1.57× on its own.

Removing host synchronisations helped only once the loader was fixed. On the stock step it bought nothing (Tier 1,
1.0018), because the GPU was not waiting on the host. After the loader fix, the sync-free fast step added a further
1.055×. CUDA graphs captured and trained on the real model once two problems were solved: capturing on the trainer's
own stream, and trimming NCCL buffers. Even then they gained only about 1.4%. Therefore the adopted settings are
`LOADER_STATE_SLICE=1`, `FAST_TRAIN_STEP=1` and `NO_HOST_SYNC_FWD=1`, now the launcher's defaults. Together they took
4-node training from 696–738 ms to about 447 ms per step.

Along the way we found that NCCL's buffers held about 8 GB per GPU outside PyTorch. Two NCCL settings cut that to 2.3
GB (Table 31), which matters wherever memory is tight. We also found that makani's stock step is not bitwise
reproducible from run to run, even unchanged. Equivalence therefore had to be defined against a seeded repeat, which
needed an opt-in seed because makani's initialisation was unseeded.

The masked December variants trained at about 518 ms per step in their first epoch, and the December model finished
40 epochs in 7 hours 40 minutes (Table 30). The copy kernels found in Part I (Study 11) are still there, at 24.1% of kernel time at 4 nodes. They
remain the main code-level opportunity, behind the same equivalence check.

# Across Both Parts

## Failures the Harness Refused to Time

The parser refuses a row rather than write a plausible number. Of the 30 rows in the scaling CSV, 15 carry no timing,
and the refusals form a catalogue of failures:

| class | jobs | cause |
|---|---|---|
| stale network path | 7553811, 7553824 | A pinned libfabric directory had vanished. A missing directory on the library path is silently ignored, so the pin did nothing and the network failed to initialise. |
| 4-node deadlock | 7553891, 7554143, 7554185 | The old plugin's fast protocols deadlock with NCCL 2.28.3 at 3 or more nodes; fixed with `NCCL_PROTO=Simple`. |
| split-grid hangs | 7554129, 7554253, 7554367, 7563723 | The old plugin under bursts of small messages on subgroups (Study 4). |
| faulty GPU node | 7563960, 7563991, 7564075, 7564123, 7564227 | `CUDA-capable device(s) busy` at start; fixed by requesting a spare node and pruning sick ones. |
| harness | 7564377 | no step timing, exit code 143 |
| message-size deadlock | 7565896, 7629096 | The old plugin deadlocked on a 41,088-element broadcast, the 101-channel encoder weight. This ruled the old plugin out for production. Reconfirmed with `nccl-tests` alone: all-gather deadlocked at 512 KB while all-reduce ran cleanly to 4 GiB. |
| silent TCP fallback | 7566145 (production) and all new-plugin rows | The new plugin falls back to TCP instead of failing (Studies 2 and 12). It went unnoticed for three weeks because the CSV records the plugin name, which is the same on both networks. Fixed in September: the parser now records the provider and refuses any multi-node row that is not `cxi`. |

**Table 32.** Failures that produced no timing row, by cause.

Two further failures were caught only because the guards exist. The parser reads the number of processes from the
trainer's own banner, so a set of independent single-process trainers cannot pass as one run. A separate guard rejects
a run that reuses cached samples across an epoch boundary.

## Predictions Recorded in Advance

Before the first multi-node job we recorded five predictions:

| prediction | outcome |
|---|---|
| a 4-node step is at least 10% slower than 1 node | right: +37.9% (+48.8% at 8 nodes); at 2 nodes it depends on whether warmup is included (+0.7% or +35.4%) |
| every multi-node row reports `AWS Libfabric` | right, except the network failure the column exists to catch |
| 4-node wireup is more than twice the 1-node wireup | right: 21.38 against 2.76 s, 7.7× |
| a synthetic-data run degrades less than a real one | never run |
| reversing the GPU order changes the step by less than 5% | right at 1 node (+0.88%), wrong at 4 nodes split (−7.0%) |

**Table 33.** The predictions recorded before the multi-node work.

Before the split-grid runs we predicted that the three upstream splits (4 × 1, 2 × 2, 2 × 4) would train, and that all
of them would be slower than twice the 8-node unsplit step (985 ms). The 4 × 1 and 2 × 2 splits trained, and the cost
ordering held where it could be scored. But both were far faster than 985 ms. That miss is what revealed that 8 samples
per GPU is much more efficient than 1 (Study 4). The 4 × 4 split we tried first appears nowhere in upstream makani.
Its tiles of 15 × 30 grid points are about 70× smaller than the most aggressive split upstream uses (FourCastNet 3
splits 721 × 1440 into about 180 × 180 per GPU).

The FourCastNet 3 paper trains on 512 A100s as an ensemble of 2 × batch 32 × a 2 × 4 split. Our 128-node run also used
512 A100s, but as pure data parallelism on a different model and dataset. It reproduces the paper's GPU count, not its
decomposition, and should not be described as an FCN3 reproduction.

## Not Measured

| gap | why it matters | cost |
|---|---|---|
| repeats of any ladder | every number here is a single run, and Study 1 shows a 20% unexplained gap on one node | about 3 jobs per rung, up to 10 nodes |
| the makani Slingshot ladder at 8 nodes and at production shape | Table 27 stops at 4 nodes with 1 sample per GPU and the 53-channel pack | a few `debug-scaling` jobs; needs more staged years for real data |
| the 128-node Slingshot smoke (7809252) | submitted and released in November, but no result was recorded | 1 job in `large`; not a decision input (Study 13) |
| a warmup-free ladder with logging off | decides between Tables 5 and 7 | 4 jobs, under 1 hour |
| a captured equivalence baseline for changes to the model's computation | speedups so far changed only how the step runs, and were checked against run-to-run noise; a layout fix for the copy kernels changes the kernels themselves | 1 short job |
| `OMP_NUM_THREADS` | the Part I rows ran with 8× CPU oversubscription, because PBS exports the CPU count; the rows stay comparable, but the absolutes were taken under it | deliberately unchanged |

**Table 34.** What has not been measured.

## Operational Facts

**Forking a run from a checkpoint fails silently unless the seeded file is named `ckpt_mp0_v0.tar`.** makani resumes
only if that exact file exists (`makani/train.py:101-105`). Seeded with any other version number, the job trains from
scratch with no warning. The epoch is read from inside the file, so a lone `v0` resumes at the right epoch. Always
check that the log says `resuming True` before trusting a warm start.

**A fork must also run with logging off (`WANDB=0`).** With logging on and resuming, makani looks for the original
run's logging state, which a fork does not have. Every rank then dies at start-up with what looks like a network
fault. Do not copy production's logging state into the fork: the fork would then write into production's history.

**Some launchers were written for the broken `module load conda` route.** The seven
`polaris_sfno_*` and `polaris_pack_e3sm_*full.pbs` scripts open with `module load conda` / `conda activate base`. In
September that failed with `conda: command not found`. ALCF has since fixed the module, but the working pattern is:

```bash
source "${MAKANI_ROOT}/../polaris_env.sh" || exit 2          # first: defines MEMBER_ROOT
source "${MAKANI_ROOT}/polaris/polaris_makani_env.sh" || exit 2
```

**Multi-node network settings.** Use the system plugin aws-ofi-nccl 1.6.0, `NCCL_PROTO=Simple`, and HPE's
`FI_CXI_RDZV_*` block (Study 12). makani's environment file sets all three. Every multi-node log must show
`Selected Provider is cxi`, and for GPU-direct transfers also `/GDRDMA`. Any new environment going multi-node needs an
unversioned `libcudart.so` on the library path.

**NCCL buffers take GPU memory.** About 8 GB per GPU sat outside PyTorch in NCCL's communicator buffers;
`NCCL_BUFFSIZE=1048576` and `NCCL_MAX_NCHANNELS=8` cut it to 2.3 GB. This matters when a configuration is close to
the 40 GB limit.

**Training jobs can hang at exit.** Many makani runs finish training and then sit idle until the time limit, with or
without logging. Once the last checkpoint and the line `Total training time` are in the log, the job is done and can be
cancelled with `qdel`.

**Long `preemptable` jobs must be submitted with `-r y`.** Preemption kills a job that was submitted without it, and it
does not restart; with it, the job restarts from its last checkpoint. The `capacity` queue runs one job per project at
a time.

**Queues.** The authoritative reference is `polaris_pbs_notes.md` §1b, which wins any disagreement. In short:
- `debug` takes up to 2 nodes;
- `debug-scaling` takes up to 10 nodes for 1 hour, one job per user;
- `prod` routes larger jobs to `small`, `medium` and `large` (100–496 nodes).

Settle settings at 10 nodes or fewer before climbing.

**Request a spare node at scale.** `-v TARGET_NODES=N` with `-l select=N+1` checks every node's GPUs, prunes sick
hosts and runs on the first N healthy ones. At 128 nodes a bad node is near-certain; the production run passed 129 of
129.

**Pack size.** A 60-step run at 1 sample per GPU needs 240 × nodes samples. The 2-year scaling pack covers 12 nodes, and
the 30-year production pack (43,800 samples) covers 182.

## Provenance

| what | jobs | log |
|---|---|---|
| Study 1, single node | 7553836, 7553890, 7554222, 7564184, 7564401, 7564492 | `makani_sfno/makani_mn_scaling.o<job>` |
| Study 2, old-plugin ladder | 7554222, 7554241, 7554216, 7564288 | same |
| Study 2, new-plugin ladder | 7564184, 7564264, 7564185, 7564137 | same |
| Study 2, warmup-free ladder | 7564492, 7564493, 7564555, 7564566 | same |
| Study 3, 128-node run | **7566145** | `.o7566145` and `/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/prod128_alldata_v2.log` |
| Study 3, 8-node pair | 7565972 | same |
| Studies 4–7 | 7580084, 7580122, 7580127, 7580162, 7580297, 7580312, 7580338, 7580404, 7580362, 7582088, 7585983, 7590355, 7580482, 7580507 | same |
| Study 8 | 7584861, 7584961, 7585026, 7585996, 7586382–7586384, 7587738–7587742, 7587776–7587779 | same |
| Studies 9–10 | 7585080, 7588118, 7588120 | same |
| Study 11 | 7591822 | same |
| network probes | 7553823, 7563854, 7563894, 7554170, 7563925, 7629082 | `makani_sfno/*.o<job>` |
| Study 12, network fix | 7629082, 7629096, 7630227, 7630201, 7630369, 7630420, 7630443, 7630472; SQG 7815096, 7815637 | `polaris_nccl_metrics.md`, `polaris_nccl_debug_info.md` |
| Study 13 | ACE2 7633560, 7633410; makani 7633729, 7633649, 7633881; 128-node smoke 7809252 | CHANGELOG 2026-09-18, 2026-09-19, 2026-11-03 |
| Study 14 | 7669001 | `makani_sfno/docs/2026-09-29_spatial_cxi_result.md` |
| Study 15 | 7731736, 7887868, 7889066, 7891026, 7894158, 7902227, 7902320, 7902471, 7902528, 7950165, 7980289 | `runs/makani_eval/perf_*` loop ledgers; CHANGELOG 2026-11-24 to 2026-12-09 |

**Table 35.** Where each result came from. The narrative behind each lives in `CHANGELOG.md`.

## Verdict

**For makani-SFNO on Polaris, the batch size decides the cost of training, not the node count or the network.**
Batch 32, with several samples per GPU, gave far more learning per node-hour than batch 512 on 128 nodes. The model's
learning-rate ceiling rules out the usual large-batch escape. Fixing the network (the system plugin, HPE's rendezvous
settings, GPU-direct transfers) made Slingshot nearly free: it is now an enabler, no longer the bottleneck. We train
on 4 nodes because fp32 depth-4 training fits only 2 samples per GPU. There the data loader was the bottleneck, and
fixing it gave most of a 1.66× speedup. Splitting the grid across GPUs costs time and is for memory only. The next speedup
is a layout fix for the copy kernels, behind an equivalence check.
