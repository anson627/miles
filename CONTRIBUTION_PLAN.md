# Miles contribution plan

This document is a working guide for understanding Miles and preparing a focused upstream
contribution. The primary target is
[`radixark/miles#1679`](https://github.com/radixark/miles/issues/1679): profiling FP8, MXFP8, and
NVFP4 execution on Blackwell.

## Decision

Start with a narrow, opt-in profiling contribution for #1679 and validate it on CoreWeave B200.
Do not begin by building a general profiling framework or changing low-precision kernels.

Issue [`#751`](https://github.com/radixark/miles/issues/751) initially looked like a good small
correctness fix, but current `main` already returns from the Megatron training path when
`debug_rollout_only` is set. Treat #751 as stale-issue verification, not implementation work,
unless its original reproduction still fails.

## Architecture

Miles is the RL control and integration layer around two specialized compute systems:

- **Megatron-LM** is the primary distributed training backend. It owns model-parallel execution,
  optimizer state, distributed collectives, and `torch_dist` checkpoints.
- **SGLang** is the rollout inference backend. It owns generation, sampling, KV caches, inference
  kernels, and CUDA graphs.
- **Miles** owns the RL loop, Ray placement and actors, prompt buffering, reward processing,
  routing, metrics, checkpoint orchestration, and the conversion/synchronization boundary between
  training weights and rollout weights.
- **FSDP2** is an alternative Miles training backend. It replaces Megatron on the trainer side,
  while SGLang remains the rollout engine.
- **Kubernetes/Kueue** supplies admitted GPU capacity, pods, networking, storage, and secrets. The
  Miles runtime then creates its Ray topology inside those allocated resources.

```mermaid
flowchart TB
    User["Launch script / Miles CLI"] --> K8s["Kubernetes workload<br/>Kueue admission + GPU placement"]
    K8s --> Entry["Miles entry point<br/>train.py / train_async.py"]

    subgraph Ray["Ray cluster managed by Miles"]
        Entry --> Placement["Placement groups"]

        subgraph Trainer["Trainer group"]
            Actor["Actor ranks"]
            Critic["Optional critic ranks"]
            Data["Data source / rollout buffer"]
            RL["Rewards, advantages,<br/>loss and optimizer step"]
            Data --> RL
            RL --> Actor
            RL -.-> Critic
        end

        subgraph Rollout["Rollout fleet"]
            Router["Miles Router<br/>health + load balancing + metadata"]
            SG1["SGLang server 1"]
            SGN["SGLang server N"]
            Router --> SG1
            Router --> SGN
        end

        Placement --> Actor
        Placement --> Critic
        Placement --> SG1
        Placement --> SGN
        Data -->|"generation requests"| Router
        SG1 -->|"tokens + metadata"| Data
        SGN -->|"tokens + metadata"| Data
    end

    subgraph TrainBackend["Training backend — choose one"]
        Megatron["radixark/Megatron-LM<br/>miles-main branch<br/>TP / PP / CP / EP<br/>optimizer + torch_dist checkpoint"]
        FSDP["PyTorch FSDP2<br/>alternative backend"]
    end

    subgraph InferBackend["Inference backend"]
        SGLang["sgl-project/sglang<br/>sglang-miles branch<br/>sampling + KV cache<br/>inference kernels + CUDA graphs"]
    end

    Actor --> Megatron
    Actor -. "when selected" .-> FSDP
    SG1 --> SGLang
    SGN --> SGLang
    Megatron -->|"convert/export and live weight sync"| SG1
    Megatron -->|"convert/export and live weight sync"| SGN
    FSDP -. "FSDP weight sync" .-> SG1
    FSDP -. "FSDP weight sync" .-> SGN

    Storage["Model, dataset, checkpoint,<br/>trace and metrics storage"] --> Data
    Storage --> Actor
    Storage --> SG1
    Storage --> SGN
    Actor --> Storage
```

### One synchronous iteration

```mermaid
sequenceDiagram
    participant T as Miles trainer
    participant D as Data source
    participant R as Miles Router
    participant S as SGLang
    participant M as Megatron-LM
    participant O as Metrics/checkpoint storage

    T->>D: Request prompts
    D-->>T: Prompt samples
    T->>R: Generate
    R->>S: Dispatch HTTP requests
    S-->>R: Tokens, log-probs, weight metadata
    R-->>T: Completed trajectories
    T->>T: Reward, filtering, advantages
    T->>M: Forward/backward/optimizer step
    M-->>T: Updated actor and training metrics
    T->>S: Convert and synchronize actor weights
    T->>O: Metrics and periodic checkpoint
```

Fully asynchronous mode separates rollout production from the trainer loop, but keeps the same
backend ownership and weight-synchronization boundary.

## Dependency contract

Miles development images intentionally use moving integration branches rather than stock releases:

| Component | Development source | Responsibility |
| --- | --- | --- |
| Miles | `radixark/miles:main` | RL orchestration and integration contracts |
| Megatron-LM | `radixark/Megatron-LM:miles-main` | Distributed training backend |
| SGLang | `sgl-project/sglang:sglang-miles` | Rollout inference backend |

Versioned Miles releases freeze the exact Miles, Megatron-LM, and SGLang commits. Every benchmark
or bug report must record all three revisions and the container digest.

Use this routing rule when deciding where a fix belongs:

| Symptom | First place to investigate |
| --- | --- |
| RL loop, Ray lifecycle, reward processing, routing policy, stale-weight admission | Miles |
| Model parallelism, optimizer, trainer collectives, distributed checkpoint | Megatron-LM or the Miles Megatron adapter |
| Generation, sampling, KV cache, inference kernel, CUDA-graph capture | SGLang or the Miles SGLang adapter |
| Training-to-rollout tensor conversion or weight synchronization | Miles, often with coordinated dependency validation |
| Admission, GPU availability, pods, Services, volumes, or secrets | Kubernetes/CoreWeave deployment |

When ownership is unclear, compare the dependency in isolation with the same dependency launched
through Miles. For example, a standalone SGLang success plus a Miles/Ray launch failure points to
the Miles adapter, launch environment, GPU mapping, or lifecycle rather than directly to SGLang.

## Primary contribution: low-precision profiling (#1679)

### Current status (2026-09-03)

- Opened [`radixark/miles#2789`](https://github.com/radixark/miles/pull/2789), **Add
  low-precision profiler summaries**, on 2026-08-27.
- Shared the PR in the community group chat; no maintainer response has arrived yet.
- The PR is ready for review and has no human comments or reviews. Its GitHub review state is
  `REVIEW_REQUIRED`; the trusted-CI approval job is currently skipped.
- Focused tests pass (`10 passed`), and B200 smoke profiles completed for BF16, MXFP8, and NVFP4.
- Next action: send one concise direct ping to `@zianglih`, who authored the low-precision roadmap
  and the merged MXFP8/NVFP4 work, with the PR link and ask whether the scope and event categories
  are acceptable and who should review it. If there is no response before the next community
  meeting, attend and raise the same bounded review question.

Suggested ping:

> Hi @zianglih — I opened #2789 for #1679 and validated the BF16, MXFP8, and NVFP4 paths on B200.
> Could you confirm whether the proposed summary categories and scope are appropriate, or point me
> to the best reviewer? I am happy to adjust the interface before expanding the work.

Do not add more features while waiting. Respond to review feedback, obtain CI approval if needed,
and keep the branch current with `main` without mixing benchmark expansion into this PR.

### Maintainer alignment

Comment on #1679 before implementation with a deliberately small first phase:

> I can contribute a B200-tested first slice: opt-in profiling around the existing low-precision
> paths, an uninstrumented-overhead check, and a reproducible BF16/MXFP8 comparison. I will reuse
> existing PyTorch/Transformer Engine instrumentation where possible, avoid kernel or checkpoint
> changes, and leave NVFP4/statistics expansion for a follow-up after the event schema is agreed.

Confirm these questions:

1. Should the first PR produce NVTX/PyTorch trace events, aggregate Miles metrics, or both?
2. Which layer is the desired instrumentation boundary: Miles, Megatron-LM, Transformer Engine,
   or SGLang?
3. Which existing B200 recipe should be the acceptance workload?
4. What disabled-path overhead and GPU-CI budget are acceptable?

### Phase 0: inventory and baseline

1. Read `miles/utils/profile_utils.py`, `docs/user-guide/monitoring.md`, and the existing
   low-precision recipes and tests.
2. Trace MXFP8 and NVFP4 operations across four distinct stages:
   - offline Hugging Face checkpoint conversion;
   - Megatron/Transformer Engine trainer forward and backward;
   - Megatron-to-HF live weight export;
   - SGLang rollout and live weight loading.
3. Inventory trace ranges and metrics already emitted by PyTorch, Megatron-LM, Transformer Engine,
   SGLang, and Miles. Do not add duplicate ranges simply because they are in another repository.
4. Run the chosen B200 recipe without new instrumentation and retain the environment record,
   logs, trace, and timing baseline.

Deliverable: a short mapping from each desired metric to the component that can measure it
correctly.

### Phase 1: smallest useful instrumentation PR

The initial PR should expose stable categories without promising that all categories can be
measured at the Miles layer:

- scale/amax calculation;
- quantization;
- GEMM;
- dequantization;
- layout and memory movement.

Implementation constraints:

- profiling is off by default;
- the disabled path performs no CUDA synchronization and allocates no per-step GPU objects;
- profiling does not change checkpoint formats, kernels, tensor values, or update ordering;
- asynchronous operations are not summed as though they were serialized;
- backend-specific operation names can be attributes, while the user-facing category schema stays
  stable;
- existing `TrainProfiler` flags and output locations are extended rather than creating a second
  unrelated profiler interface.

Prefer a trace-first design if aggregate timing would require device-wide synchronization. Aggregate
metrics can be derived offline from a trace until an asynchronous, low-overhead accumulator is
proven.

Tests:

- CPU tests for configuration, disabled behavior, category mapping, and output schema;
- a focused GPU test for range/event integration using the repository's existing CI registration;
- one B200 end-to-end validation with the supported low-precision recipe;
- an uninstrumented versus profiler-enabled overhead comparison.

### Phase 2: B200 benchmark and format expansion

Hold constant the Miles image, all dependency revisions, model, dataset, batch shape, sequence
lengths, topology, warm-up, and measured iterations. Compare:

1. BF16 baseline;
2. MXFP8 rollout plus MXFP8 training;
3. NVFP4 rollout plus NVFP4 training, only after the instrumentation interface is accepted.

Report median and a tail percentile for:

- end-to-end step time and tokens/s;
- rollout duration and rollout tokens/s;
- actor train duration and actor tokens/s/TFLOPS;
- profiler overhead;
- categorized low-precision durations that can be measured without misleading overlap.

Split benchmark results from instrumentation code if the result tables or recipes would obscure the
review of the profiler contract.

### Acceptance criteria

- The old behavior is unchanged when profiling is disabled.
- Enabling profiling does not alter numerical results or checkpoint artifacts.
- Every reported duration has a documented start/end boundary and synchronization model.
- The B200 run can be reproduced from recorded commands and pinned artifacts.
- Output identifies an actionable bottleneck rather than merely generating a large trace.

## Secondary contribution: controlled Miles performance baseline (#1499)

After the profiling interface lands, use it to support
[`#1499`](https://github.com/radixark/miles/issues/1499). Do not start with the complete
`{Miles, VERL} × {FSDP, Megatron}` matrix. First propose a reproducible Miles/Megatron B200 baseline
that separates rollout, waiting, and actor training time. Expand to another backend or framework
only after the harness and comparability rules are reviewed.

## Stale-issue verification: rollout-only profiling (#751)

Current `main` contains an early return from `MegatronTrainRayActor.train()` after rollout data is
logged when `debug_rollout_only` is active. Before writing code for #751:

1. run the original reproduction on current `main`;
2. confirm the profile artifact is written and the process exits successfully;
3. if it passes, comment with the validating commit and command so maintainers can close the issue;
4. only reopen implementation work if a different current path still accesses training-only state.

## B200 experiment record

| Field | Value |
| --- | --- |
| Miles commit | PR #2789 (`aqian/1679-low-precision-profiling`); pin final reviewed SHA before reporting benchmarks |
| Container image and digest | TBD |
| Megatron-LM commit | TBD |
| SGLang commit | TBD |
| GPU model and count | NVIDIA B200, count TBD |
| Driver, CUDA, NCCL, PyTorch, TE versions | Driver 595.91.07; PyTorch 2.13.0+cu130; TE 2.17.0; NCCL TBD |
| Cluster, namespace, queue | `use15`, `aqian`, local queue |
| Model and source revision | TBD |
| Dataset and revision | TBD |
| Training backend | Megatron-LM |
| TP / PP / CP / EP | TBD |
| Rollout topology | colocated/disaggregated, TBD |
| Precision recipe | BF16 / MXFP8 / NVFP4 |
| Batch and sequence lengths | TBD |
| Warm-up and measured iterations | TBD |
| Logs, traces, checkpoints | TBD |

## Working sequence

1. **Done:** implement the initial opt-in summary, focused tests, and BF16/MXFP8/NVFP4 B200
   smoke validation.
2. **Done:** open PR #2789 and share it in the community group chat.
3. **Now:** send one direct, low-noise ping to `@zianglih` requesting scope confirmation or
   assignment of the right reviewer.
4. **Next:** if there is no response before the next community meeting, attend and ask for a
   reviewer and a decision on the category/schema boundary.
5. Obtain trusted-CI approval, address review feedback, and record the final dependency revisions
   and image digest.
6. Extend the benchmark work or take on #1499 only after the first interface is accepted.
