# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.23.8] - 2026-12-17

### Fixed

- Updated `Cargo.lock` to move `pin-project-lite` (`0.2.17` to `0.2.19`) and
  `serde`, `serde_core`, and `serde_derive` (`1.0.229` to `1.0.230`) off yanked
  crates.io releases, leaving no yanked registry dependencies in locked builds
  or published Cargo packages.

## [0.23.7] - 2026-12-15

### Changed

- The measurement toolchain moves to AIPerf `0.15.0+inferlab.1` ([[ADR-0080]]):
  upstream AIPerf main (`844871b2b`) plus the one fix upstream has not merged,
  the heartbeat-watchdog shutdown fix (`ai-dynamo/aiperf#1468`). It brings
  upstream's v0.15.0 and post-v0.15.0 fixes to AgentX cache-pressure burst
  capping, ten-token agentic warmup outputs, resuming parents whose join was
  deferred by the warmup quota, retaining queued replay turns at warmup
  handoff, staggered first-request placement across the idle cap, disabling the
  progress-stall watchdog in the `agentx` preset, high-concurrency scaling,
  server-metrics bucket-edge percentile bounds and single-phase teardown
  memory, and controller/transport lifecycle. To match the updated `agentx`
  preset under [[ADR-0061]], the AgentX profile now declares and passes
  `record_progress_stall_timeout_seconds = 0`
  (`AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0`), moving workload records to schema
  version 29 ([[RFC-0005:C-EVIDENCE]]); this release cannot read schema-28
  workload records as current typed records. On real hardware (NVIDIA H200),
  serving and SPEED-Bench runs with server metrics preserved every AIPerf
  output InferLab reads with unchanged shape; normalized throughput, latency,
  and SPEED-Bench acceptance metrics matched `0.14.0+inferlab.1` on the same
  GPU and configuration within run-to-run variation, while native Prometheus
  histogram edge quantiles (`p1_estimate`/`p99_estimate` in
  `server_metrics_export.json`) reflect upstream's bucket-edge percentile fix.
  The SemiAnalysis AgentX 256k replay was requalified under the new build over
  the full 3600-second profiling window at root-tree concurrency 8
  (scenario-valid, 87 warmup requests and 1,426 profiling requests with no
  warmup errors, ordinary failures, or context overflows, diagnostic raw
  records preserved, and cleanup verified).

### Fixed

- Launch preflight no longer refuses a device whose driver reports no
  dedicated memory capacity. On a unified-memory device such as GB10,
  `nvidia-smi` reports `memory.total` as `[N/A]`; the server record now keeps
  that device's model, UUID, and driver version with a null
  `memory_total_mib` instead of failing with `invalid digit found in string`.
  Any other unreadable capacity still fails preflight. Server records move to
  schema version 19; this release cannot read, list, or stop a server started
  by an earlier InferLab, so stop those servers with the release that started
  them before upgrading.

## [0.23.6] - 2026-11-17

### Added

- A Specialized Engine server can run a KV store its Engine implementation
  ships ([[ADR-0078]]). Any KV store backend other than `mooncake` and
  `filesystem` names such a store; the stack declares its executable in
  `kv_store_command`, and the backend takes no settings. InferLab runs it like
  the Mooncake master, as `kv_store_command --listen <host:port>
  --metrics-port <port>`, ready on `GET /health` of the metrics port, and every
  Engine receives `--kv-tier-backend <name> --kv-tier-store <host:port>`.
- A Specialized Engine stack can declare `engine_metrics = true` to have
  InferLab allocate each replica a `metrics` port, recorded with its other
  ports and passed to rank zero as `--metrics-port` ([[ADR-0079]]), so a
  recorded run can read per-Engine counters without a fixed port colliding
  across replicas. Stacks that do not declare it are unchanged.
- Both ship as `inferlab-integration-specialized-engine==0.17.0`; the adapter
  protocol and the other integrations are unchanged.

### Fixed

- A Bench population or other runner-read JSON Lines artifact holding U+2028,
  U+2029, U+0085, or another Unicode line separator inside a value is read
  whole. The runners split such text at every Unicode separator, so a
  ShareGPT conversation containing U+2028 became two invalid rows, every
  later row was misnumbered, and a linear-session case whose requests all
  completed failed its population reconciliation. Every runner JSON Lines
  read now splits at newline only and reports an invalid row once, naming
  the artifact and line.
- A Bench's declared local source — a `random` source's `corpus`, an
  `images.source` directory, or a `replay` file — that is missing,
  unreadable, or whose digest differs from its `expected_sha256` now fails
  resolution, naming the path and the expected and observed digests. A
  recipe or Bench `--dry-run` exits non-zero, and a run fails before the
  server launches, instead of after the server reached readiness when the
  first Bench case prepared.
- A Specialized Engine KV store can be judged engaged. The integration reads
  each Engine's `kv_tier_publication_ms` from `GetServerInfo`
  `scheduler_info`, a protobuf Struct whose numbers arrive as floats such as
  `250.0`, but accepted only an integer, so every serve-state probe answer
  omitted the publication bound and was judged not engaged ("reported no
  store access and publication bound"). An integral, non-negative report is
  now recorded. Published as `inferlab-integration-specialized-engine==0.16.1`;
  the adapter protocol and the other integrations are unchanged. Workspaces
  selecting the Specialized Engine integration update the pin and relock.

## [0.23.5] - 2026-11-08

### Fixed

- A local workspace definition that redeclares an id already declared in a
  committed `.inferlab/workspace.d/` fragment now names that fragment as the
  earlier declarer, instead of `workspace.toml`.
- An lm-eval task YAML path that passes through a symbolic link is now
  rejected with a message naming the eval and its task YAML, instead of a
  stack source.
- `inferlab agent update --help` now describes what the command does: it
  reinstalls the plugin from the package embedded in the binary through each
  selected agent runtime. It does not compare plugin versions.
- A post-cleanup device residual probe that does not answer in time now
  reports its attempt bound, instead of the settle window that the cleanup
  completion waits replaced.

### Changed

- Code comments and the operator guides were proofread against the code;
  statements that no longer matched the behavior were corrected or removed.

## [0.23.4] - 2026-11-08

### Changed

- The measurement toolchain moves to AIPerf `0.14.0+inferlab.1` ([[ADR-0076]]):
  upstream AIPerf main plus the one fix upstream has not merged, the
  heartbeat-watchdog shutdown fix; the other commits the previous build
  carried are upstream now. It brings upstream's fixes to server-metrics
  collection at the warmup boundary and on long runs, failing a stalled
  benchmark instead of waiting, chat-template input token counts, zero-step
  speculative acceptance records, request timestamps, and AgentX child
  scheduling. On real hardware the Bench outputs InferLab reads are unchanged
  in shape, and serving and SPEED-Bench acceptance metrics against one server
  matched the previous build within run-to-run variation; the SemiAnalysis
  AgentX 256k replay was requalified under the new build.
- **Breaking:** a Specialized Engine replica spanning machines receives the
  common distributed-launch options ([[ADR-0077]]): every host gets `--nnodes`,
  its own `--node-rank` (`0` on host 0), and `--dist-init-addr` with host 0's
  rendezvous address, which host 0 binds and the others connect to. They
  replace `--host-count`, `--host-index`, `--rendezvous-listen`, and
  `--rendezvous`, with no aliases; an Engine switches in the same change that
  moves to this release.
- **Breaking:** the adapter protocol is version 16. `kv_transfer` is a
  mechanism name rather than a choice between `mooncake` and `nixl`
  ([[ADR-0075]]): lowercase letters, digits, `-`, and `_`. Each integration
  accepts its own names and rejects any other before launch, so vLLM, SGLang,
  TensorRT-LLM, TokenSpeed, and Dynamo accept exactly what they did. The
  Specialized Engine passes any name to its Engine as
  `--disaggregation-transfer-backend`, so an Engine with its own transport runs
  prefill/decode under its true name and records state it; a misspelled name
  there fails only when the Engine refuses it. The Adapter SDK is 0.16.0; the
  vLLM, SGLang, and TensorRT-LLM integrations 0.15.0; TokenSpeed and the
  Specialized Engine 0.16.0; `inferlab-gateway-smg` 0.6.0,
  `inferlab-gateway-dynamo` 0.5.0, and `inferlab-kvstore` 0.3.0. Server records
  move to schema version 18, recipe records to 8, and workload records to 28.
  This release cannot read, list, or stop a server or recipe started by an
  earlier InferLab; it names the record's unsupported schema version. Stop
  them with the release that started them before upgrading.

### Fixed

- An lm-eval Eval whose server answered a generation request with an HTTP
  error no longer fails every request with `AttributeError: 'CapturedAsyncResponse'
  object has no attribute 'status'`. The recording wrapper added in 0.23.3 did
  not expose the response status that lm-eval reads on its retry path, which
  also hid the server's own status and body; both are now logged by lm-eval and
  kept in `generation-outcomes.jsonl`.

## [0.23.3] - 2026-11-07

### Changed

- A machine's `host` is looked up once, on the machine running InferLab, and
  its address is used everywhere: the Engine's listen address, every endpoint
  and named port, readiness and metrics checks, prefix-cache control, the
  Bench client, and `INFERLAB_SERVE_BASE_URL` ([[ADR-0074]]). Previously each
  of them resolved the name itself, so a machine whose hostname maps to
  127.0.1.1 in `/etc/hosts` could pass readiness on that address while AIPerf
  connected to the machine's network address and was refused, failing every
  Bench in warmup. A name with an IPv4 address uses its first IPv4 address,
  otherwise its first IPv6 address, which is bracketed wherever it is joined
  with a port. `--dry-run` and the server record show each machine's `host`
  and address under `placement.addresses`; a name that does not resolve fails
  resolution naming the machine; a loopback address on a server that also uses
  an SSH machine warns at start. The SMG and Dynamo Gateway packages no longer
  resolve names themselves.
- A Bench case whose client exits before AIPerf reports profiling readiness
  now names the directory of AIPerf's own log, where a refused connection or
  other AIPerf failure is recorded.
- An Eval or Bench case now fails when a server process has exited, checked
  before and after each one, naming the process and the `inferlab serve stop`
  command. A static-matrix Bench then skips its remaining cases, and a recipe
  skips its remaining workloads and cleans up at once, so a server that lost a
  process no longer keeps producing measurements or holding devices until the
  recipe ends. Each process is observed within a bounded attempt, so an
  unreachable host stops the measurement, reported as a process that could not
  be observed, instead of blocking it.
- Every process InferLab gives devices — server processes, containers, and
  `inferlab run` with a projected placement — now also receives
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Device ordinals in machine bindings are
  `nvidia-smi` indices, which follow PCI bus order, while CUDA enumerates
  fastest-first by default, so on a machine with mixed GPUs a process could
  open other devices than the ones InferLab checked. An integration may not
  render the variable, and a container's `pass_env` may not name it.
- **Breaking:** a `cold` or `primed` Bench over a generated population
  (`random`, `random_mixture`) in a static matrix no longer resets the server's
  prefix cache ([[ADR-0072]]). Each execution draws a nonce, recorded in the
  plan and the record, and each case reads its own population: warmup entries
  from the case's warmup namespace, profiling entries from its profiling
  namespace, so no case, phase, run, or other Bench shares content, while the
  seed keeps lengths, prefix lengths, and groups identical. `cold` now means
  nothing the window could reuse exists, not an empty cache. These Benches no
  longer need a reset capability, so they run on servers that declare none,
  such as SGLang with a KV store. Prompts differ between runs; regenerate them
  from the recorded seed and namespaces. Replay, dataset, linear-session, and
  adaptive Benches keep resetting, and `uncontrolled` keeps the shared
  seed-keyed population.
- **Breaking:** the Specialized Engine integration renders only what InferLab
  allocates ([[ADR-0071]]): `--listen`, `--model`, `--served-model-name`, the
  prefill/decode arguments, and a KV tier's backend and directory, with the
  Engine's devices as its `CUDA_VISIBLE_DEVICES`. It no longer renders
  `--tensor-parallel-size`, `--data-parallel-size`, `--context-parallel-size`,
  `--expert-parallel-size`, or any tuning option. A role declares only
  `devices`; declaring a `parallelism` component fails planning. Every other
  Engine option, layout included, goes in the role's `extra_args` with the
  Engine's own spelling. The typed settings `default_max_output_tokens`,
  `max_num_batched_tokens`, `gpu_memory_utilization_percent`,
  `workspace_reserve_mib`, `prefix_cache_*`, and `kv_tier_*`, and the stack
  setting `kv_tier_publication_seconds`, now fail planning with a pointer to
  Engine arguments. An Engine must report `data_parallel_size` in
  `GetServerInfo` `server_args`: readiness reads it for every Engine from the
  Gateway's `/workers` registry, the record keeps it, and Bench derives the
  cache-owning targets from it. A primed start that the Gateway cannot condition
  therefore fails after the server is ready and before any reset, naming the
  reported counts.
- **Breaking:** a Specialized Engine given a KV tier, `mooncake` or the new
  `filesystem`, receives `--kv-tier-backend` with the backend beside
  `--kv-tier-store`, and reports `kv_tier_access` and
  `kv_tier_publication_ms` beside `kv_tier_state` and `kv_tier_store`.
  Readiness requires every Engine engaged at its rendered store address or
  directory with one access per role, the shared prefix cache follows the
  reported access, and a primed start waits the largest reported publication
  bound.
- **Breaking:** the adapter protocol is version 15. The Adapter SDK is 0.15.0;
  the vLLM, SGLang, and TensorRT-LLM integrations 0.14.0; TokenSpeed and the
  Specialized Engine 0.15.0; `inferlab-gateway-smg` 0.5.0,
  `inferlab-gateway-dynamo` 0.4.0, and `inferlab-kvstore` 0.2.0. Server records
  move to schema version 17, recipe records to 7, and workload records to 27.
  Stop servers and recipes started by an earlier InferLab before upgrading.
- Every lm-eval Eval keeps lm-eval's per-sample log, including single-trial
  runs: each question's responses, filtered answer, and score. Previously only
  repeated trials kept it, so a multi-question Eval such as GPQA kept
  aggregate scores only. The log omits each question's document and rendered
  prompt, which the task reproduces, and keeps lm-eval's hashes of both.

### Added

- SMG Gateway and P/D Router settings (Specialized Engine, and the TokenSpeed
  P/D Router) accept `extra_args`: SMG options of your own, such as
  `--worker-startup-check-interval`, appended after every option InferLab
  renders and recorded verbatim. An entry naming an option InferLab renders,
  or a bare `--`, fails planning.
- A recipe run whose server has `profiling = true` but that selects no
  `--capture` now warns at start and at the end (`no capture taken`), naming
  `--capture` and the recipe's workloads. The server runs instrumented either
  way, so such a run used to finish successfully with no profile.
- A Specialized Engine `serve` replica can span machines ([[ADR-0073]]). Place it
  as an explicit rank list in the local bindings, one rank per machine: host 0
  receives `--listen`, `--host-count`, and `--rendezvous-listen` on a port from
  its machine, and every other host receives `--host-count`, `--host-index`,
  `--rendezvous`, and its own machine's model locator. The Gateway, readiness,
  and observed facts address host 0, which answers for the whole replica.
  Hosts with unequal device counts, multi-host prefill/decode, and multi-host
  profiling are rejected before launch.
- A `filesystem` KV store backend: a tier directory on a shared file system
  that each machine binds as `kv_tier_directory` in its local machine binding
  and that every Engine on the machine receives unchanged. InferLab runs no
  process for it and never creates, inspects, or cleans the directory; other
  servers may share it, and keeping it undisturbed during a measurement is up
  to whoever runs it. A server on a machine without a binding fails
  resolution, naming the machine.
- A single-trial lm-eval Eval records each generation request and every HTTP
  attempt's returned text, reasoning content, finish reason, server token
  usage, timing, and status as it runs, so the questions answered before a
  timeout or interruption are kept.

### Fixed

- A replayed population can stop at end of sequence again. Populations written
  under `output_stop = "eos"` expressed it as an empty `extra`, which could not
  override the exact-length default every replayed request starts from, so
  their replay generated to the full output length; they now carry
  `"ignore_eos": false` explicitly. An entry you write yourself does the same
  with `"extra": {"ignore_eos": false}`. Entries without a stop member keep
  generating exactly their `output_length`, and other `extra` members still
  reach their requests. Populations exported under `eos` by earlier releases
  replay at full length; add `"ignore_eos": false` to their entries or export
  them again.
- Recording Eval request payloads no longer re-reads the evidence file for
  every request, which made long Evals spend time quadratic in their request
  count.

## [0.23.2] - 2026-10-28

### Added

- Image builds project the activation scripts the stack's Pixi environment
  composes ([[ADR-0070]]): the image entrypoint sources them with bash in
  Pixi's order before every process it starts, so host-dependent activation
  such as a driver-conditional CUDA compatibility library path now works in
  built images. Scripts must be committed workspace files that do not
  reference `PIXI_PROJECT_ROOT` or the workspace root; resolution rejects
  other scripts, dry-run included. Dry-run output and image records list the
  scripts with content digests; their content enters the image content
  closure and package reuse. Assembly runs the activation once and fails when
  it fails or the base image has no bash. A script that exits non-zero at
  container start stops the command and is named on stderr. Each fresh package
  build records the environment it received.

### Fixed

- Image activation now composes activation declared directly on an
  environment and under the `linux` and `unix` target selectors, which image
  projection previously dropped silently. Projected `[activation.env]` values
  now expand against the environment the activation scripts leave, not against
  other projected values.

## [0.23.1] - 2026-10-27

### Fixed

- The runtime accepts the `null` that the released adapter and measurement
  clients write for an unset defaulted protocol field, reading it as the
  field's default. In 0.23.0 every serving Bench over a dataset, replay, or
  speed request source failed at population preparation before its first
  request, a replay with prefix sharing or a primed start failed the same
  way, and vLLM, SGLang, TensorRT-LLM, and TokenSpeed serve plans were
  rejected because the plan left the serve-state probe unset. The protocol
  version and the published integration packages are unchanged; upgrading
  InferLab alone fixes these runs.

## [0.23.0] - 2026-10-27

### Added

- Servers, roles, cases, and `--set` can declare `devices`, the
  whole-replica device count of each model-serving role ([[ADR-0068]]).
  When declared it is the only placement authority: with no parallelism
  declared the integration renders pure tensor parallelism of that width,
  an omitted outer tensor parallelism is filled to match it, and a layout
  that the framework would place on a different number of devices is
  rejected before launch. Placement failures name the declared `devices`
  and the layer that declared it. The `parallelism` components keep
  working as a mapping onto framework options, read per integration as
  the backend support matrix states, and are deprecated in favor of
  `devices` plus framework layout settings.
- A Specialized Engine may run attention data, context, and expert
  parallelism inside its one rank process: attention tensor x data x context
  parallelism equals the device count and expert parallelism divides it. The
  worker receives `--tensor-parallel-size` as the attention tensor-parallel
  width plus `--data-parallel-size`, `--context-parallel-size`, and
  `--expert-parallel-size`, each only when not 1, so pure tensor-parallel
  Engines see an unchanged command.
- A routed `single` server may run several `serve` replicas behind its one
  Gateway, and a server with a Gateway may declare typed `gateway_settings`.
  The Specialized Engine uses both: its SMG Gateway routes across every
  replica with the declared `policy` (`least_load` by default), and the
  server is ready only when SMG's `/workers` registry lists every replica as
  healthy, because SMG's `/readiness` turns ready after the first worker.
- A stack may declare `settings`, facts of the framework or Engine
  implementation it realizes that every server and role using it shares. The
  stack's integration validates them, fills its defaults, and returns the
  effective values, which dry-run output and server records keep; an
  integration that defines none rejects every declared one.
- A `single` server may declare an external KV store,
  `kv_store.backend = "mooncake"`, which InferLab runs as its own process
  beside the Gateway or the first replica: started first, ready before any
  Engine, stopped last, and fatal if it exits. vLLM consumes it through
  `MooncakeStoreConnector`, SGLang through HiCache's `mooncake` storage
  backend, and a Specialized Engine through `--kv-tier-store`; each
  integration keeps its own memory setting. The new
  `inferlab-kvstore` 0.1.0 package renders the master, one module per
  store backend.
- With a KV store, controlled cache starts clear the store too. vLLM's
  reset adds `reset_external=true`; SGLang declares no reset, so its cold
  and primed starts are rejected, because `/flush_cache` leaves HiCache's
  storage backend intact. An integration may declare a shared prefix cache,
  which a primed start conditions with one request for the whole server; the
  Specialized Engine does, and gains the typed `kv_tier_capacity_bytes`,
  `kv_tier_snapshot_interval`, and `kv_tier_timeout_seconds` settings.
- A Specialized Engine keeps serving without its store, so InferLab reads each
  Engine's `kv_tier_state` and `kv_tier_store` from its `GetServerInfo`
  through the integration's new `probe_serve` adapter operation: the server
  becomes ready only once every Engine has engaged the store, every Bench case
  records the state at its profiling window's start and end, and a case fails
  when any Engine is not engaged at either boundary. SMG `/flush_cache`
  resets now also require SMG to report every worker flushed.
- The Specialized Engine serves the `prefill_decode` topology behind one
  fused SMG Gateway and P/D Router, with independent prefill and decode
  replica counts. Each Engine receives `--disaggregation-mode`, the declared
  `--disaggregation-transfer-backend`, and on prefill an InferLab-allocated
  `--disaggregation-bootstrap-port`. A prefill/decode server may declare a
  KV store: both roles connect to it, prefill reading and writing and decode
  writing its output blocks, and both are probed. It cannot yet be profiled.
- A KV store plan declares each role's store access, `read_write` or
  `write`, in place of a server-wide shared-prefix-cache flag. The server
  shares one prefix cache when every cache-owning role reads and writes, and
  the serve-state probe covers only roles that use the store. vLLM, SGLang,
  and TokenSpeed reject a store on a prefill/decode server.
- A KV store plan may declare a publication bound: how long after a request
  completes a prefix it wrote may take to become readable. A primed start on
  a shared prefix cache waits it after conditioning, and the workload record
  keeps the wait. A Specialized Engine stack declares it as
  `kv_tier_publication_seconds` (default 0).
- A server with a P/D Router may declare `pd_router_settings`. SMG-backed
  integrations take `prefill_policy` and `decode_policy` there (default
  `round_robin`), so TokenSpeed prefill/decode routing is now configurable.
- A recipe may declare `case`, the server case its runs select unless
  `--case` names one, and local bindings may declare `recipe_placements`, the
  placement each recipe's runs select unless `--placement` names one. A
  recipe therefore reproduces its run without invocation flags, and records
  name `recipe` as the selection source. A `recipe_placements` entry that
  names an undeclared recipe or placement fails workspace loading.
- `cold` and `primed` cases over a generated prefix-sharing population
  record each request's reuse opportunity — reusable tokens and whether the
  prefix was `first`, `in_flight`, or `available` when the request was sent —
  and report `available_miss_ratio` and `available_reuse_efficiency`.
- A generated `prefix_sharing` source may declare `groups`, several
  independent canonical shared prefixes, and a `popularity` of `uniform` or
  `{ zipf = s }` for how often each is drawn. Each entry draws its group
  under the Bench seed and its evidence records the group; a primed start
  conditions every group, and reuse opportunity counts only earlier requests
  of the same group.
- Serving Benches publish `draft_accepted_tokens`, `draft_tokens`, and
  `draft_acceptance_rate` when responses report accepted and rejected
  prediction tokens in their usage, as SMG does for a speculatively decoding
  Specialized Engine; the console groups them with the speculation metrics.

### Changed

- **Breaking:** the adapter protocol is version 14, which carries the
  declared `devices` in planning requests. The Adapter SDK is 0.14.0; the
  vLLM, SGLang, and TensorRT-LLM integrations 0.13.0; TokenSpeed and the
  Specialized Engine 0.14.0; `inferlab-gateway-smg` 0.4.0 and
  `inferlab-gateway-dynamo` 0.3.0. Server records move to schema version
  16, recipe records to 6, and workload records to 26. Stop servers and
  recipes started by an earlier InferLab before upgrading.
- **Breaking:** the Specialized Engine integration now renders the Engine's
  layout, prefill/decode, and KV-tier arguments itself, so its `extra_args`
  reject `--data-parallel-size`, `--context-parallel-size`,
  `--expert-parallel-size`, `--disaggregation-mode`,
  `--disaggregation-transfer-backend`, `--disaggregation-bootstrap-port`,
  `--kv-tier-store`, `--kv-tier-capacity`, `--kv-tier-snapshot-interval`, and
  `--kv-tier-timeout`. A server that passed them there fails planning: declare
  `devices` and `parallelism` for the layout, the `prefill_decode` topology
  with `kv_transfer` for disaggregation, and `kv_store` with the
  `kv_tier_capacity_bytes`, `kv_tier_snapshot_interval`, and
  `kv_tier_timeout_seconds` settings for the KV tier instead.
- The Specialized Engine guide and contract follow the current SMG worker
  protocol (`smg-grpc-proto` 0.4.27 and `smg-grpc-client` 1.15): an Engine
  that is to be profiled implements `StartProfile` and `StopProfile`, which
  the Gateway's profiling actions invoke; a speculatively decoding Engine
  reports accepted and drafted speculative-token counts on each completion;
  and the contract leaves scheduling, batching, and sampling to the Engine
  rather than describing serial greedy generation.
- A Specialized Engine stack may declare `settings.engine_command`, the
  Engine implementation's executable and its fixed arguments, so each Engine
  can ship under its own name. The Engine renders as `engine_command`
  followed by the contract arguments; the default is the former fixed
  command, `inferlab-token-engine smg-worker`.
- The Specialized Engine guide describes the contract for any Engine
  implementation, with a table of what an Engine implements and which
  InferLab capability each part enables. The backend support matrix qualifies
  `devices`, data x expert parallel layouts, several replicas, the KV store
  with its tier-state probe, and Gateway cache resets on an 8-device MoE
  Engine baseline.

### Fixed

- A prefill/decode server whose fused Gateway/P/D Router declares a
  server-metrics port on the P/D Router no longer fails planning with E2001;
  the check now uses every port the fused process serves.
- An SMG-backed server that selects `power_of_two` over fewer than two
  workers in a pool is rejected during planning instead of its Gateway
  exiting at startup.
- A placement whose replicas draw their ports from the machine's list no
  longer fails when the Gateway declares an explicit `endpoint_port`:
  explicit ports are now reserved before any port is drawn, so a replica can
  no longer take the Gateway's port first.
- A server start now fails as soon as any started process exits before the
  server is ready, naming that process. Previously a process that had passed
  its own readiness and then exited went unnoticed while a later process was
  still starting, so the start ran out the whole readiness budget and blamed
  the process still being waited on.
- The Specialized Engine integration no longer declares a
  `POST /prime_prefix_cache` conditioning fan-out, which current SMG Gateways
  answer with 404. A primed start conditions the Engine, the contract's single
  cache-owning target, through ordinary requests.
- An SMG Gateway whose machine binding declares a hostname as its `host` now
  starts. SMG binds only IP addresses, so the Gateway is rendered to bind the
  address the hostname resolves to, and the recorded command shows it; a host
  that does not resolve fails rendering with a message naming it. An IP
  address is used as before.
- Dynamo workers and their etcd discovery no longer require their machines to
  be bound by IP. A hostname renders as the first address it resolves to
  other than loopback, in every listener and advertised address; a hostname
  that does not resolve, or resolves only to loopback, which processes on
  other machines could not reach, is rejected before launch.
- A primed Bench whose generated source shares a `shared_prefix_ratio` over a
  range of input lengths or a mixture of shapes no longer fails preparation
  when the population never draws the longest allowed input. Every group is
  conditioned through the longest prefix the population drew, which the
  record carries; a dry-run leaves that length unresolved.

## [0.22.1] - 2026-10-17

### Changed

- Cleanup no longer gives the environment a fixed time to finish what it
  was asked to do ([[ADR-0067]]). After a server, Eval or Bench client,
  recorded run, profiler agent, or InferLab's own docker or SSH client is
  signalled, InferLab waits until none of its threads lives; after a
  container removal is requested, until the container is gone; after
  cleanup, until held device memory is released. A wait ends when its target
  is gone, when nothing attributable to the target has progressed for 30
  seconds — CPU time of its remaining threads, released memory, dirty and
  writeback bytes, container status, device memory — or after 30 minutes of
  work that never finishes, and a new Ctrl+C ends it; an unfinished wait
  leaves cleanup unverified and retryable with `serve stop`. This replaces
  the 10-second post-kill grace, the 30-second container-removal, remote
  cleanup, and device-settle deadlines, and the 5-second client reap grace.
  Long waits say what they are waiting on.
- Server records move to schema version 15, workload records to 25, and run
  records to 2: each cleanup records its completion waits — how each ended,
  the signals it read, when it last saw progress, and what remained — in
  place of the fixed grace and deadline fields, and a container removal
  records why `docker rm -f` did not complete it. Stop servers started by an
  earlier InferLab before upgrading.

### Fixed

- Stopping a server that holds a large footprint no longer reports
  unverified cleanup while it is still exiting. A server releasing about
  190 GB of pinned host memory needs about 20 seconds after SIGKILL; Docker
  gives up on its own kill wait after about 12 seconds with "did not receive
  an exit event", which InferLab took as final, and a server launched
  directly on the host could be judged exited while one of its threads was
  still releasing that memory.

## [0.22.0] - 2026-10-14

### Added

- Concurrent servers can share one host's machine binding, devices, and port
  pool ([[ADR-0065]]). Before allocating from a pool, resolution observes
  each candidate machine in placement order until one fits: the TCP ports
  listening there, the devices reporting compute applications, and what the
  workspace's records hold — a starting server its ports and devices, a
  running server its ports, a running recipe both until its server record
  exists. It takes the first free ports and devices in declared order and
  lists each skipped one under `unavailable_ports` or `unavailable_devices`
  with its holder. A listening socket names its process when `ss` shows it,
  and a holding record names its kind, status, and the `serve stop` or
  `recipe stop` command that releases it. Too few free devices, or a held
  explicit `endpoint_port`, fails resolution naming the holders; explicitly
  bound devices are never moved. Launches in one workspace take turns
  allocating, and a launch waiting for its turn names the launch it waits on
  and ends on Ctrl+C. Launch machines need `ss` (iproute2) on `PATH`.
- `serve start` and `recipe run` accept `--wait-for-devices`: a launch whose
  assigned devices are occupied waits for them to free instead of failing,
  showing the occupants while it waits and recording the wait in
  `device_wait`. It is not a queue; runs waiting on the same devices can start
  together.
- `serve start`, `recipe run`, and `bench` accept `--detach` ([[ADR-0066]]):
  the command runs as a web-console job that outlives the invoking session,
  and the invocation returns once the command has created its first record,
  printing the job and record identities. `inferlab job interrupt <job>` interrupts such a job as a
  terminal Ctrl+C would. Each job directory now also names the first record
  its command created, and the web console's job detail links to it.
- `recipe stop <record>` stops a recipe from any shell or host sharing the
  workspace, and `serve stop` now also stops a server that is still starting.
  While the run's controlling process lives, the command names it (host, PID,
  command), asks it to stop, and waits for it to finalize the record as Ctrl+C
  would; when the controller is gone, the command stops the run's server and
  finalizes the record as stopped by the operator (`operator_stop`). `--force`
  proceeds past a controller lock whose host has died.
- Git-ignored `.inferlab/workspace.local.d/*.toml` fragments hold
  experiment-only models, servers, Evals, Benches, workload suites, and
  recipes without dirtying the workspace or blocking `image build`. They only
  add to the committed workspace, compose into `serve start`, `recipe run`,
  and `bench`, need no copy on remote launch machines, and each record names
  the local files that composed with their digests. The web console's launch
  forms offer committed definitions only; launch local ones from the CLI.

### Changed

- Server records move to schema version 14, which records the ownership
  marker in each runtime handle, the marked-process sweep in each cleanup,
  the unavailable pool ports and devices observed during resolution, the
  device wait, operator stops, and the local definition files that composed.
  Recipe records move to schema version 5 and workload records to 24 for the
  local definition files and operator stops.
  Stop servers and recipes started by an earlier InferLab before upgrading:
  their records use an earlier schema, which this release neither reads nor
  counts as holding ports or devices.

### Fixed

- Interrupting or stopping a server under managed Nsight Systems collection
  no longer leaves the server running. `nsys launch` starts the server in a
  new session, outside the process group InferLab stopped, so a server that
  did not exit within the termination grace — for example one still starting
  up — kept its GPUs while the record claimed verified cleanup and freed
  devices. Every server process now carries an `INFERLAB_SERVER_PROCESS`
  ownership marker that its descendants inherit, and cleanup terminates every
  marked process on the launch machine and verifies none remains
  ([[ADR-0064]]).
- Nsight Systems agent cleanup over SSH no longer matches its own discovery
  shell, which recorded a failed termination for a process that was never an
  agent.
- The TUI and web console show how long a starting server, including one
  waiting for its devices, has been under way instead of no duration.

## [0.21.1] - 2026-10-07

### Added

- Request and session sources accept `output_stop`. The default, `"length"`,
  keeps today's behavior: every response runs to its exact output-token limit
  with end of sequence ignored. `"eos"` makes the limit a cap so the model
  stops at its natural end of sequence, as SPEED-Bench's methodology expects.
  Existing definitions produce the same requests and populations as before.

### Changed

- SPEED-Bench acceptance comes from AIPerf's per-request records, run summary,
  or server metrics, in that order, and the record names the source of each
  value; the per-case SPEED-Bench report CSV artifacts are gone.

### Fixed

- SPEED-Bench runs again: InferLab 0.21.0's AIPerf build rejected the dataset
  format InferLab handed it, so every SPEED-Bench case failed at startup.
- SPEED-Bench Benches measure real prompts in every category. InferLab used to
  freeze the published rows unchanged, and many are redistribution
  placeholders: 9 of the 11 qualitative categories measured acceptance partly
  or entirely on placeholder text, so earlier SPEED-Bench results in those
  categories are not valid. AIPerf now resolves the rows from their source
  datasets and InferLab holds them to a pinned digest. Resolution needs a
  Hugging Face account that has accepted the terms of the gated `cais/hle`
  dataset.

## [0.21.0] - 2026-10-06

### Changed

- **Breaking:** an AgentX Bench that omits `duration_seconds` now profiles for
  3600 seconds, the InferenceX submission default, instead of 1800 seconds;
  the 900-second minimum is unchanged. Raise `timeout_seconds` for such
  Benches to fit the longer window.
- AgentX replay runs AIPerf's `agentx` scenario, the preset current InferenceX
  submissions use, with every preset value declared by the release profile: an
  AgentX Bench that omits `seed` now uses seed 42, metric time slices apply to
  every case, and the replay uses the preset's TCP user timeout, stats
  interval, and realtime metrics. The catalog names the InferenceX revision
  that runs the preset.
- The measurement toolchain moves to an AIPerf `0.13.0+inferlab.3`
  integration build ([[ADR-0061]]): upstream AIPerf main, which carries the
  reviewed AgentX port including a fix for a subagent join that held its
  parent's lane at phase handoff, plus the export teardown fix upstream has not
  merged (ai-dynamo/aiperf#1468) and the SemiAnalysis `agentx` scenario preset.
  Reinstall the toolchain after upgrading InferLab.
- Benches no longer pin AIPerf to one worker process and one record
  processor: AIPerf chooses both, as in InferenceX runs (for example eight
  workers at concurrency 8), and each request's `worker_id` in the per-request
  records shows the effective fan-out.

### Fixed

- An AgentX case that AIPerf aborts during warmup now says so in its error and
  names the failed root-stream warmup request's trace, turn, and cause. Any
  failed root-stream warmup request, including a single cache-pressure
  request, aborts the case, as it does in InferenceX runs.

## [0.20.0] - 2026-10-06

### Added

- `inferlab run` provides an InferLab context the command may read:
  `INFERLAB_CONTEXT` and `INFERLAB_WORKSPACE_ROOT` always, a running server's
  base URL and served model with `--serve`, and a model binding's local
  locator with `--model`. With `--record` it keeps a `run` record of argv,
  stack and lock identity, workspace snapshot, the provided context, logs,
  exit status, and timing, so workloads InferLab does not model — agentic
  evaluation harnesses, model quantization — are recorded beside serving and
  measurement. A nested run records its parent; an interrupt terminates the
  command's process tree and finalizes the record as `interrupted`.

### Changed

- An InferLab-built image now lowers through the workspace adapter packages
  mounted into it, as an external image already did, instead of the
  integration packages baked into it: an image supplies the engine, so images
  built for an earlier adapter protocol launch under a later InferLab without
  a rebuild. The workspace `adapter` environment is now required for built
  images too.

### Fixed

- An external image lowering vLLM, TokenSpeed, or Specialized Engine no longer
  fails with a missing module: the adapter mount now carries every InferLab
  package the integration requires, such as `inferlab-gateway-dynamo` or
  `inferlab-gateway-smg`, not only the adapter SDK and the integration.
- A prefix-cache reset is retried only when the backend reports the opposite
  boolean of a boolean success predicate (vLLM's `success: false`); an empty
  or unparseable body, a missing value, or Dynamo's `status: error` now fails
  the case at once instead of retrying until the case timeout. Retries now
  spend the whole case budget. Direct vLLM cold and primed starts need vLLM
  0.26.0 or later, whose reset body reports the outcome.
- SGLang rejects a prefill or decode replica spanning machines and a
  multi-node replica with attention data parallelism before launch: neither
  could be placed correctly. It ships in `inferlab-integration-sglang`
  `0.12.1`.
- A Dynamo server no longer empties the discovery data directory of another
  live server on the same Gateway machine; launch refuses while the
  directory's recorded owner runs.
- A hardware probe failure on one machine no longer hides occupied devices
  found on the others.
- The console again shows the preparation attempt of dataset Bench records
  written before the current workload record schema.
- The backend support matrix lowers Dynamo cold and primed cache starts to
  Limited with Dynamo prefix-cache reset, and the website simulator offers
  only matrix-backed shapes: no direct topology for Specialized Engine, and
  SGLang prefill/decode status and KV transfer taken from the pairing table.

## [0.19.0] - 2026-10-05

### Added

- A server launch refuses assigned devices that other processes occupy: the
  launch hardware probe reads each assigned device's compute applications and
  fails before any serving process spawns, naming every occupied machine and
  each application's device, process ID, process name, and memory.
- A prefix-cache reset the backend declines — a 2xx answer whose body fails
  the reset action's success predicate, as vLLM answers while KV blocks are
  still held — is retried after a growing delay (only the declined targets of
  a per-target reset; the whole action of a public reset) until it succeeds,
  another failure occurs, or the case budget expires.
  Workload record schema 22 keeps every reset attempt.

### Changed

- **Breaking:** the adapter protocol hard-cuts to version 13
  ([[RFC-0006:C-INTEGRATIONS]]): an HTTP action success predicate may expect a
  JSON boolean, matched with its JSON type, and version 12 payloads are
  rejected. Workspaces bump their adapter pins and relock. InferLab-built
  images run the integration packages baked into them, so images built before
  0.19.0 must be rebuilt to launch with it. It ships in `inferlab-adapter-sdk`
  `0.13.0`; every framework integration moves to it: `inferlab-integration-vllm`,
  `inferlab-integration-sglang`, and `inferlab-integration-tensorrt-llm`
  `0.12.0`, `inferlab-integration-tokenspeed` and
  `inferlab-integration-specialized-engine` `0.13.0`, `inferlab-gateway-smg`
  `0.3.0`, and `inferlab-gateway-dynamo` `0.2.0`.
- The backend support matrix lowers Dynamo prefix-cache reset to Limited:
  `ai-dynamo` 1.5.0 reports success even when vLLM declined the reset
  (reported upstream as ai-dynamo/dynamo#15688).

### Fixed

- vLLM prefix-cache resets are judged by the response body: the direct vLLM
  reset and the built-in vLLM P/D Router counted HTTP 200 as success although
  vLLM answers `success: false` while KV blocks are still held. The P/D Router
  now answers 200 with `success: false` when every failed engine declined and
  206 for any other failure.
- vLLM Mooncake prefill/decode leaves the sender-worker count at vLLM's default
  unless `mooncake_num_workers` is set. The integration had replaced it with
  1, which serialized prefill-side KV transfers and stalled high-concurrency
  cases until transfers timed out.

## [0.18.2] - 2026-10-05

### Added

- One SGLang model-serving replica can span machines through explicit rank
  placement: every rank runs one SGLang node with its node count, node rank,
  and the rank-zero distributed-init address, and an incomplete rank set fails
  resolution. It ships in `inferlab-integration-sglang` `0.11.1`.
- The website opens on an interactive control-plane simulator: choosing a
  framework, serving topology, and frontend backend shows the process
  topology, workspace declaration, and an illustrative lifecycle, offering
  only what the backend support matrix reports with its status label. The
  documentation pages share the new header, page titles, sidebar, tables, and
  code presentation in both themes.

## [0.18.1] - 2026-10-05

### Fixed

- A server with a remote machine that declares `numa_nodes` starts again: the
  remote environment checks ran `numactl` in place of Pixi, because they took
  the executable from the NUMA-wrapped launch command. They now run the Pixi
  and workspace checkout that the remote preflight verified on that machine.

## [0.18.0] - 2026-10-05

### Added

- A Gateway backend may require a discovery service ([[ADR-0060]]): InferLab
  derives one zero-device `discovery` process on the Gateway's machine,
  starts it from an emptied data directory, waits for its readiness before any
  model rank spawns — within the same readiness budget — and stops it last.
- Registry-membership readiness: a Gateway can be reported ready only when
  its registry lists every rank-zero model-serving process under its role at
  the address InferLab allocated, and optionally when its model list names the
  served model. An unready attempt records the missing targets and the
  unexpected entries.
- Prefix-cache reset can be declared per target: every model-serving role
  declares a reset on its replicas' entry endpoints, InferLab attempts it on
  every replica even after a failure, and a cold or primed Bench succeeds
  only when every attempt does. Each attempt is recorded.
- Prefix-cache reset and capture-window actions may declare a JSON success
  predicate, so a 2xx response that reports failure in its body fails the
  action; the predicate and the observed value are recorded.
- vLLM can be served through Dynamo ([[RFC-0003:C-DYNAMO]]):
  `gateway_backend = "dynamo"` on a routed `single` server, or the
  `(dynamo, dynamo)` pair on a `prefill_decode` server over NIXL. InferLab
  starts one etcd discovery process per server, renders the Dynamo frontend
  and one `dynamo.vllm` worker per replica, waits until the frontend registry
  lists every worker at its allocated address, resets the prefix cache on
  every worker, and controls profiling windows on each worker; its P/D
  Router records a new `tcp` target endpoint scheme. The new
  `inferlab-gateway-dynamo` `0.1.0` package carries the Dynamo lowering; the
  workspace environment provides `ai-dynamo` and `etcd`. Routed single and
  1P1D on one and two machines are qualified with `ai-dynamo` 1.5.0.

### Changed

- **Breaking:** the adapter protocol hard-cuts to version 12
  ([[RFC-0006:C-INTEGRATIONS]]); version 11 payloads are rejected. Workspaces
  move to Adapter SDK `0.12.0` and the matching integrations — vLLM, SGLang,
  and TensorRT-LLM `0.11.0`, TokenSpeed and Specialized Engine `0.12.0`, on
  `inferlab-gateway-smg` `0.2.0`, with vLLM on `inferlab-gateway-dynamo`
  `0.1.0` — and relock.
- **Breaking:** server record schema version 13 and workload record schema
  version 21 ([[RFC-0005:C-EVIDENCE]]); this binary does not manage servers
  started by an earlier release.

### Fixed

- vLLM engine trace no longer blocks the engine after the trace window
  closes: the integration disables vLLM's `profiler_out` summary table, which
  vLLM computed inside the engine for minutes on every window close, stalling
  requests of any following case. The per-rank trace artifacts are unchanged.
  It ships in `inferlab-integration-vllm` `0.11.0` with the protocol 12
  integrations.

## [0.17.1] - 2026-10-04

### Fixed

- Image package builds map Rust paths too: the path maps reach rustc as
  `--remap-path-prefix` options through the rustflags variable Cargo already
  honors, keeping a package's configured `build.rustflags`, and the effective
  Cargo home maps to `/opt/inferlab-cargo` for every compiler and is verified
  absent, so packages with Rust extensions (such as SGLang's) no longer fail
  path-neutrality verification on their source, `OUT_DIR`, and Cargo
  registry paths ([[ADR-0057]]). Cached wheels rebuild once. A build backend
  that sets `RUSTFLAGS` itself replaces the maps and fails verification until
  it extends the rustflags source already in effect.

## [0.17.0] - 2026-10-03

### Added

- An lm-eval definition may key its pass threshold by workspace model with
  `model_thresholds`, so one Eval gates several models at different expected
  scores without copying it per model ([[ADR-0059]]). The entry for the
  server's model is the effective threshold, `threshold` stays the default, an
  unknown model key fails loading, and the plan names the model whose entry
  selected the threshold.

### Changed

- Images built with locally built packages carry no builder paths
  ([[ADR-0057]]): package builds map source, Pixi environment, and workspace
  paths to fixed `/opt/inferlab-*` paths, library search paths are rewritten
  to the image environment, and every package, including its device code and
  compressed debug sections, is verified before it is cached or assembled. A
  package that still embeds a workspace, environment, home, or build-tree path
  fails the build naming the member.
- **Breaking:** `inferlab toolchain install` also installs an image-packaging
  runtime, and an image build that selects packages requires it, dry-run
  included; rerun `inferlab toolchain install` after upgrading.
- Image assembly installs built wheels from a build-time mount instead of
  copying them into a layer, so images no longer carry each wheel twice.
- **Breaking:** the SMG frontend is lowered by one shared package,
  `inferlab-gateway-smg`, for both integrations that run it ([[ADR-0058]]).
  TokenSpeed prefill/decode now selects the backend pair `(smg, smg)`: a workspace that still names
  `tokenspeed-smg` for its Gateway or P/D Router fails resolution with an
  instruction to select `smg`. Both integrations launch `smg launch` and record
  the implementation `smg` with the installed `tokenspeed-smg` distribution
  version.
- The Specialized Engine contract is specified as RFC-0003
  `C-SPECIALIZED-ENGINE`: the Engine serves the published
  `tokenspeed.grpc.scheduler.TokenSpeedScheduler` service with a stated
  required RPC subset, and evidence records that service name as the worker
  protocol instead of the former `tokenspeed_scheduler_v1` label.

## [0.16.0] - 2026-10-03

### Added

- `inferlab web` serves a browser console over registered workspaces
  ([[RFC-0012]], [[ADR-0056]]); see the [web console guide](docs/web.md):
  - It listens on loopback by default and prints one URL carrying an access
    token generated at each start; the token becomes an HttpOnly cookie.
  - Workspaces are registered when the console starts in one, whose views the
    printed URL then opens, or from the page's directory browser, and persist
    per user across restarts.
  - Each workspace shows the TUI's Overview, Operations, Records, and
    Workspace views, refreshes in the background, and updates open pages live.
  - **Compare** charts one metric across Bench records from any registered
    workspaces, one series per record placed by recorded load, with a table of
    the same values.
  - **Jobs** launches `serve start`, `serve stop`, `recipe run`, `bench`, and
    `scratchpad note` from typed forms. The first three preview their
    `--dry-run` before launch. Jobs run detached under
    `.inferlab/runtime/jobs/`, survive a console restart, and can be
    interrupted like Ctrl+C after an identity check.
  - Browser notifications for ended jobs and dead server processes stay off
    until enabled in the browser.
  - Console failures, including a job supervisor that cannot start or record
    its job, report `E9002`.

### Changed

- `inferlab tui` has a redesigned console ([[ADR-0055]]):
  - It picks a dark or light palette from the terminal's reported background,
    falling back to `COLORFGBG` and then dark.
  - Wide terminals get a sidebar with the workspace, views and their counts,
    a status filter, and the refresh indicator.
  - List rows are one line: glyph, kind, name, lifecycle, authority, and age.
  - Overview orders ATTENTION, NOW (with operation progress and an activity
    spinner), and RECENT grouped by day.
  - Records is a day-grouped timeline whose recipes expand (`→`/`←`) into
    selectable child records.
  - A detail opens with status and authority pills, and a workload record
    tabulates its case metrics with a trend across cases.
  - `f` cycles the Overview and Records status filter.
  - `t` switches between the dark and light palettes for the session, for a
    terminal whose background was not detected. Text on keycaps, chips, pills,
    and the selection bar keeps a color chosen for its fill, so it stays
    readable in either palette.
  - Detail labels no longer run into their values, wrapped values keep their
    column, values no longer show JSON quoting, and ages past two days read
    in days.

### Fixed

- Case loads recorded by requests of an earlier request protocol are read
  again, so the TUI labels and orders those sweeps by load instead of by case
  identifier.

## [0.15.5] - 2026-10-02

### Added

- A machine binding may declare `numa_nodes` ([[ADR-0053]]). Every server
  process InferLab launches on that machine then runs bound to those NUMA
  nodes' CPUs and memory: host processes under `numactl`, containerized
  processes through the container runtime's cpuset. This keeps managed
  measurements on a shared multi-socket host away from other sessions' load.
  A missing `numactl` for a host launch, or a node the machine does not have,
  has no CPUs for, or does not report, fails resolution naming the machine.

- The public website publishes a plain-text Markdown alternate of every
  documentation page at its route with a `.md` suffix, plus `llms.txt` and
  `llms-full.txt`, so agents can read the documentation without HTML
  ([[ADR-0054]]).

### Changed

- The backend support matrix now lives beside the agent skill at
  `plugins/inferlab/skills/inferlab/references/backend-support.md`, so an
  installed plugin carries it and agents read it locally at the installed
  version ([[ADR-0054]]). Its version correspondence table now covers the
  0.15 line.
- The operator documentation and the agent skill were brought up to date with
  the current product: stale statements corrected, behavior added since the
  0.12 line documented at one owning page, duplicated explanations replaced
  by links, and broken links in installed plugins fixed.

### Fixed

- An AgentX Bench with `timeout_seconds = 0` is now rejected at workspace
  load like every other Bench; the AgentX branch previously skipped the
  positive-budget check.
- `workspace show`, dry-run, and records now show `server_chat` as the
  effective prompt of an image-decorated random source whose `prompt` is
  omitted; they previously showed the parse-time `flat` default, which
  execution never used.
- Server cleanup no longer fails because another session uses the same
  device. The post-cleanup device probe now counts only memory held by
  processes that no longer exist on the launch machine; memory held by live
  processes outside the stopped server is not its residual, including
  another user's process hidden from the probe's process table. Memory the
  device does not attribute to an identified process records
  `probe_unavailable` for that device instead ([[RFC-0005:C-EVIDENCE]]).
  Server record schema 12 is unchanged, so a `freed` outcome in a record
  written by 0.15.3 or 0.15.4 means the device held no compute memory at all,
  while from 0.15.5 it means no memory of a process that no longer exists.
- `inferlab --help`, the README, and the agent skill now give one first-run
  order, and the README writes local bindings before its first resolving
  command. `bench --help` now names `server_chat` as the omitted prompt of an
  image-decorated random source, and the README no longer says a failed
  `serve start` prints a record.
- `agent install --from-checkout` now rejects a plugin package missing any
  file the skill links, directly or through the references it links.

## [0.15.4] - 2026-09-28

### Added

- An external image may declare `entrypoint = "image"` ([[ADR-0052]]). Its
  serving processes and `inferlab run` commands then keep the image's own
  entrypoint and receive the rendered command as its arguments, so an image
  whose entrypoint prepares its runtime (for example its NCCL build and CUDA
  toolkit) runs as its publisher documents. The default, `replace`, keeps the
  explicit override.

### Fixed

- Variables set for a containerized server process, such as `extra_env`,
  reach the container verbatim. A declared `PATH` on a remote launch
  previously reached the container as the launch machine's own `PATH`.
- Those variables no longer apply to the host-side container client. A
  container-only `LD_PRELOAD`, for example, previously made the client fail
  to start.

## [0.15.3] - 2026-09-28

### Fixed

- Server stop and startup rollback no longer fail cleanup because a device
  still shows compute memory right after its processes exit. The driver
  releases a killed process's device memory after the process is gone, so
  InferLab now re-probes the devices that still hold memory for up to 30
  seconds and fails the cleanup only if memory is still held then. The
  error names the device, its machine, and the settle window
  ([[RFC-0005:C-EVIDENCE]]).
- Each post-cleanup device probe now runs within that settle window, locally
  and over SSH, so a wedged driver or unreachable host can no longer hang
  `serve stop`; a probe that cannot answer records the device as
  probe-unavailable, while a device that already showed held memory stays
  held ([[RFC-0009:C-CLEANUP-GRACE]]).
- Remote Nsight Systems agent cleanup now sends SIGKILL when a liveness check
  fails during the TERM grace, instead of ending unverified without a kill.
- A prefix-cache reset, flush, or conditioning request through the
  control-plane proxy is no longer cut off after a fixed 60 seconds per
  target; the measurement case's remaining budget bounds it, as
  [[RFC-0009:C-MEASUREMENT-CASE-BUDGETS]] requires, and a caller that gives
  up cancels the proxy's in-flight target work.

### Changed

- Server record schema version 12 ([[RFC-0005:C-EVIDENCE]]):
  - cleanup evidence for probed devices records
    `device_residual_settle_window_ms`, the settle window that decided the
    residual outcome;
  - process readiness plans no longer carry `timeout_seconds` and
    `attempt_timeout_seconds`. They were copies of the server's
    `readiness_timeout_seconds` and `readiness_attempt_timeout_seconds`,
    and the per-process budget copy was never the one enforced.
    Readiness reads the server values.

  Earlier server records are rejected by the version gate, as with previous
  schema bumps.

## [0.15.2] - 2026-09-27

### Added

- Image packages build at the projects the stack's Pixi environment installs
  from inside each selected source path ([[RFC-0007:C-IMAGE-BUILD]],
  [[ADR-0051]]), not at the source path's root. A git submodule whose Python
  project lives in a subdirectory, such as SGLang's `python/`, is selected by
  its root path and assembles without a repository-root build shim. The
  source identity stays that of the selected path, and dry-run reports the
  derived build directories.

### Changed

- An image package path inside which the stack's Pixi environment installs
  no project from source now fails image resolution, before a record exists.
  Previously InferLab built a wheel at the path root and let it replace the
  identically named locked release. Install the package from that path, or
  remove it from the image's `packages`.
- A locked registry package without a hash now fails image resolution,
  before a record or any package build, with an error that names the
  package. Previously InferLab treated it as a local source project and
  failed at assembly while reading its URL as a workspace path.

### Fixed

- Image package builds copy nested stack source paths (for example
  `flashinfer` and `flashinfer/flashinfer-cubin`) once. Previously the second
  copy landed inside the first, so the enclosing project's build directory,
  and possibly its wheel, carried a duplicate of its own tree.

## [0.15.1] - 2026-09-26

### Added

- The Specialized Engine integration's serve settings accept `extra_args` and
  `extra_env` escape-hatch entries ([[ADR-0048]]) carrying engine
  implementation-specific worker command-line and environment knobs. Entries
  naming InferLab-owned options are rejected while planning, tokens after a
  bare `--` sentinel pass through verbatim as a deliberate override, and the
  exact effective contents are returned in effective settings and recorded
  with the rendered command. Published as
  `inferlab-integration-specialized-engine==0.10.1`; the adapter protocol and
  the other integrations are unchanged. Workspaces selecting the Specialized
  Engine integration update the pin and relock.

### Changed

- The release-owned measurement toolchain moves to lm-eval `0.4.13` and to
  an AIPerf `0.13.0+inferlab.1` integration build ([[ADR-0050]]): official
  AIPerf `0.13.0` plus two upstream pull requests that are not yet released,
  a teardown fix (ai-dynamo/aiperf#1468) and the AgentX harness port
  (ai-dynamo/aiperf#1413). The build is pinned by commit and installed from
  GitHub, so `inferlab toolchain install` needs network access to
  `github.com/lucifer1004/aiperf`. Reinstall the toolchain after upgrading
  InferLab.

### Fixed

- SemiAnalysis AgentX Bench cases run again
  ([[RFC-0004:C-BENCH-AGENTIC-TRACE-REPLAY]]). Since 0.13.2 the `inferencex`
  profile lowered a per-lane warmup budget and a per-trace idle-gap cap that
  the pinned official AIPerf rejected, so every AgentX case exited before its
  first request. The profile parameters are unchanged; the pinned AIPerf now
  accepts them, and the catalog binds the InferenceX revision that currently
  declares them.
- Bench cases whose result export outlasts AIPerf's heartbeat window no
  longer fail after a complete run. AIPerf `0.13.0` reaped its own stopped
  services during export and exited non-zero.
- Captured Bench cases keep every optional AIPerf timing-strategy hook: the
  profile-capture barrier forwarded only a fixed set of strategy members, so
  captured AgentX runs skipped AIPerf's cache-pressure warmup handoff and
  started profiling from the pre-warmup trajectories.

## [0.15.0] - 2026-09-08

### Added

- `openai-smoke` Eval definitions accept a `vision` flag
  ([[RFC-0004:C-MEASUREMENTS]]): a vision smoke routes to chat completions
  with one user message carrying the effective prompt as a text part plus the
  release-owned fixed 96×64 PNG test image as an `image_url` data-URI part,
  and judges success with the completions failure conditions with the first
  choice's `message.content` string in place of `text`.
- Random Bench request sources accept an `images` decoration
  ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]): fixed pixel `width`/`height`, a
  per-request `count` resolving to one when omitted, and an optional
  workspace-relative image directory `source` with an expected enumeration
  digest binding and a closed sampling vocabulary (`random-with-replacement`,
  `shuffle-cycle` when omitted, `sequential-cycle`). Images attach at
  measurement-run time on the chat-completions route through the pinned
  measurement runtime's native image options; frozen populations stay
  text-only and the image selection sequence is determined by the Bench
  seed. Declaring images together with an explicit `flat` or `rendered_chat`
  prompt authority is rejected naming the authority, and an omitted `prompt`
  resolves to `server_chat` ([[RFC-0004:C-BENCH-PROMPT-AUTHORITY]]); the
  other request-source kinds reject an `images` member naming the kind.
  Invocation overrides cannot change the image source identity (path,
  expected digest, sampling) while dimensions and count remain ordinary
  override targets. The Bench record preserves the request-time decoration
  policy and the directory's observed enumeration digest (workload record
  schema 20) ([[RFC-0005:C-BENCH-REQUEST-SOURCE-EVIDENCE]]).

### Changed

- The adapter protocol hard-cuts to version 11 ([[RFC-0006:C-INTEGRATIONS]]),
  which carries the `openai-smoke` vision selection and the random
  request-source image decoration. Protocol version 10 payloads are rejected
  rather than partially interpreted; workspace adapter pins must move to
  Adapter SDK 0.11.0 and framework integration 0.10.0 releases carrying
  protocol 11.

## [0.14.2] - 2026-09-06

### Added

- Cleanup evidence now verifies that a stopped server's assigned devices are
  actually freed: after process cleanup terminates, each assigned device is
  probed on its machine for residual compute memory, and a device still
  holding bytes marks that cleanup unverified naming the machine, device,
  and residual bytes; an unavailable probe is recorded without failing
  verification. The per-device outcome is preserved in the serve record
  (server record schema 11) ([[RFC-0005:C-EVIDENCE]]).

### Fixed

- An engine that died on its own no longer strands its worker group on the
  devices: cleanup identified the process group by leader pid plus start
  ticks, so a missing leader made ownership unverifiable and no signal was
  ever sent. A cohort check — every live member's start time at or after the
  recorded leader's — now restores ownership confidence, and a consistent
  cohort receives the ordinary TERM-then-KILL group termination on the local
  and SSH paths alike; a member predating the leader keeps the refusal and
  names the offending pid ([[RFC-0003:C-RUNTIME-WORKFLOWS]]).

## [0.14.0] - 2026-09-05

### Added

- The error taxonomy registers E4004 for measurement data-asset acquisition
  and preparation failures; those conditions previously surfaced E4002, which
  the registry reserves for server lifecycle, proxy, and profiling failures
  ([[RFC-0001:C-ERROR-CODES]]). It also registers E3002 for network
  resolution failures (probe launch, exit, unusable evidence, or no common
  routable interface); those previously surfaced E1004, which the registry
  reserves for invalid configuration.
- Server definitions accept an `auxiliary_models` declaration for additional
  weight artifacts consumed by the same launch, keyed by a governed artifact
  kind vocabulary that opens with `draft-model` — the separate weights an
  operator's framework speculative-decoding configuration drafts with
  ([[RFC-0003:C-SERVE-AUXILIARY-MODELS]]). The declaration references an
  ordinary workspace model, resolves through the same machine-local
  `model_weights` bindings (including per-machine locators), and is the
  single authority for the artifact: the vLLM, SGLang, and TensorRT-LLM
  integrations splice the machine-resolved locator into the operator's
  speculative configuration, failing planning with a typed error when that
  configuration already names the draft weights or offers no splice target,
  while TokenSpeed and Specialized Engine reject the declaration. The
  resolved locators are preserved per model-rank allocation in dry-run
  evidence and the serve record (server record schema 9).

### Changed

- The adapter protocol hard-cuts to version 10 ([[RFC-0006:C-INTEGRATIONS]]),
  which carries the auxiliary model declaration in `plan_serve` and
  `render_serve` requests, the resolved locators on model-rank allocations,
  and the control-plane-owned state-directory spelling for resolving
  operator-relative paths. Protocol version 9 payloads are rejected rather
  than partially interpreted; workspace adapter pins must move to adapter SDK
  `0.10.0` and version `0.9.0` of the framework integrations.
- The (unreleased) adapter protocol v10 endpoint declaration no longer
  carries route path values: the control plane owns the pinned
  `/v1/completions` and `/v1/chat/completions` paths and preserves them in
  resolved endpoint evidence, dry-run output, and measurement-client inputs,
  while `plan_serve` responses declare only endpoint capabilities
  ([[RFC-0006:C-OPENAI-ENDPOINT-CONTRACT]]).
- The (unreleased) eval measurement-client request now carries the
  control-plane-resolved `base_seed` alongside the declared `seed`: the
  fallback evaluation seed is resolved once by the control plane and consumed
  by the runner, so an omitted definition seed can no longer drift between
  load-time acceptance and runtime behavior ([[RFC-0004:C-LM-EVAL]]).
- The Specialized Engine integration's `default_max_output_tokens` and
  `max_num_batched_tokens` settings are now optional and render only when
  declared: omission leaves the Engine's own defaults in force instead of
  InferLab restating the released values, so the effective start command
  changes for workspaces that omit them.
- A `single` topology server whose effective serve replica count is not
  exactly one is rejected at resolution before any launch; the missing
  replica cardinality validation let a second replica launch unreachable
  while consuming devices. Cross-machine serving is unaffected: one replica
  spans machines through explicit rank placement ([[RFC-0003]]).
- Measurement model-locator selection follows one controller-usable
  precedence for recipe and manual Bench paths — a controller-local rank's
  machine-resolved locator, then the binding's shared fallback — and a
  measurement-bearing workflow whose placement offers neither fails at
  resolution naming the server and binding, instead of failing at tokenizer
  load time. The shared fallback locator is now preserved in the serve record
  (server record schema 10).

### Fixed

- Hand-written public guides no longer restate versioned facts: stale
  protocol-version and package-candidate claims in the Specialized Engine
  guides are corrected, and the backend support matrix names integration
  packages without repeating the versions its correspondence table owns
  ([[ADR-0045]]).
- Bundled skill references and operator guides no longer restate code-owned
  defaults and release-profile scalars (the OpenAI smoke values, eval trials
  and fallback seed, profiler mechanism, capture-finalization deadlines, the
  TUI refresh interval, and the AgentX profile timings and corpus sizes);
  they describe declaration shapes and omission semantics and point at
  dry-run and `inferlab workspace show --json` for effective values.
- Every distributed artifact now carries the unified InferLab-contributors
  copyright notice, and the packaging guard requires a byte-identical LICENSE
  in every crate and Python package, failing loudly on absence.
- Bench measurement-client results are written atomically (temporary file
  plus replace), matching the Eval runner's durability, and the measurement
  client-result schema version and the Hugging Face cache-store purpose
  vocabulary each have a single owner shared by both runners
  ([[RFC-0004:C-MEASUREMENT-DATA-ASSETS]]).
- Error-code misclassifications are corrected: scratchpad journal failures
  surface E6001 (previously E5001), semantic `--set` server override
  rejections surface E1005 naming the offending value (previously E1004),
  device-dominated multi-candidate placement failures surface E3001, and
  semantically invalid adapter responses surface E2001 — all matching the
  registered meanings in [[RFC-0001:C-ERROR-CODES]].
- Load and selection validation closes silent paths: non-finite floats in
  server settings (including via `--set`), duplicate bench concurrency or
  request-rate coordinates, non-canonical placement role-pool names, and
  uppercase external-image digest pins are rejected with the offender named,
  and recipe measurement overrides correctly address definition ids
  containing dots.

## [0.13.3] - 2026-09-03

### Added

- `inferlab run` local execution now projects the workspace default
  placement's device set as `CUDA_VISIBLE_DEVICES` when every machine the
  placement references launches locally, so ad-hoc GPU work (kernel
  benchmarks and similar probes) lands on the workspace's own devices
  ([[RFC-0002:C-ADHOC-EXECUTION]]). An explicit `CUDA_VISIBLE_DEVICES` in the
  operator environment wins; a remote or device-less default placement
  projects nothing, and broken local bindings that would silently disable
  the projection now raise a warning.

### Changed

- The bundled agent skill no longer restates product, protocol, or package
  versions; agent-facing documentation points at the authority surfaces
  (`inferlab --version`, the backend support matrix correspondence table,
  and this changelog) for current values ([[ADR-0045]]).

## [0.13.2] - 2026-08-30

### Added

- Server definitions and cases accept a `synthetic_acceptance` declaration —
  an explicit `acceptance_length`, or a digest-pinned workspace-relative
  golden acceptance-length `curve` keyed by model key and thinking mode
  ([[RFC-0003:C-SERVE-SYNTHETIC-ACCEPTANCE]]). InferLab overlays the resolved
  length onto the operator's own framework speculative configuration without
  modeling the speculative method, draft model, or draft count: the vLLM,
  SGLang, and TensorRT-LLM integrations resolve golden curves against the
  draft count in the operator's configuration and inject their framework
  spellings (including the TensorRT-LLM off-by-one adjustment), failing
  planning with a typed error when no speculative configuration exists to
  overlay, while TokenSpeed and Specialized Engine reject the declaration.
  The resolved length and curve provenance are preserved in dry-run and serve
  record evidence, and an Eval bound to a synthetic-acceptance server fails at
  measurement planning because synthetic acceptance bypasses real draft-model
  verification.
- `inferlab --version` now states the adapter protocol version the control
  plane speaks, and the backend support matrix documents the correspondence
  between the product line, the adapter protocol version, and the adapter SDK
  and framework integration package versions ([[RFC-0006:C-INTEGRATIONS]]).

### Changed

- The adapter protocol hard-cuts to version 9 ([[RFC-0006:C-INTEGRATIONS]]),
  which carries the synthetic acceptance declaration in `plan_serve` and
  `render_serve` requests and returns the effective acceptance length in the
  plan response. Protocol version 8 payloads are rejected rather
  than partially interpreted; workspace adapter pins must move to adapter SDK
  `0.9.0` and version `0.8.0` of the framework integrations.
- The release-qualified AgentX replay profile now matches the pinned
  InferenceX upstream parameters ([[RFC-0004:C-BENCH-AGENTIC-TRACE-REPLAY]]):
  a 300-second per-trace idle-gap cap and a count-bounded cache-pressure
  warmup of ten requests per lane replace the previous duration-mode warmup,
  and cache-pressure warmup request failures are preserved as evidence rather
  than failing the case on their own — acceptance rests on the native
  submission validity and failure threshold.

### Fixed

- Serve records carrying agentic data-asset sources (every recipe-driven
  AgentX serve) decode correctly again, so `serve status`, `serve stop`, and
  recipe cleanup work on such records.

## [0.13.1] - 2026-08-23

### Fixed

- SSH subprocesses spawned by the control plane and the profiler transport no
  longer inherit the serving stack's dynamic-linker environment: when InferLab
  is invoked through a workspace Pixi activation, `LD_LIBRARY_PATH` and
  `LD_PRELOAD` are stripped at every SSH spawn boundary (launch, status, log
  sync, cleanup, and container-over-SSH), so the host SSH client cannot be
  corrupted by stack libraries. Operators who deployed a PATH wrapper to work
  around the leak can remove it.

## [0.13.0] - 2026-08-23

### Added

- The `random` serving-Bench request source accepts an optional `corpus`
  declaration — a workspace-relative `path` to an operator-supplied text
  corpus with an optional `expected_sha256` — so content-sensitive
  measurements such as speculative-decoding acceptance rates run on
  natural-language prompts instead of synthetic hash words. Each entry is cut
  as one exact token-length slice of the corpus token stream at an offset
  determined by the Bench seed and the entry's population index alone,
  preserving seed determinism and the invariant that a larger generated
  population keeps the same first entries. Declared digests are verified
  before preparation completes, a corpus shorter than the largest selected
  input target fails preparation, and `prefix_sharing` keeps its controlled
  semantics with one fixed corpus slice as the shared prefix. Independently
  drawn slices may overlap; that incidental sharing is natural reuse and is
  not measured or presented as controlled prefix geometry. Corpus slicing
  requires the default `flat` prompt kind, and invocation overrides cannot
  change the corpus `path` or `expected_sha256`.

- Serving Benches accept a `replay` request source that replays one
  workspace-local frozen population file (for example a previous record's
  `cases/request-source/artifacts/population.jsonl`) byte for byte. The
  source declares a workspace-relative `path`, an explicit `prompt` kind
  (`flat`/`rendered_chat` entries carry `text_input`, `server_chat` entries
  carry structured `messages`), an optional `expected_sha256` verified during
  preparation, and optional `prefix_sharing` whose geometry is resolved from
  the file entries. The file is the sole population authority — no selection,
  filtering, or transformation — and entry output targets stay entry-owned:
  files mixing output-one and larger outputs are rejected, and an
  insufficient population fails preparation instead of repeating entries.
  Dry-run reports the declared path, declared and observed digests, prompt
  kind, and entry count without fabricating unobserved facts, and invocation
  overrides cannot change the replay `path` or `expected_sha256`.

## [0.12.1] - 2026-08-22

### Added

- The Specialized Engine integration 0.5.0 declares the prefix-cache
  conditioning fan-out capability on its SMG Gateway frontend endpoint
  (`POST /prime_prefix_cache`), so a primed Bench against a multi-target
  SMG-fronted shape plans through the declared capability instead of being
  rejected; single-target shapes continue to condition through the ordinary
  serving flow.

### Fixed

- Gateway-fronted `cache.start = "primed"` no longer requires the frontend
  conditioning fan-out capability when the serving shape resolves to exactly
  one cache-owning target (one prefill replica with attention data-parallel
  size one): ordinary frontend routing cannot miss the sole target, so
  conditioning issues one untagged request through the ordinary serving flow
  exactly as on a direct Engine endpoint. The 0.12.0 release rejected such
  single-target shapes at planning, which broke established single-topology
  Gateway-fronted primed comparators; multi-target shapes (multiple prefill
  replicas or attention DP above one) still require the declared capability.

## [0.12.0] - 2026-08-22

### Added

- Verbatim-replaceable managed flag groups in `extra_args`: when a
  post-`--` token names a flag from a group the integration documents as
  verbatim-replaceable, the managed rendering of the whole group is
  suppressed and the verbatim block owns the spelling (store-true flags
  cannot be retracted by last-wins parsing). The SGLang integration applies
  this to its prefill-CP group (`--attention-context-parallel-size`,
  `--enable-prefill-cp`, `--cp-strategy`, and the DSA/NSA-family spellings),
  so DeepSeek-family models can be served with declarative
  `attention.context_parallel_size` plus a verbatim
  `--enable-dsa-prefill-context-parallel` while the engine derives the
  remaining CP facts.

- Gateway-fronted `cache.start = "primed"` conditioning fan-out: the built-in
  vLLM Mooncake, vLLM NIXL, and SGLang prefill/decode proxies now serve
  `POST /prime_prefix_cache`, routing one conditioning request through the
  ordinary pairing flow for every prefill replica and every attention
  data-parallel rank of that replica (rank-pinned via
  `X-Data-Parallel-Rank`; the NIXL and SGLang proxies learn each replica's
  data-parallel size from a control-plane-issued `--prefill-dp` launch
  argument, while the Mooncake proxy enumerates its discovered
  data-parallel engines). The vLLM and SGLang integrations declare the
  fan-out capability on their built-in frontend endpoint; a Gateway-fronted
  primed start whose backend does not declare it (for example the
  `vllm-router` and `sglang-router` pairs) is rejected at planning, and the
  record preserves per-(replica, rank) status, timing, and failure evidence.

- Engine-trace profiling capture over adapter protocol version 8: servers,
  cases, and invocation overrides may select `profiler.mechanism =
  "engine_trace"` (omission resolves to `managed_collection`). For local,
  non-containerized vLLM and SGLang servers the control plane assigns each
  engine-trace replica a persistent record-owned trace directory, the
  integrations render it into the framework-native profiler launch
  configuration (`--profiler-config` with the torch profiler directory for
  vLLM, `SGLANG_TORCH_PROFILER_DIR` for SGLang), and capture coverage is
  verified by the trace-storage delta over the capture: the dedicated
  per-replica trace directory must gain at least one new trace artifact per
  model-serving rank. The TensorRT-LLM, TokenSpeed, and
  Specialized Engine integrations reject the mechanism with a typed error.

- Serving integrations lower declared `attention.context_parallel_size` instead
  of rejecting it. The SGLang integration activates prefill context
  parallelism on `single` and `prefill` roles (`--enable-prefill-cp` with a
  default `zigzag` strategy, overridable through the `--` verbatim passthrough)
  and lowers `decode` roles to `--dcp-size`; the vLLM integration lowers
  `single` and `decode` roles to `--decode-context-parallel-size` and
  `prefill_decode` prefill roles to device-multiplying
  `--prefill-context-parallel-size`. Context parallelism on `single` servers
  never changes device counts; only a `prefill_decode` prefill role may grow
  its device count. Model-, hardware-, and backend-dependent applicability
  remains the framework's launch-time verdict.

### Changed

- Engine-trace capture window closing no longer draws the per-action
  `capture_control_deadline_seconds` budget. The close request is dispatched
  when the measured phase ends, and its response consumption, the artifact
  flush wait, and coverage verification consume the one global
  `capture_finalization_deadline_seconds` budget without restarting it
  (RFC-0004 0.30.1, ADR-0039). A delivery failure of the close — connection
  refusal, a dead engine process, or a prompt error status — remains
  window-closing control failure evidence adjudicated by coverage, while a
  slow or absent stop response is now neutral `flush_pending` evidence on the
  closing action record rather than a deadline failure, and the capture
  succeeds whenever coverage verifies. The flush-adjudication record renames
  `flush_confirmed` to `close_confirmed` because the control response no
  longer attests flush completion; workload record schema version is now 19.
  The undeclared finalization default follows the resolved capture mechanism
  (RFC-0003 0.14.1): 300 seconds for managed collection, 3600 seconds for
  engine trace. Managed-collection captures keep the per-action control
  budget and 300-second default unchanged.

- The built-in SGLang prefill/decode proxy now shares the common decode
  response stream used by the other paired-role proxies instead of a private
  near-copy. The stream takes an explicit client-drop policy: the SGLang
  proxy selects detach (a dropped client response leaves the prefill request
  draining to completion in the background, so the bootstrap-room-paired
  decode-side engine request is never stranded waiting for KV from a
  cancelled prefill — the previous behavior, now documented and pinned by
  tests), while the vLLM Mooncake proxy keeps the abort policy. Streaming
  behavior is unchanged for both proxies.

### Fixed

- The TokenSpeed integration now rejects a non-positive role `replica_count`
  at planning with a typed invalid-settings error naming the role, matching
  the vLLM, SGLang, and TensorRT-LLM adapters; `replica_count = 0` previously
  planned a role with zero replicas silently. Its `render_serve` also drops a
  duplicated multi-node rejection that repeated the single-topology
  allocation check.

- The built-in vLLM NIXL prefill/decode proxy now gates on backend readiness
  like its siblings: it polls every prefill and decode backend's
  `GET /v1/models` until all answer, reports `ready: false` with HTTP 503 from
  `/healthcheck` until then, and rejects `/v1/completions`,
  `/v1/chat/completions`, `/v1/models`, `/prime_prefix_cache`, and
  `/reset_prefix_cache` with 503 before readiness instead of forwarding to
  backends that are not yet serving.

- Profiler declarations can no longer silently drop: declaring
  `profiler.mechanism` or nsys escape inputs on a server whose profiling
  resolves off (no `profiling = true`, no requested capture) previously
  produced a server with no capture preparation at all. Resolution now fails
  with a typed error naming the declaration and the enable-profiling
  remediation.

- Built-in vLLM and SGLang prefill/decode frontend endpoints now declare
  backend prompt cache-read usage when both serving roles enable the
  reporting setting (`enable_prompt_tokens_details` / `enable_cache_report`).
  The built-in proxies forward engine responses verbatim, so the capability
  is real; without the declaration, primed and prefix-sharing Benches against
  a Gateway-fronted P/D pair failed planning with a remediation (enable the
  reporting setting and rebuild) that could never succeed for that topology.

- A serving Bench with `cache.start = "primed"` or declared prefix geometry
  (`prefix_sharing` / `shared_system_content`) against a server whose endpoint
  exposes no prompt cache-read capability previously ran to completion and
  then failed every request's normalization for missing backend cache-read
  usage. Planning now rejects the combination with a typed error naming the
  bench, the missing capability, and the remediation (enable the integration's
  cache-read reporting setting and rebuild the server); the runtime
  normalization and Bench client messages carry the same remediation as a
  backstop.

- A serving Bench with `cache.start = "primed"` under attention data
  parallelism previously sent one conditioning request that the frontend
  load balancer routed to a single data-parallel rank, leaving the remaining
  ranks cold. Conditioning now issues one recorded request per attention
  data-parallel rank of the public serving role, pinned through the
  `X-Data-Parallel-Rank` request header (honored by current vLLM main and
  SGLang), preserves per-rank status, token usage, and timing evidence, and
  fails the case when any rank's conditioning fails.

- The built-in vLLM Mooncake and NIXL prefill/decode proxies now serve
  `POST /reset_prefix_cache` by fanning out to every prefill and decode engine
  and reporting partial failures, so a serving Bench with a controlled cache
  start passes planning on built-in vLLM P/D pairs instead of forcing an
  uncontrolled (hot-prefix) start. The `vllm-router` pairing remains without
  reset control.

- Quality pass over the recent merge, proxy, and profiling changes. Tokens
  after a bare `--` in `extra_args` again form one verbatim passthrough block
  that an overriding layer replaces as a whole, server-common and role-level
  `extra_args` compose by the same per-flag-group merge as every other layer,
  and every declared `extra_args` array is validated at workspace load.
  Proxy cache fan-out shares one aggregation and response implementation,
  rejects an empty target set instead of recording a successful prime, and
  the control plane reconciles the returned replica/rank coverage against the
  planned shape. Engine-trace finalization only follows successful
  window-control actions and propagates trace-directory snapshot errors
  instead of exhausting the budget. Server and recipe records written before
  adapter protocol version 8 fail through the friendly schema-version gate.

- The `extra_args` passthrough sentinel no longer reaches the engine. The
  bare `--` is an InferLab-side composition marker, but the adapters
  previously spliced it into the rendered engine command, where
  argparse-based engine launchers reject it (`unrecognized arguments`) and
  the designed verbatim override never took effect. Rendered engine argv now
  carries only the post-sentinel tokens, appended after the managed tail so
  engine last-wins parsing applies the deliberate override.

- Engine-trace capture coverage is now counted against the replica's model
  device count instead of the process-rank count of the trace-directory
  snapshot. vLLM and SGLang write one trace artifact per model-serving rank
  (one per GPU) into the replica's shared trace directory, so a replica with
  `tensor_parallel_size = 2` must gain at least two new artifacts before the
  capture verifies; the previous per-process baseline verified as soon as the
  frontend's own trace landed, minutes before the worker ranks flushed theirs.
  The capture record carries the baseline as `expected_artifacts`.

### Changed

- The adapter protocol hard-cuts to version 8: `plan_serve` and
  `render_serve` carry the effective capture mechanism instead of a profiling
  flag, capture targets declare their mechanism, and engine-trace model-rank
  allocations carry the control-plane-assigned trace directory. Protocol
  version 7 input or output is rejected rather than partially interpreted;
  update workspace adapter pins and relock. Adapter SDK 0.8.0; vLLM, SGLang,
  TensorRT-LLM, and TokenSpeed integrations 0.7.0; Specialized Engine
  integration 0.4.0.

- `extra_args` now composes per flag group across the server base, the
  selected case, and invocation overrides instead of being replaced wholesale
  by each later layer. A later layer's group replaces a same-named earlier
  group in place, new groups append, unmentioned groups are inherited, and the
  `--` passthrough block is replaced as a whole. Cases are additive over the
  base; there is no removal path — dropping a base flag means restructuring
  the server definition.
- The bundled authoring guidance splits `measurement-authoring.md` into
  `eval-authoring.md` (Eval tasks, datasets, and inference requests) and
  `bench-authoring.md` (serving-Bench load, sources, sessions, metrics, and
  SLOs), and no longer cites specification documents that are not shipped
  with the plugin.

## [0.11.0] - 2026-08-19

### Added

- Serving Bench definitions accept `artifact_level = "diagnostic" | "performance"`.
  The `diagnostic` default retains the complete raw capture, including
  per-request raw records and the raw-derived AgentX evidence dimensions.
  The `performance` level trims raw capture for measurement runs where
  client-side instrumentation must not perturb the result, and records the
  trimmed dimensions as explicitly unavailable rather than fabricating them.

### Fixed

- Serving integrations no longer silently drop `extra_args` entries that name
  an InferLab-owned option (for example `--block-size`). Plan and render now
  fail with a typed `invalid_settings` error naming the offending flag and its
  remedy — use the owning typed setting, or place the flag after a `--`
  sentinel for a deliberate verbatim override — so the returned and recorded
  escape-hatch contents match the executed command. Adapter SDK 0.7.1; vLLM,
  SGLang, TensorRT-LLM, and TokenSpeed integrations 0.6.1; Specialized Engine
  0.3.1.

## [0.10.0] - 2026-08-08

### Added

- Recipe-owned and standalone measurements now prepare non-synthetic data
  assets before serving or inference begins. Release-catalog and AgentX inputs
  retain verified immutable closures, enumerable local lm-eval sources are
  rebound to read-only snapshots, and sources whose complete closure is owned
  elsewhere remain explicit opaque evidence. Dry-run reports only locally
  observable state and planned effects, while records preserve preparation,
  reuse, and reproducibility outcomes.
- Serving Bench accepts `cache = { start = "uncontrolled" | "cold" | "primed" }`.
  Native warmup drains before controlled reset, a primed case conditions the
  exact canonical shared prefix once, and profiling starts only after cache
  preparation succeeds. Prefix-sensitive cases retain per-request prompt and
  cache-read token evidence and report weighted observed reuse; direct vLLM
  and SGLang cache-start paths are qualified with their integration-owned
  reporting controls.
- Generative lm-eval definitions can select `prompt = { kind = "flat" }` or
  `prompt = { kind = "server_chat" }`, with omission resolving to `flat`.
  InferLab derives the native client and route from that authority, records it
  with every metric, and determines prompt-logprob probes from the request
  types a resolved task actually emits rather than from its definition
  language.
- The TUI now presents source-aware request, linear-session, and AgentX Bench
  definitions and records, together with domain labels, families, and units
  for every known Bench metric.
- The Specialized Engine integration exposes typed GPU-memory, workspace,
  prefix-cache GPU, and per-rank host-cache settings. Its public endpoint also
  declares explicit prompt-cache-read reporting, while vLLM and SGLang expose
  opt-in settings that enable and describe their backend reporting behavior.

### Changed

- Human progress on stderr now uses conventional timestamped, scoped log lines
  with concise item positions and elapsed durations while preserving the
  existing machine-readable stdout and operation-observation facts.
- The 0.10.0 workspace package set uses `inferlab-adapter-sdk==0.7.0`, version
  `0.6.0` of the vLLM, SGLang, TensorRT-LLM, and TokenSpeed integrations, and
  `inferlab-integration-specialized-engine==0.3.0`. Existing workspaces must
  update the exact SDK and selected integration pins together and relock.

### Fixed

- Local lm-eval sources are classified as closed only when the release-pinned
  loader can enumerate and rebind every consumed file; unsupported selectors,
  external paths, and function references remain runnable as explicit opaque
  sources instead of overstating reproducibility.
- Documentation light and dark modes now apply one coherent semantic palette
  across navigation, sidebars, controls, and primary content while retaining
  the InferLab accent and font choices.

## [0.9.1] - 2026-08-06

### Added

- Serving Bench supports the release-qualified SemiAnalysis AgentX trace-replay
  workflow through a closed `agentic_source = { dataset, profile }` boundary.
  InferLab verifies immutable 062126 corpus revisions and digests, while the
  pinned AIPerf 0.12 runtime owns trajectory warmup, root/subagent scheduling,
  source-response replay, native scenario validity, and branch evidence. The
  256k profile is qualified on direct vLLM with its 600-second cache-pressure
  warmup and a 900-second profiling window; results remain transport evidence,
  not agent-task quality scores.

### Changed

- Ordinary measurement definitions now expand concise authoring forms into
  explicit canonical values: static Bench defaults to `serving`, synthetic
  random sources default to exact flat completions, untagged `{ min, max }`
  token ranges mean inclusive-uniform selection, and OpenAI smoke defaults to
  prompt `Hello`, 16 output tokens, and a 60-second timeout.
- The release-owned Bench runtime now pins AIPerf 0.12.0. Native request-rate,
  linear-session, server-metric, and warmup behavior remains qualified, and
  profile capture retains one fail-closed acknowledged barrier around both
  request-rate and AgentX profiling phases.

### Fixed

- The built-in vLLM NIXL P/D Gateway now forwards streaming completion and
  chat-completion events as they arrive instead of buffering the decode body
  to completion, preserving client-observed TTFT and inter-token timing.

## [0.9.0] - 2026-08-05

### Added

- Serving Bench can materialize tokenizer-exact scalar prompts directly or
  freeze locally rendered chat from the tokenizer default or a
  definition-supplied template and kwargs. Both modes reconcile every
  completed request with AIPerf's backend-observed input length and fail a
  mismatch instead of reporting an inaccurate ISL.
- Exact flat and locally rendered synthetic prompts accept either shared token
  counts or per-entry ratios over one deterministic canonical prefix stream.
  Fixed and distributed ISL populations support the complete range from zero
  through full-prompt sharing while keeping declared geometry separate from
  observed cache-read evidence.

### Changed

- Synthetic random and weighted-mixture Bench sources now require an explicit
  prompt authority: `flat` and `rendered_chat` derive the completions route,
  while `server_chat` retains structured messages and chat completions.
  Dataset-backed requests and linear sessions remain server-rendered chat, and
  the request endpoint is not an independently selectable Bench option.
- Server-chat `shared_system_content` remains a pre-template compatibility
  shape and cannot be combined with exact final-prompt prefix geometry. A
  configured prefix ratio or full shared prompt does not by itself claim a
  cache-hit percentage or decode-only execution.
- The bundled agent skill now routes operators through an offline capability
  map and focused references covering the complete CLI, workspace-authoring,
  measurement, profiling, image, evidence, and plugin surfaces. CLI `--help`
  also states command-specific dry-run, record, override, image,
  profiling, and mutation boundaries at the point of use.

## [0.8.5] - 2026-08-05

### Changed

- InferLab 0.8.5 supersedes the halted aggregate 0.8.3 and 0.8.4 product
  releases. Their already-published crates remain immutable, but neither
  version received a product tag or GitHub Release; the governed time-control
  corrections below ship together under the 0.8.5 product identity.
- Product tags now stage qualified repository assets in a draft GitHub Release.
  Manual finalization adds and downloads the exact closed workspace-wheel
  inventory, publishes the verified aggregate Release, and only then unlocks
  manual crates.io and Python package-index publication commands.

### Fixed

- Readiness status, HTTP, and target-registry attempts now use the resolved
  `readiness_attempt_timeout_seconds` value (30 seconds by default), capped by
  the readiness operation's remaining budget. This removes the hidden 250 ms
  HTTP cap while keeping capture-armed readiness interruptible between bounded
  attempts.
- Prefix-cache reset now enforces one measurement-case deadline across client
  initialization, connection, response headers, and complete response-body
  consumption. A transport failure observed only after that deadline can no
  longer replace the case timeout. Prompt-logprob tokenizer and HTTP probes
  likewise consume their measurement case's remaining budget instead of
  acquiring a hidden 30-second cap.
- Profiler arming and finalization now consume one resolved budget across all
  targets and commands; framework window control consumes complete HTTP
  responses without a shorter connection cap, and report verification waits
  for asynchronous publication within the shared finalization budget.
- SSH invocations retain noninteractive login initialization while leaving
  connection and keepalive policy to the selected OpenSSH target configuration.
  Remote preflight and launch delivery remain unbounded by arbitrary terminal
  timeouts but now respond to operator interruption and reap their process group;
  bounded lifecycle and cleanup calls continue consuming their owning budgets.
- Machine-local adapter bindings can set `adapter.timeout_seconds` for
  process-backed plan/render invocations independently of
  `adapter.image_timeout_seconds`; effective defaults remain 30 and 120 seconds
  respectively, and adapter timing evidence records the selected budget.

## [0.8.3] - 2026-08-04

### Fixed

- `inferlab stack status` now runs each confirmed stack's declared local
  realization checks and reports structured check evidence plus overall
  readiness. Its existing `status` field remains the manifest-and-lock Pixi
  environment confirmation state; failed checks and check-launch errors leave
  the realization unchanged and make the command unsuccessful.
- Workspace source digests now encode each initialized recursive submodule's
  path and effective commit directly, so local branch, tag, and `git describe`
  presentation state cannot change source identity. Workspaces containing
  submodules receive a one-time source-digest re-key.
- SSH lifecycle commands now retain their own exit status after interactive
  login environment initialization, so a failing Bash logout hook cannot make
  a live remote server appear to have exited.

## [0.8.2] - 2026-08-02

### Fixed

- Workload-attached profiling now drains a positive AIPerf-native Bench warmup
  before opening the Nsight capture window, while retaining one native case
  run, one sequential request population, and profiling-only metrics.
- Nsight collection finalization now recognizes a completed repeat-range
  collection without issuing a redundant failing `nsys stop`. The effective
  profiler environment is applied consistently to launch, collection start,
  session inspection, and fallback collection stop.

## [0.8.1] - 2026-08-01

### Changed

- Product Releases now collect the exact independently versioned workspace-side
  wheels selected by the tagged source snapshot from the package index and
  publish them with verified checksum sidecars. Package-only publications no
  longer create package-scoped GitHub tags or Releases.

### Fixed

- Frozen synthetic Bench populations now derive each undeclared-prefix prompt
  from its seeded request identity instead of slicing a repeated short corpus,
  preventing accidental full-prompt prefix-cache hits between independent
  warmup and profiling requests. Records identify the corrected generator as
  `inferlab-synthetic-prompt-target-v3`.

## [0.8.0] - 2026-08-01

### Added

- Serving Bench random sources accept deterministic inclusive-uniform ISL and
  OSL selectors, while retaining fixed and weighted-shape AIPerf paths.
- The release dataset catalog includes immutable, first-turn NVIDIA
  SPEED-Bench qualitative and throughput profiles. Direct vLLM and SGLang
  endpoints, together with the Specialized Engine through TokenSpeed SMG's
  integration-declared Prometheus listener, can expose AIPerf server metrics,
  including validated `acceptance_length` and `acceptance_rate` SPEED report
  results.
- Serving Bench supports AIPerf-native linear ShareGPT sessions whose later
  turns depend on each live assistant response. Definitions control source
  think-time scaling and capping, while records preserve phase-qualified
  session and turn evidence.
- SGLang serving supports framework-controlled Nsight Systems capture for
  direct and prefill/decode topologies through integration-declared
  `/start_profile` and `/stop_profile` actions.

### Changed

- Serving Bench always sends structured messages through the chat-completions
  route and leaves the effective chat template with the model server. For
  synthetic sources, InferLab first attempts to size generated content against
  the complete local template projection so the selected ISL is exact; when
  the projection or an exact construction is unavailable, it preserves the
  unadjusted content-length request and records the fallback reason. AIPerf's
  backend-observed prompt-token metrics remain the authority for measured ISL
  and token throughput.
- Runtime lifecycle and profiling now have independent reusable Rust crate
  boundaries, while resolver, image-context, and serving-Bench coordination
  are divided by their owning domain without changing the operator commands.
- The 0.8.0 workspace package set uses `inferlab-adapter-sdk==0.6.1`, version
  `0.5.2` of the vLLM, SGLang, TensorRT-LLM, and TokenSpeed integrations, and
  `inferlab-integration-specialized-engine==0.2.2`. Existing workspaces must
  update the exact SDK and selected integration pins together and relock.

### Fixed

- Linear AIPerf session warmup accounts for the pinned load generator's
  terminal prefetch, keeping warmup and profiling template slices disjoint and
  preventing replay or loss at the phase boundary.
- An operator-authored `request_body.chat_template` remains a literal backend
  request value instead of being evaluated against AIPerf's own Jinja context.

## [0.7.1] - 2026-07-30

### Fixed

- `inferlab agent update` now replaces an older versioned local InferLab
  marketplace with the plugin package embedded in the current binary before
  refreshing the Codex or Claude installation. After installing the 0.7.1
  executable, 0.7.0 operators can run
  `inferlab agent update --agent all`; manual plugin uninstall and reinstall
  are no longer required.

## [0.7.0] - 2026-07-30

### Added

- Serving Bench random sources can declare one shared system-prefix ratio.
  InferLab resolves and records exact shared-prefix and unique-suffix token
  counts while keeping the configured ratio distinct from the backend's
  observed prompt-cache hit ratio.
- Serving Bench can draw a deterministic request population from an ordered,
  weighted mixture of exact input/output token shapes. Shape selection,
  warmup, and profiling remain on the existing release-pinned AIPerf path.

### Changed

- The public `inferlab-adapter-sdk` now contains only framework-integration
  protocol models and helpers. Eval and Bench use a new internal
  `inferlab-measurement-sdk` that is versioned and delivered with the InferLab
  product, so future measurement-only changes do not force adapter releases.
  `inferlab-measurement-sdk`, `inferlab-eval-runner`, and
  `inferlab-bench-runner` all carry product version `0.7.0` and are not
  workspace-side publications.
- The 0.7.0 workspace package set uses `inferlab-adapter-sdk==0.6.0`, version
  `0.5.1` of the vLLM, SGLang, TensorRT-LLM, and TokenSpeed integrations, and
  `inferlab-integration-specialized-engine==0.2.1`. These integration patches
  only adopt the narrower SDK dependency; serving behavior and adapter
  protocol version 7 are unchanged. Existing workspaces must update the exact
  adapter SDK and selected integration pins together and relock. The internal
  measurement SDK is not a workspace dependency.

## [0.6.1] - 2026-07-28

### Fixed

- Default `inferlab agent install` now materializes the embedded plugin under a
  durable, versioned InferLab data directory instead of registering a temporary
  marketplace source that disappears when the command exits. Re-running
  `inferlab agent install --agent all` with 0.6.1 repairs affected 0.6.0 Codex
  and Claude registrations, and `inferlab agent doctor` now reports a
  configured local InferLab marketplace whose directory is missing.
- Public CI provides the Protocol Buffers compiler required to compile and test
  the optional Specialized Engine SMG transport on a clean runner.

## [0.6.0] - 2026-07-27

### Added

- A reusable Specialized Engine integration runs one token-only Engine process
  behind a TokenSpeed SMG Gateway. The Engine owns an arbitrary nonzero
  single-process pure-TP device set and request-shaped batched-token capacity,
  while SMG retains HTTP, tokenizer, chat-template, detokenization, and response
  formatting responsibilities.

### Changed

- Adapter protocol version 7 replaces the combined routing-ownership result
  with separate Engine, Gateway, and P/D Router plans. Frontend allocations
  use stable named schema bindings for `[gateway]` and
  `[gateway, pd_router]`, carry no model or rank coordinates, and keep
  `render_source` limited to command lowering while InferLab retains runtime
  authority.
- Protocol-v7 profiling targets now bind typed capture-window actions to either
  their Engine replica entry or the separately planned Gateway. This lets a
  Specialized Engine keep a token-only process surface while InferLab captures
  its process tree and TokenSpeed SMG controls the profiling window. Managed
  capture defaults to CUDA and NVTX tracing; OS runtime tracing remains
  available through the typed trace override.
- Workspace serving configuration replaces `routing_backend` with independent
  `gateway_backend` and `pd_router_backend` facts. A direct `single` has no
  frontend, a routed `single` derives a Gateway-only process when a supported
  backend is selected, and prefill/decode derives one fused frontend process.
  Resolved plans and server-record schema 4 now close component facts and
  concrete allocations under `frontend`, bind each component by `process_id`,
  and own frontend allocations as a process collection so a future split
  Gateway/P/D Router implementation does not require another hierarchy change.
- The shared adapter SDK now owns protocol-v7 frontend-plan construction,
  allocation dispatch, and rendered-identity checks reused by all four
  maintained integrations.
- The protocol-v7 release set uses `inferlab-adapter-sdk==0.5.0`, version
  `0.5.0` of the vLLM, SGLang, TensorRT-LLM, and TokenSpeed integrations, and
  `inferlab-integration-specialized-engine==0.2.0`. Workspaces using
  protocol-v6 packages must update their exact package pins, replace
  `routing_backend` with the topology-appropriate Gateway and P/D Router
  fields, and relock before running InferLab 0.6.0.

### Fixed

- The GitHub Pages site follows the repository's canonical `InferLab` path
  without changing local preview routing.

## [0.5.0] - 2026-07-18

### Added

- `inferlab tui` provides a persistent, strictly view-only console for one
  discovered or explicitly selected workspace. Its Overview, Operations,
  Records, and Workspace views combine declared definitions, concurrent CLI
  observations, records, referenced logs, and scratchpad context without
  starting or changing an experiment.
- A static product and documentation website publishes the selected public
  guides together with the current RFC and ADR corpus through GitHub Pages,
  with search, locked local preview and production-build tasks, and
  revision-matched CI deployment.
- Public SGLang reference workflows and support documentation cover
  disaggregated prefill/decode serving with Model Gateway, Mooncake, and NIXL,
  while distinguishing execution-qualified pairings from supported but
  unqualified cross-pairings.

### Changed

- The TUI uses a responsive infrastructure-console hierarchy, typed Global Find
  and contextual log search, stable object navigation, and a record-local
  Metrics surface that compares one selected metric across authoritative case
  loads with horizontal bars and explicit missing or failed states.
- The complete Records catalog and Global Find scale to at least 1,000 records
  through source-aware disposable projections, tiered observation cadence, one
  fair refresh-wide active-server probe budget, and redraws driven by observable
  presentation changes rather than the input-poll loop.
- The final capless IL mark and InferLab Blue brand color are applied
  consistently across the website, favicon, plugin identity, and TUI loading
  and accent surfaces; constrained terminals retain a compact text fallback.
- The adapter SDK and each framework integration own independent package
  versions and package-scoped releases. InferLab product releases continue to
  version the Cargo workspace, embedded plugin, and internal measurement
  runners; exact workspace pins preserve artifacts and the adapter protocol
  version remains the runtime compatibility authority.
- Published framework workspace baselines are clean and reproducible, with
  generic local-binding examples and without machine-local state, credentials,
  model locators, or cross-framework package drift.

### Fixed

- TUI rows and details keep recorded lifecycle, observed process liveness, and
  refresh health separate: stopped servers no longer appear live, a dead process
  behind a recorded-running server becomes explicit attention, and a failed
  observation retains its prior value only as stale.
- Healthy automatic refresh shows a stable cadence instead of oscillating
  between `now` and elapsed ages. The indicator reports waiting before its
  first generation, becomes overdue only after two missed intervals, measures
  receipt age monotonically, and recovers after the next completed generation.
- Global Find no longer combines unrelated typed fields into false matches,
  keyboard selection opens the chosen result, referenced-log search retains its
  owning object and selected log, and responsive layouts preserve navigation
  and visible overflow down to the supported minimum terminal size.
- Human-facing data-age labels remain `now` for their complete first second;
  elapsed-duration fields retain subsecond precision.
- Website routes accept either local trailing-slash form while publishing one
  canonical form, human-facing brand text consistently uses InferLab, and
  projected Markdown renders one semantic page title instead of duplicating its
  leading heading.

## [0.4.0] - 2026-07-16

### Added

- Long-running commands now report phases, bounded item progress, lock contention, readiness failures, heartbeats, elapsed time, record directories, and durable log paths on stderr while keeping machine-readable stdout clean.
- lm-eval definitions can select built-in tasks or workspace-local task YAML, including task-owned datasets, splits, prompting, output type, and scoring. The resolved model locator supplies the default tokenizer, and likelihood tasks receive a bounded prompt-logprob and tokenizer-alignment probe before evaluation.
- Eval results now normalize task and metric identity deterministically, preserve raw native output and failure artifacts, and expose explicit transport, endpoint, response-shape, metric-selection, and tokenizer-alignment failures instead of silently changing task semantics.
- The release-owned Eval runtime includes an offline long-context, single-sample generation task with strict terminal-answer scoring. Eval definitions can repeat an eligible task with deterministic per-trial seeds, existing request concurrency, incremental per-trial evidence, and pass rate over issued trials.
- Eval and Bench definitions can carry task-specific OpenAI request parameters, including sampling, logprobs, reasoning effort, and chat-template arguments, with invocation-time nested overrides. Generate and serving workloads use named chat-completions routes, likelihood and smoke workloads use named completions routes, and Inferlab's built-in vLLM, SGLang, and TensorRT-LLM proxies support the corresponding chat path.
- Concurrency Benches can run AIPerf-native warmup before profiling. Normalized results include request latency, TTFT, and TPOT mean/min/max/stddev/p50/p90/p95/p99 plus prompt-cache read ratio when reported.
- Static and adaptive Benches support aggregate SLOs, per-request latency SLOs, minimum good-request ratio, goodput, and an automatically expanding and bisecting highest-feasible-rate search.
- Serving Bench can materialize a release-pinned ShareGPT snapshot into deterministic, tokenizer-bounded single-request populations with content-verified caching and complete acquisition, truncation, population, and native-request identity evidence.

### Changed

- The release-owned Bench environment now uses AIPerf 0.11.0; lm-eval remains pinned at 0.4.12.
- Adapter protocol version 6 makes completions and chat-completions routes explicit and carries the revised Eval and Bench request shapes. The 0.4.0 integration wheels are the tested lockstep set; workspaces pinned to 0.3.0 integrations must bump and relock with the binary.
- Eval and Bench cases now consume one end-to-end case budget beginning at their first case-owned action. Readiness, adapter invocation, container operations, and profiler control likewise have explicit owning deadlines, while cleanup and finalization use separate grace periods and never consume or rewrite the preceding business-operation budget.
- Serving Bench definitions now use the closed `request_source` union. The former flat random-token fields and adaptive `target_metric`, `target_threshold`, and `max_refinement_steps` fields have no compatibility aliases; use `aggregate_slos` and `max_search_steps`.
- Agent commands again delegate orchestration to the agent-plugin-installer batch API and remain outside the long-running-command progress contract.
- Workload plans, typed records, local process groups, measurement-runner operations, Python integration helpers, and server launch mechanisms now have explicit single owners. These internal boundary refactors are intended to preserve existing serving, placement, readiness, interruption, cleanup, and record behavior.

### Fixed

- Official static release binaries now detect the runtime Linux architecture and glibc compatibility from host facts, so measurement toolchain installation works on supported x86_64 and aarch64 glibc hosts instead of inheriting the musl build target.
- TPOT applicability, stable Bench metric names, lm-eval metric selection, operation terminal causes, and cleanup elapsed time now come from one typed authority at each boundary instead of duplicated string or boolean inference.
- A failed or timed-out measurement, adapter, profiler, container, or cleanup operation preserves the established business result, terminal cause, native command evidence, partial artifacts, and verified cleanup outcome without granting nested attempts fresh timeout budgets.

### Security

- Backend qualification remains scoped to the exact demonstrated topology, route, integration revision, and hardware baseline; public support documentation excludes credentials, private hosts, model locators, local paths, record identifiers, and private downstream revisions.

## [0.3.0] - 2026-07-14

### Changed

- Workspace schema version 2 replaces source sets, serving environments, serve profiles, and recipe-owned cases with stacks, independently launchable servers, server-owned cases, and recipes that compose one server with one workload suite. Local placements can bind explicit role/replica/rank allocations, including zero-device proxy ranks and machine-specific model locators.
- The matching CLI uses `workspace lock`, `stack status [STACK]`, `run --stack`, and `serve start <SERVER>`; serve, recipe, and image workflows accept explicit local placement selection.
- Adapter protocol version 5 plans canonical role/replica/rank hierarchies. Each role is the sole authority for effective settings and parallelism; concrete process allocations carry only placement and launch facts. Dry-run, execution, and records now share concrete resolved types, and lifecycle commands reload their complete authority from records without consulting current workspace configuration.
- Ad-hoc `run` resolves only committed stack and image declarations and no longer loads machine-local bindings. Server overrides mirror the typed workspace shape, keep backend values under explicit common or role `settings` paths, and accept quoted TOML key segments including setting names containing literal dots.
- Record identifiers include the workflow and selected server, recipe, Bench, or image name, plus the selected case where applicable and the creating process ID.

### Fixed

- Device hardware evidence now invokes NVIDIA's native `nvidia-smi --query-gpu` spelling while keeping Inferlab's public resource terminology consistently device-based.

## [0.2.0] - 2026-07-13

### Added

- TokenSpeed is now a supported serving integration through the new `inferlab-integration-tokenspeed` package, covering aggregated `ts serve` launches and SMG-routed prefill/decode serving over Mooncake with explicit attention, dense, and MoE parallelism.
- SGLang prefill/decode serving can use either the Inferlab built-in proxy or SGLang Router, independently of Mooncake or NIXL KV transfer.
- TensorRT-LLM prefill/decode serving can use its native disaggregated frontend or the Inferlab built-in proxy over NIXL.
- Framework integrations can render content-addressed launch files; the control plane validates, records, and atomically materializes them for local, SSH, and container launches.
- TensorRT-LLM is now a supported serving framework: the new `inferlab-integration-tensorrt-llm` package plans and renders `trtllm-serve` launches (declare `integration = "tensorrt-llm"` in a serve profile). It maps the shared parallelism vocabulary onto TensorRT-LLM's semantics — attention data parallelism is all-or-nothing (`--enable_attention_dp`), expert parallelism divides the tensor-parallel world — and rejects shapes TensorRT-LLM cannot serve (context parallel, MoE data parallel, dense tensor parallel) at planning time. Framework knobs only reachable through TensorRT-LLM's extra-LLM-API-options YAML (MoE backends, attention-DP balancing, KV block-reuse control) pass through the `extra_llm_api_options` path setting. Note: TensorRT-LLM exposes no prefix-cache flush endpoint, so benches against it cannot request `reset_prefix_cache`; disable KV block reuse at launch instead when a case needs cache isolation. The adapter boundary was smoke-validated against the official release image; the maintained DeepSeek-V4 SM120 baseline is source-built.
- `inferlab run [--environment ID] [--image RECORD | --external-image ID] [--mount PATH[:rw]]... [--gpus SPEC] -- CMD...` runs one ad-hoc command inside a serving environment — a local Pixi install, a built image, or an external image — attached to your terminal and exiting with the command's own status. There are no default mounts; `--mount` binds an absolute host path read-only unless suffixed `:rw`, and `--gpus` exposes an explicit GPU selection to a container.
- `inferlab env status [--environment ID]` reports whether each declared serving environment is `confirmed`, `never-installed`, or `not-usable`, as JSON, without needing local machine bindings or installing anything — useful right after a fresh checkout or a `git pull` to check before you launch anything. Exits non-zero if any environment isn't confirmed.
- A successful environment check is now remembered against the exact Pixi manifest and lock content that produced it, so a launch that finds nothing changed skips re-probing Pixi entirely; any edit to the manifest or lock invalidates the memory and forces a fresh check. `inferlab run` deliberately does not participate in this — it neither trusts nor produces this evidence, so an ad-hoc command can never make a real launch skip a check it should have made, or vice versa.
- `inferlab agent install` no longer needs a repository checkout: the Claude Code / Codex plugin package now ships embedded in the binary itself, so `inferlab agent install --agent all` works immediately after installing the CLI, offline. `--from-checkout <DIR>` is still available for testing local edits to the plugin before a release.
- Interrupting a recipe now reliably cleans up the eval/bench measurement processes it started, including a background sweep that catches any survivor left behind by an unclean exit.
- A toolchain removal that fails because something still has the install path open now names the exact holding process(es) in the error.

### Changed

- Recipe record IDs now include the selected recipe and case, omit process IDs, and use collision suffixes when needed.
- `inferlab agent install` defaults to the binary-embedded plugin package described above; `--from-checkout` remains a fully-supported explicit override.
- `scripts/install.sh` no longer downloads or unpacks the plugin package separately — it's already inside the binary it just installed.
- The operator skill now routes ad-hoc environment commands through `inferlab run` and calls out that invoking an interpreter or tool binary directly from inside a materialized environment prefix is unsupported.

### Fixed

- Bench requests to `/v1/completions` now preserve each synthetic prompt as a scalar string, allowing OpenAI-compatible servers without batched-prompt support to run the shared AIPerf workload.
- vLLM Router readiness can no longer preempt Inferlab's own readiness endpoint during prefill/decode startup.
- A serving environment that was never installed at all used to silently fall through to whatever happened to be on the ambient `PATH` instead of failing; environment checks (local and over SSH) now correctly catch this before anything launches, and separately catch an installed environment that's gone stale relative to a since-regenerated lock.
- The `inferlab` binary crate now packages and compiles cleanly from its published crate form (`cargo package`/`cargo publish`), with a test pinning the in-crate toolchain payload copies byte-identical to their Python sources so this can't silently regress.
- Serving from an external image could not report which adapter version did the lowering: the in-container adapter invocation saw the packages' code but not their distribution metadata. Each package's metadata now travels with its code, so records carry the exact pinned adapter version even for external-image launches.
- Stopping a server container launched with auto-remove could race the Docker daemon's own removal and get recorded as unverified cleanup even though the container was gone moments later; the stop now confirms by watching the container actually disappear (bounded), and only reports unverified if it never does.

## [0.1.0] - 2026-07-05

Initial release.

### Added

**Workspace model** — Workspaces declare recipes, serve profiles, serving environments, models, benchmarks, and correctness cases as typed, validated configuration, composed from `.inferlab/workspace.d/*.toml` fragments. Workspace state is tied to the git revision and content digest of the source tree, including submodules; a dirty working tree is recorded honestly instead of silently ignored. Local, machine-specific facts (model weight paths, machine bindings) live separately in `.inferlab/local.toml`, kept out of the versioned workspace definition. Workspace source integrity is enforced structurally — no path in the workspace configuration or a declared source set may be, or resolve through, a symlink that escapes the workspace root.

**Pixi environment lifecycle** — `inferlab env lock` produces the authoritative full workspace Pixi lock from a clean local prefix, with no manual manifest edits. Every workflow that touches a serving environment activates it read-only and fails before doing anything else if it isn't installed or the lock doesn't match the manifest — Inferlab itself never installs packages or updates the lock.

**Serving and recipes** — `serve start`/`status`/`logs`/`stop` and `recipe run` share one server lifecycle covering single- and multi-node deployments, local and over SSH, with full dry-run validation before anything launches. `recipe run` executes the closed loop end to end — start the server, wait for readiness, run the recipe's Eval gate and any eligible Benches, then tear the server down — recording every case, server, and measurement outcome in one aggregate record. Multi-node network setup is automatic: Inferlab probes every machine for a routable interface common to the whole placement and wires it into NCCL. Each server process gets its own deterministic runtime cache directory, derived from the workspace, environment, machine, and process identity.

**Measurement (Eval and Bench)** — `inferlab toolchain install` installs Inferlab's own release-pinned Eval (lm-eval-based) and Bench (AIPerf-based) runtimes, kept separate from your serving environment, on both x86_64 and aarch64 Linux. Bench runs go through a typed runner that translates recipe-declared cases into AIPerf configuration and returns normalized results and cleanup evidence even on failure or interruption. A standalone OpenAI-compatible smoke check needs no measurement toolchain at all. Workload profiling captures a Nsight Systems trace of a serving run, keyed to the actual assigned GPUs, with configurable capture windows and escape hatches for advanced `nsys` options.

**Framework integrations** — vLLM, including single-role and disaggregated prefill/decode (Mooncake and NIXL) topologies with a built-in reverse proxy or an external vLLM Router; and SGLang, using the shared tensor/data/expert/pipeline parallelism vocabulary.

**Runtime images** — `inferlab image build` assembles an OCI runtime image from a workspace's serving closure, deduplicating identical closures across requested model-validation targets and validating each output by actually running the eval/bench suite against it. Serving from a pre-built image reuses the same recipe and measurement machinery as a live install, including on multi-node and SSH placements. Workspaces can also declare a digest-pinned *external* image that Inferlab didn't build — Inferlab verifies it's present with the right digest on every machine that needs it and never pulls it for you. Declared environment checks and image postprocessing hooks run at defined points (image build, inside the built image, and host preflight) so per-site fixups are explicit and recorded.

**Distribution** — `inferlab agent install|update|uninstall|doctor` installs Inferlab's operator skill into Claude Code and/or Codex. Tagged releases publish Linux binaries (x86_64/aarch64), a reproducible plugin tarball, Python wheels for the workspace-side adapter packages, and the Rust crates, all stamped with one version, with the MIT license retained in every distributed form. A stable, append-only error-code registry means every runtime failure exits with exactly one `error[<code>]` diagnostic, and published codes never change meaning.

**Scratchpad** — `inferlab scratchpad note`/`show`, an append-only, file-first operator journal, with entries optionally tied to a specific record.

### Changed

- Multi-node placements express machine facts (hosts, devices, launch access, endpoints, execution-visible paths) in local, machine-specific bindings, keeping recipes themselves machine-independent.
- Runtime cache storage roots are configurable per machine, with a workspace-local default when none is bound.

### Removed

- The old adapter-mediated Eval and Bench request/response path is gone in favor of direct typed runner requests; framework integrations no longer lower ordinary Bench operations, only server-specific control.
- The binary no longer embeds or materializes workspace-side Python packages — those now ship as ordinary wheels from the package index, so a binary upgrade can no longer silently change adapter behavior under an unchanged workspace commit.

### Fixed

- Numerous image-build correctness and caching fixes: cache keys now cover every input that actually affects the built content (source-set paths, Pixi manifest digest, target platform, build-procedure identity), export archives are named so concurrent or repeated builds can't clobber each other's evidence, cache publication is safe under concurrent builds, and a workspace mutated during a build now fails the build loudly instead of shipping silently-wrong output.
- Container launches no longer leak: adapter containers are terminated and removed through an owned handle rather than left to the docker client, removal is bounded by a deadline instead of hanging, and an unconfirmed removal is reported honestly rather than assumed clean.
- Activation values that could break shell quoting or leak credentials are rejected at render time; container pass-through environment variables are validated and passed by name only, never by value.
- A disaggregated-serving streaming correctness fix: prefill no longer sends more tokens than the forced single-token prefill maximum allows.

### Security

- Model weights, weight locations, credentials, and any other undeclared private workspace content never enter a built image, its OCI output, or a shareable manifest.
