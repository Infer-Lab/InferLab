//! Bench definition lowering and execution-case planning.

mod execution;

use super::overrides::{apply_definition_override, override_plan};
use crate::InferlabError;
use crate::bench_agentic_catalog;
use crate::bench_dataset_catalog;
use crate::toml_override::InvocationOverride;
use crate::toolchain::InstalledBenchToolchain;
use crate::workload::domain::{
    AggregateSloBound, BenchAgenticCatalog, BenchDatasetCatalog, BenchDatasetFilter,
    BenchSessionDatasetCatalog, DatasetCacheState, ResolvedAggregateSlo,
    ResolvedBenchAgenticSource, ResolvedBenchCorpus, ResolvedBenchDefinition,
    ResolvedBenchImageSource, ResolvedBenchImages, ResolvedBenchPrompt, ResolvedBenchRandomShape,
    ResolvedBenchRequestSource, ResolvedBenchSessionSource, ResolvedBenchSloPolicy,
    ResolvedBenchSource, WorkloadHttpAction,
};
use crate::workload::plan::{
    BenchClientPlan, BenchPlan, BenchPrefixCacheConditioningPlan, ClientCommandPlan,
    ConditioningServingShape, MeasurementOverridePlan, MeasurementResolveContext,
};
use crate::workspace::{
    AggregateSlo, BenchAgenticSource, BenchCacheStart, BenchDefinition, BenchPrefixLength,
    BenchPrefixSharing, BenchPrompt, BenchRequestSource, BenchSessionSource, BenchTokenSelector,
    BenchTpotApplicability, validate_bench,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(super) fn resolve_bench(
    id: &str,
    definitions: &BTreeMap<String, BenchDefinition>,
    overrides: &[InvocationOverride],
    context: &MeasurementResolveContext<'_>,
    toolchain: &InstalledBenchToolchain,
) -> Result<BenchPlan, InferlabError> {
    let declared_definition =
        definitions
            .get(id)
            .cloned()
            .ok_or_else(|| InferlabError::InvalidConfig {
                message: format!("unknown selected bench {id:?}"),
            })?;
    let (definition, override_plan) =
        apply_bench_overrides(id, declared_definition.clone(), overrides)?;
    build_bench_plan(
        id,
        declared_definition,
        definition,
        override_plan,
        context,
        toolchain,
    )
}

pub(super) fn build_bench_plan(
    id: &str,
    declared_definition: BenchDefinition,
    definition: BenchDefinition,
    overrides: Vec<MeasurementOverridePlan>,
    context: &MeasurementResolveContext<'_>,
    toolchain: &InstalledBenchToolchain,
) -> Result<BenchPlan, InferlabError> {
    let tpot_applicability = match &definition {
        BenchDefinition::Serving {
            request_source,
            session_source,
            agentic_source,
            ..
        } => {
            if agentic_source.is_some() {
                BenchTpotApplicability::Inapplicable
            } else {
                request_source.as_ref().map_or_else(
                    || {
                        session_source.as_ref().map_or(
                            BenchTpotApplicability::Inapplicable,
                            BenchSessionSource::tpot_applicability,
                        )
                    },
                    BenchRequestSource::tpot_applicability,
                )
            }
        }
        BenchDefinition::AdaptiveServing { request_source, .. } => {
            request_source.tpot_applicability()
        }
    };
    let resolved_definition =
        resolve_bench_definition(&declared_definition, &definition, context.workspace_root)?;
    // A replay source's TPOT applicability is a file fact: refine the
    // optimistic definition-level answer from the observed population.
    let observed_replay_tpot = match &resolved_definition.source {
        ResolvedBenchSource::Requests {
            request_source:
                ResolvedBenchRequestSource::Replay {
                    observed_tpot_applicability,
                    ..
                },
        } => *observed_tpot_applicability,
        _ => None,
    };
    let tpot_applicability = observed_replay_tpot.unwrap_or(tpot_applicability);
    if resolved_definition.server_metrics && context.endpoint.server_metrics.is_none() {
        return Err(InferlabError::InvalidConfig {
            message: format!(
                "bench {id:?} enables server_metrics, but the resolved server endpoint exposes no server-metrics capability"
            ),
        });
    }
    if resolved_definition.requires_prompt_cache_evidence()
        && context
            .endpoint
            .prompt_cache_read_zero_representation
            .is_none()
    {
        return Err(InferlabError::InvalidConfig {
            message: format!(
                "bench {id:?} requires backend prompt cache-read usage, but the resolved server endpoint exposes no prompt cache-read capability; enable the serving integration's cache-read reporting setting and rebuild the server"
            ),
        });
    }
    let slo = resolve_bench_slo_policy(&definition)?;
    if observed_replay_tpot == Some(BenchTpotApplicability::Inapplicable) {
        let tpot_constrained = slo
            .aggregate
            .iter()
            .any(|constraint| constraint.metric.depends_on_tpot())
            || slo
                .request
                .as_ref()
                .is_some_and(|request| request.tpot_ms.is_some());
        if tpot_constrained {
            return Err(InferlabError::InvalidConfig {
                message: format!(
                    "bench {id:?} cannot constrain TPOT when the replayed population makes TPOT inapplicable"
                ),
            });
        }
    }
    // A Bench that namespaces its population needs no reset;
    // every other cold or primed start resets through the public action or
    // the per-target reset of every model-serving replica
    // ([[RFC-0004:C-BENCH-CACHE-STATE]]).
    let namespaced = execution::namespaces_population(&definition);
    let (prefix_cache_reset, replica_prefix_cache_resets) = if matches!(
        resolved_definition.cache_start,
        BenchCacheStart::Cold | BenchCacheStart::Primed
    ) && !namespaced
    {
        if context.prefix_cache_reset.is_none() && context.replica_prefix_cache_resets.is_empty() {
            return Err(InferlabError::InvalidConfig {
                message: format!(
                    "bench {id:?} selects cache.start = {:?}, but the server exposes no prefix-cache reset capability",
                    resolved_definition.cache_start
                ),
            });
        }
        (
            context.prefix_cache_reset.clone(),
            context.replica_prefix_cache_resets.clone(),
        )
    } else {
        (None, Vec::new())
    };
    let prefix_cache_conditioning = prefix_cache_conditioning_plan(
        id,
        &resolved_definition,
        &context.endpoint.completions_path,
        &context.model.served_name,
        context.prefix_cache_conditioning.as_ref(),
        context.conditioning_serving,
    )?;
    let mut env = context.command_env.clone();
    env.remove("HF_HUB_OFFLINE");
    env.insert(
        "PYTHONPATH".to_owned(),
        toolchain.python_path.to_string_lossy().into_owned(),
    );
    env.insert("PYTHONNOUSERSITE".to_owned(), "1".to_owned());
    let execution = resolve_bench_execution(id, &definition)?;
    let required_population_count = required_population_count(id, &execution)?;
    Ok(BenchPlan {
        id: id.to_owned(),
        capture: context.capture_ids.iter().any(|capture| capture == id),
        declared_definition,
        execution,
        definition,
        overrides,
        client: BenchClientPlan {
            toolchain: toolchain.identity.clone(),
            tokenizer_backend: "huggingface".to_owned(),
            endpoint: context.endpoint.clone(),
            model: context.model.clone(),
            effective_definition: resolved_definition,
            tpot_applicability,
            slo,
            required_population_count,
            population: None,
            population_namespace_nonce: namespaced
                .then(crate::workload::plan::draw_population_namespace_nonce),
            case_populations: BTreeMap::new(),
            command: ClientCommandPlan {
                argv: vec![
                    toolchain.python.to_string_lossy().into_owned(),
                    "-m".to_owned(),
                    "inferlab_bench_runner.bench_client".to_owned(),
                ],
                env,
                cwd: context.command_cwd.to_path_buf(),
            },
            prefix_cache_reset,
            replica_prefix_cache_resets,
            serve_state_probe: context.serve_state_probe.clone(),
            prefix_cache_conditioning,
            prefix_publication_ms: context.conditioning_serving.publication_wait_ms,
            // A rank count or store sharing the server reports only at
            // readiness is applied to the run's plan before preparation
            // ([[RFC-0004:C-BENCH-CACHE-STATE]]).
            serving_facts_observed: context.conditioning_serving.data_parallel_pending
                || context.conditioning_serving.sharing_pending,
        },
    })
}

fn prefix_cache_conditioning_plan(
    id: &str,
    definition: &ResolvedBenchDefinition,
    completions_path: &str,
    model: &str,
    frontend_conditioning: Option<&WorkloadHttpAction>,
    serving: ConditioningServingShape,
) -> Result<Option<BenchPrefixCacheConditioningPlan>, InferlabError> {
    if definition.cache_start != BenchCacheStart::Primed {
        return Ok(None);
    }
    let Some(request_source) = definition.source.request_source() else {
        return Ok(None);
    };
    // Conditioning runs through the maximum shared prefix the frozen
    // population drew ([[RFC-0004:C-BENCH-CACHE-STATE]]). A ratio over
    // variable input lengths may draw short of the longest allowed input, so
    // it stays unresolved until preparation, as for a replayed population.
    let maximum_shared_prefix_tokens = match request_source {
        ResolvedBenchRequestSource::Random {
            input_tokens,
            prefix_sharing: Some(sharing),
            ..
        } => drawn_shared_prefix(
            token_selector_maximum(input_tokens),
            matches!(input_tokens, BenchTokenSelector::InclusiveUniform { min, max } if min != max),
            sharing,
        ),
        ResolvedBenchRequestSource::RandomMixture {
            shapes,
            prefix_sharing: Some(sharing),
            ..
        } => {
            let Some(maximum) = shapes.iter().map(|shape| shape.input_tokens).max() else {
                return Ok(None);
            };
            let variable = shapes.iter().any(|shape| shape.input_tokens != maximum);
            drawn_shared_prefix(maximum, variable, sharing)
        }
        // Replay geometry is resolved from the file entries during
        // preparation; an exact token declaration is already concrete, while
        // a ratio stays unresolved until the population is prepared.
        ResolvedBenchRequestSource::Replay {
            prefix_sharing: Some(sharing),
            ..
        } => match sharing.length() {
            BenchPrefixLength::Tokens {
                shared_prefix_tokens,
            } => Some(shared_prefix_tokens),
            BenchPrefixLength::Ratio { .. } => None,
        },
        ResolvedBenchRequestSource::Random { .. }
        | ResolvedBenchRequestSource::RandomMixture { .. }
        | ResolvedBenchRequestSource::Dataset { .. }
        | ResolvedBenchRequestSource::Replay { .. } => return Ok(None),
    };
    // Observed sharing may collapse every target into one shared cache, so
    // the target check waits for readiness ([[RFC-0004:C-BENCH-CACHE-STATE]]).
    let (route, frontend_fanout) = if serving.gateway_frontend
        && serving.conditioning_targets > 1
        && !serving.sharing_pending
    {
        let Some(action) = frontend_conditioning else {
            return Err(InferlabError::InvalidConfig {
                message: format!(
                    "bench {id:?} selects cache.start = \"primed\", but the Gateway frontend does not declare a prefix-cache conditioning fan-out capability: frontend routing cannot address an individual replica or data-parallel rank, so conditioning cannot cover every cache-owning rank"
                ),
            });
        };
        (action.path.clone(), true)
    } else {
        (completions_path.to_owned(), false)
    };
    Ok(Some(BenchPrefixCacheConditioningPlan {
        route,
        model: model.to_owned(),
        prompt: definition.prompt.clone(),
        request_body: definition.request_body.clone(),
        maximum_shared_prefix_tokens,
        output_tokens: 1,
        consumes_population_entry: false,
        attention_data_parallel_size: serving.attention_data_parallel_size,
        frontend_fanout,
        publication_wait_ms: serving.publication_wait_ms,
    }))
}

fn drawn_shared_prefix(
    maximum_input_tokens: u32,
    variable_input: bool,
    sharing: &BenchPrefixSharing,
) -> Option<u32> {
    match sharing.length() {
        BenchPrefixLength::Tokens {
            shared_prefix_tokens,
        } => Some(shared_prefix_tokens),
        BenchPrefixLength::Ratio { .. } if variable_input => None,
        BenchPrefixLength::Ratio {
            shared_prefix_ratio,
        } => Some((f64::from(maximum_input_tokens) * shared_prefix_ratio).floor() as u32),
    }
}

fn token_selector_maximum(selector: &BenchTokenSelector) -> u32 {
    match selector {
        BenchTokenSelector::Fixed(value) => *value,
        BenchTokenSelector::InclusiveUniform { max, .. } => *max,
    }
}

pub(super) fn apply_bench_overrides(
    id: &str,
    definition: BenchDefinition,
    overrides: &[InvocationOverride],
) -> Result<(BenchDefinition, Vec<MeasurementOverridePlan>), InferlabError> {
    let session_backed = matches!(
        &definition,
        BenchDefinition::Serving {
            session_source: Some(_),
            ..
        }
    );
    let agentic_backed = matches!(
        &definition,
        BenchDefinition::Serving {
            agentic_source: Some(_),
            ..
        }
    );
    let replay_backed = matches!(
        &definition,
        BenchDefinition::Serving {
            request_source: Some(BenchRequestSource::Replay { .. }),
            ..
        } | BenchDefinition::AdaptiveServing {
            request_source: BenchRequestSource::Replay { .. },
            ..
        }
    );
    let corpus_backed = matches!(
        &definition,
        BenchDefinition::Serving {
            request_source: Some(BenchRequestSource::Random {
                corpus: Some(_),
                ..
            }),
            ..
        } | BenchDefinition::AdaptiveServing {
            request_source: BenchRequestSource::Random {
                corpus: Some(_),
                ..
            },
            ..
        }
    );
    let images_declared = matches!(
        &definition,
        BenchDefinition::Serving {
            request_source: Some(BenchRequestSource::Random {
                images: Some(_),
                ..
            }),
            ..
        } | BenchDefinition::AdaptiveServing {
            request_source: BenchRequestSource::Random {
                images: Some(_),
                ..
            },
            ..
        }
    );
    let mut value =
        toml::Value::try_from(&definition).map_err(|error| InferlabError::InvalidConfig {
            message: format!("failed to prepare bench {id:?} for overrides: {error}"),
        })?;
    remove_undeclared_prompt(&mut value, &definition);
    for item in overrides {
        if agentic_backed
            && ["request_source", "session_source", "agentic_source"]
                .into_iter()
                .any(|source| {
                    item.path() == source || item.path().starts_with(&format!("{source}."))
                })
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "agentic Bench overrides cannot change the selected source boundary, dataset, or profile"
                    .to_owned(),
            });
        }
        if session_backed
            && (item.path() == "session_source"
                || (item.path().starts_with("session_source.")
                    && item.path() != "session_source.inter_turn_delay_scale"
                    && item.path() != "session_source.max_inter_turn_delay_seconds")
                || item.path() == "request_source"
                || item.path().starts_with("request_source."))
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "linear-session Bench overrides preserve the source boundary and may change only its inter-turn delay controls"
                    .to_owned(),
            });
        }
        if !session_backed
            && (item.path() == "session_source" || item.path().starts_with("session_source."))
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "Bench invocation overrides cannot change the selected source boundary"
                    .to_owned(),
            });
        }
        if !agentic_backed
            && (item.path() == "agentic_source" || item.path().starts_with("agentic_source."))
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "Bench invocation overrides cannot change the selected source boundary"
                    .to_owned(),
            });
        }
        if item.path() == "request_source.kind" {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "Bench request_source.kind cannot be overridden".to_owned(),
            });
        }
        if replay_backed
            && matches!(
                item.path(),
                "request_source.path" | "request_source.expected_sha256"
            )
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "replay Bench overrides cannot change request_source.path or request_source.expected_sha256"
                    .to_owned(),
            });
        }
        if corpus_backed
            && (item.path() == "request_source.corpus"
                || item.path().starts_with("request_source.corpus."))
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "random Bench corpus overrides cannot change request_source.corpus.path or request_source.corpus.expected_sha256"
                    .to_owned(),
            });
        }
        // The image source identity (path, digest binding, and sampling) is
        // declaration-owned; dimensions and count stay ordinary override
        // targets ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]). The whole-table
        // spelling (`request_source.images = { ... }`) is rejected outright:
        // it arrives as one item whose value cannot be separated into the
        // declarable scalars and the owned source identity here, and the
        // scalar fields remain reachable through their own paths.
        if images_declared
            && (item.path() == "request_source.images"
                || item.path() == "request_source.images.source"
                || item.path().starts_with("request_source.images.source."))
        {
            return Err(InferlabError::InvalidOverride {
                value: item.raw().to_owned(),
                message: "random Bench image overrides cannot change request_source.images.source.path, request_source.images.source.expected_sha256, or request_source.images.source.sampling"
                    .to_owned(),
            });
        }
        apply_definition_override(&mut value, item)?;
    }
    let definition: BenchDefinition =
        value
            .try_into()
            .map_err(|error| InferlabError::InvalidOverride {
                value: overrides
                    .iter()
                    .map(InvocationOverride::raw)
                    .collect::<Vec<_>>()
                    .join(", "),
                message: format!("invalid effective Bench definition: {error}"),
            })?;
    validate_bench(id, &definition)?;
    Ok((definition, override_plan(overrides)))
}

fn resolve_bench_definition(
    declared_definition: &BenchDefinition,
    definition: &BenchDefinition,
    workspace_root: &Path,
) -> Result<ResolvedBenchDefinition, InferlabError> {
    match definition {
        BenchDefinition::Serving {
            request_source,
            session_source,
            agentic_source,
            seed,
            server_metrics,
            artifact_level,
            request_body,
            request_slo,
            cache,
            timeout_seconds,
            ..
        } => {
            let (source, prompt) = match (request_source, session_source, agentic_source) {
                (Some(request_source), None, None) => (
                    ResolvedBenchSource::Requests {
                        request_source: resolve_bench_request_source(
                            request_source,
                            workspace_root,
                        )?,
                    },
                    resolved_request_source_prompt(
                        declared_request_source(declared_definition),
                        request_source,
                    ),
                ),
                (None, Some(session_source), None) => (
                    ResolvedBenchSource::Sessions {
                        session_source: resolve_bench_session_source(session_source)?,
                    },
                    ResolvedBenchPrompt::from_definition(&BenchPrompt::ServerChat),
                ),
                (None, None, Some(agentic_source)) => (
                    ResolvedBenchSource::Agentic {
                        agentic_source: resolve_bench_agentic_source(agentic_source)?,
                    },
                    ResolvedBenchPrompt::from_definition(&BenchPrompt::ServerChat),
                ),
                _ => {
                    return Err(InferlabError::InvalidConfig {
                        message:
                            "resolved serving Bench requires exactly one request, session, or agentic source"
                                .to_owned(),
                    });
                }
            };
            let seed = match (&source, seed) {
                (_, Some(seed)) => *seed,
                (ResolvedBenchSource::Agentic { agentic_source }, None) => {
                    agentic_source.catalog.default_seed
                }
                (_, None) => 0,
            };
            Ok(ResolvedBenchDefinition {
                source,
                prompt,
                server_metrics: *server_metrics,
                artifact_level: *artifact_level,
                seed,
                request_body: request_body.clone(),
                request_slo: request_slo.clone(),
                timeout_seconds: *timeout_seconds,
                cache_start: cache.map_or(BenchCacheStart::Uncontrolled, |cache| cache.start),
            })
        }
        BenchDefinition::AdaptiveServing {
            request_source,
            seed,
            server_metrics,
            artifact_level,
            request_body,
            request_slo,
            cache,
            timeout_seconds,
            ..
        } => Ok(ResolvedBenchDefinition {
            source: ResolvedBenchSource::Requests {
                request_source: resolve_bench_request_source(request_source, workspace_root)?,
            },
            prompt: resolved_request_source_prompt(
                declared_request_source(declared_definition),
                request_source,
            ),
            server_metrics: *server_metrics,
            artifact_level: *artifact_level,
            seed: *seed,
            request_body: request_body.clone(),
            request_slo: request_slo.clone(),
            timeout_seconds: *timeout_seconds,
            cache_start: cache.map_or(BenchCacheStart::Uncontrolled, |cache| cache.start),
        }),
    }
}

fn resolve_bench_agentic_source(
    source: &BenchAgenticSource,
) -> Result<ResolvedBenchAgenticSource, InferlabError> {
    let resolved = bench_agentic_catalog::resolve(&source.dataset, &source.profile)?;
    Ok(ResolvedBenchAgenticSource {
        dataset: resolved.dataset,
        profile: resolved.profile,
        catalog: Box::new(BenchAgenticCatalog {
            repository: resolved.source.repository,
            revision: resolved.source.revision,
            filename: resolved.source.filename,
            sha256: resolved.source.sha256,
            cache_path: None,
            cache_state: None,
            trace_count: resolved.source.trace_count,
            approximate_bytes: resolved.source.approximate_bytes,
            license: resolved.source.license,
            source_format: resolved.source.source_format,
            aiperf_loader: resolved.source.aiperf_loader,
            materialization_identity: resolved.source.materialization_identity,
            scenario: resolved.policy.scenario,
            concurrency_semantics: resolved.policy.concurrency_semantics,
            replay_semantics: resolved.policy.replay_semantics,
            cache_bust: resolved.policy.cache_bust,
            trajectory_start_min: resolved.policy.trajectory_start_min,
            trajectory_start_max: resolved.policy.trajectory_start_max,
            global_idle_gap_cap_seconds: resolved.policy.global_idle_gap_cap_seconds,
            trace_idle_gap_cap_seconds: resolved.policy.trace_idle_gap_cap_seconds,
            cache_warmup_requests_per_lane: resolved.policy.cache_warmup_requests_per_lane,
            warmup_grace_seconds: resolved.policy.warmup_grace_seconds,
            dataset_configuration_timeout_seconds: resolved
                .policy
                .dataset_configuration_timeout_seconds,
            service_profile_configuration_timeout_seconds: resolved
                .policy
                .service_profile_configuration_timeout_seconds,
            default_duration_seconds: resolved.policy.default_duration_seconds,
            default_seed: resolved.policy.default_seed,
            minimum_duration_seconds: resolved.policy.minimum_duration_seconds,
            failure_threshold: resolved.policy.failure_threshold,
            dataset_entries: resolved.policy.dataset_entries,
            streaming: resolved.policy.streaming,
            ignore_eos: resolved.policy.ignore_eos,
            use_server_token_count: resolved.policy.use_server_token_count,
            gpu_telemetry: resolved.policy.gpu_telemetry,
            metric_slice_seconds: resolved.policy.metric_slice_seconds,
            stats_interval_seconds: resolved.policy.stats_interval_seconds,
            http_tcp_user_timeout_ms: resolved.policy.http_tcp_user_timeout_ms,
            realtime_metrics: resolved.policy.realtime_metrics,
            record_progress_stall_timeout_seconds: resolved
                .policy
                .record_progress_stall_timeout_seconds,
            required_artifacts: resolved.policy.required_artifacts,
            unavailable_dimensions: resolved.policy.unavailable_dimensions,
            inferencex_repository: resolved.qualification.inferencex_repository,
            inferencex_revision: resolved.qualification.inferencex_revision,
            inferencex_reference: resolved.qualification.inferencex_reference,
            aiperf_revision: resolved.qualification.aiperf_revision,
            aiperf_version: resolved.qualification.aiperf_version,
        }),
    })
}

fn declared_request_source(definition: &BenchDefinition) -> Option<&BenchRequestSource> {
    match definition {
        BenchDefinition::Serving { request_source, .. } => request_source.as_ref(),
        BenchDefinition::AdaptiveServing { request_source, .. } => Some(request_source),
    }
}

// The override round-trip serializes a defaulted prompt selection as its
// effective value, which the re-parse would read back as a declared one.
// Drop the re-materialized key when the workspace definition did not declare
// a prompt so the effective definition keeps the omitted-prompt semantics
// ([[RFC-0004:C-BENCH-PROMPT-AUTHORITY]]); an explicit prompt override
// re-adds the key afterwards.
fn remove_undeclared_prompt(value: &mut toml::Value, definition: &BenchDefinition) {
    let prompt_declared = match declared_request_source(definition) {
        Some(BenchRequestSource::Random { prompt, .. })
        | Some(BenchRequestSource::RandomMixture { prompt, .. })
        | Some(BenchRequestSource::Replay { prompt, .. }) => prompt.declared().is_some(),
        Some(BenchRequestSource::Dataset { .. }) | None => true,
    };
    if prompt_declared {
        return;
    }
    if let Some(request_source) = value
        .get_mut("request_source")
        .and_then(toml::Value::as_table_mut)
    {
        request_source.remove("prompt");
    }
}

fn resolved_request_source_prompt(
    declared_source: Option<&BenchRequestSource>,
    source: &BenchRequestSource,
) -> ResolvedBenchPrompt {
    let declared_prompt = match declared_source {
        Some(BenchRequestSource::Random { prompt, .. })
        | Some(BenchRequestSource::RandomMixture { prompt, .. })
        | Some(BenchRequestSource::Replay { prompt, .. }) => Some(prompt),
        Some(BenchRequestSource::Dataset { .. }) | None => None,
    };
    match source {
        BenchRequestSource::Random { prompt, .. }
        | BenchRequestSource::RandomMixture { prompt, .. }
        | BenchRequestSource::Replay { prompt, .. } => {
            ResolvedBenchPrompt::from_declared_and_effective(declared_prompt, prompt)
        }
        BenchRequestSource::Dataset { .. } => {
            ResolvedBenchPrompt::from_definition(&BenchPrompt::ServerChat)
        }
    }
}

fn resolve_bench_session_source(
    source: &BenchSessionSource,
) -> Result<ResolvedBenchSessionSource, InferlabError> {
    let resolved =
        bench_dataset_catalog::resolve_session(&source.dataset, source.profile.as_deref())?;
    let cache_path = dataset_cache_home()?
        .join("inferlab/datasets/sha256")
        .join(&resolved.sha256);
    let cache_state = if cache_path.is_file() {
        DatasetCacheState::Present
    } else {
        DatasetCacheState::Missing
    };
    Ok(ResolvedBenchSessionSource {
        dataset: source.dataset.clone(),
        profile: source.profile.clone(),
        max_input_tokens: source.max_input_tokens,
        output_tokens: source.output_tokens,
        output_stop: source.output_stop,
        inter_turn_delay_scale: source.inter_turn_delay_scale,
        max_inter_turn_delay_seconds: source.max_inter_turn_delay_seconds,
        catalog: Box::new(BenchSessionDatasetCatalog {
            dataset: resolved.dataset,
            profile: resolved.profile,
            source: resolved.source,
            upstream_identity: resolved.upstream_identity,
            url: resolved.url,
            sha256: resolved.sha256,
            source_format: resolved.source_format,
            configuration: resolved.configuration,
            split: resolved.split,
            filter: resolved.filter.map(|filter| BenchDatasetFilter {
                field: filter.field,
                value: filter.value,
            }),
            license: resolved.license,
            cache_path,
            cache_state,
            materialization_identity: resolved.materialization_identity,
            provides_output_targets: resolved.provides_output_targets,
        }),
    })
}

fn resolve_bench_request_source(
    source: &BenchRequestSource,
    workspace_root: &Path,
) -> Result<ResolvedBenchRequestSource, InferlabError> {
    match source {
        BenchRequestSource::Random {
            prompt: _,
            input_tokens,
            output_tokens,
            output_stop,
            prefix_sharing,
            shared_system_content,
            corpus,
            images,
        } => Ok(ResolvedBenchRequestSource::Random {
            input_tokens: input_tokens.clone(),
            output_tokens: output_tokens.clone(),
            output_stop: *output_stop,
            prefix_sharing: prefix_sharing.clone(),
            shared_system_content: shared_system_content.clone(),
            // The corpus token length is tokenizer-owned and stays
            // unresolved at plan time; the declared local bytes are read here
            // so a missing or altered corpus fails before anything launches
            // ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]).
            corpus: corpus
                .as_ref()
                .map(|corpus| {
                    let resolved_path = workspace_root.join(&corpus.path);
                    let observed_sha256 = crate::digest::hash_file(&resolved_path)?;
                    require_declared_digest(
                        &resolved_path,
                        corpus.expected_sha256.as_deref(),
                        &observed_sha256,
                    )?;
                    Ok::<_, InferlabError>(ResolvedBenchCorpus {
                        path: corpus.path.clone(),
                        expected_sha256: corpus.expected_sha256.clone(),
                        resolved_path,
                        observed_sha256: Some(observed_sha256),
                    })
                })
                .transpose()?,
            images: images
                .as_ref()
                .map(|images| {
                    let source = images
                        .source
                        .as_ref()
                        .map(|source| {
                            let resolved_path = workspace_root.join(&source.path);
                            let observed_sha256 =
                                crate::digest::hash_directory_entries(&resolved_path)?;
                            require_declared_digest(
                                &resolved_path,
                                source.expected_sha256.as_deref(),
                                &observed_sha256,
                            )?;
                            Ok::<_, InferlabError>(ResolvedBenchImageSource {
                                path: source.path.clone(),
                                resolved_path,
                                expected_sha256: source.expected_sha256.clone(),
                                observed_sha256: Some(observed_sha256),
                                sampling: source.sampling,
                            })
                        })
                        .transpose()?;
                    Ok::<_, InferlabError>(ResolvedBenchImages {
                        width: images.width,
                        height: images.height,
                        count: images.count,
                        source,
                    })
                })
                .transpose()?,
        }),
        BenchRequestSource::RandomMixture {
            prompt: _,
            shapes,
            output_stop,
            prefix_sharing,
            images: _,
        } => {
            let total_weight = shapes.iter().try_fold(0_u64, |total, shape| {
                total.checked_add(u64::from(shape.weight)).ok_or_else(|| {
                    InferlabError::InvalidConfig {
                        message:
                            "resolved Bench random_mixture total weight exceeds the supported unsigned 64-bit range"
                                .to_owned(),
                    }
                })
            })?;
            Ok(ResolvedBenchRequestSource::RandomMixture {
                shapes: shapes
                    .iter()
                    .map(|shape| ResolvedBenchRandomShape {
                        input_tokens: shape.input_tokens,
                        output_tokens: shape.output_tokens,
                        weight: shape.weight,
                    })
                    .collect(),
                total_weight,
                output_stop: *output_stop,
                prefix_sharing: prefix_sharing.clone(),
            })
        }
        BenchRequestSource::Dataset {
            dataset,
            profile,
            max_input_tokens,
            output_tokens,
            output_stop,
            images: _,
        } => {
            let resolved = bench_dataset_catalog::resolve(dataset, profile.as_deref())?;
            let cache_path = dataset_cache_home()?
                .join("inferlab/datasets/sha256")
                .join(&resolved.sha256);
            let cache_state = if cache_path.is_file() {
                DatasetCacheState::Present
            } else {
                DatasetCacheState::Missing
            };
            Ok(ResolvedBenchRequestSource::Dataset {
                dataset: dataset.clone(),
                profile: profile.clone(),
                max_input_tokens: *max_input_tokens,
                output_tokens: *output_tokens,
                output_stop: *output_stop,
                catalog: Box::new(BenchDatasetCatalog {
                    dataset: resolved.dataset,
                    profile: resolved.profile,
                    source: resolved.source,
                    upstream_identity: resolved.upstream_identity,
                    url: resolved.url,
                    aiperf_dataset: resolved.aiperf_dataset,
                    sha256: resolved.sha256,
                    source_format: resolved.source_format,
                    aiperf_format: resolved.aiperf_format,
                    configuration: resolved.configuration,
                    split: resolved.split,
                    filter: resolved.filter.map(|filter| BenchDatasetFilter {
                        field: filter.field,
                        value: filter.value,
                    }),
                    license: resolved.license,
                    cache_path,
                    cache_state,
                    materialization_identity: resolved.materialization_identity,
                    provides_output_targets: resolved.provides_output_targets,
                }),
            })
        }
        BenchRequestSource::Replay {
            path,
            expected_sha256,
            prompt: _,
            prefix_sharing,
            images: _,
        } => {
            let resolved_path = workspace_root.join(path);
            let observation = observe_replay_population(&resolved_path)?;
            require_declared_digest(
                &resolved_path,
                expected_sha256.as_deref(),
                &observation.sha256,
            )?;
            Ok(ResolvedBenchRequestSource::Replay {
                path: path.clone(),
                expected_sha256: expected_sha256.clone(),
                prefix_sharing: prefix_sharing.clone(),
                resolved_path,
                observed_sha256: Some(observation.sha256),
                observed_entries: observation.entries,
                observed_tpot_applicability: observation.tpot_applicability,
            })
        }
    }
}

/// A declared local source whose observed digest differs from its declared
/// one fails resolution, before any process launches
/// ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]).
fn require_declared_digest(
    path: &Path,
    expected: Option<&str>,
    observed: &str,
) -> Result<(), InferlabError> {
    match expected {
        Some(expected) if expected != observed => Err(InferlabError::DatasetDigest {
            path: path.to_path_buf(),
            expected: expected.to_owned(),
            observed: observed.to_owned(),
        }),
        _ => Ok(()),
    }
}

/// File facts observed while resolving a replay source. A missing or
/// unreadable file fails resolution; a malformed file yields absent entry
/// facts, and preparation owns its typed failure
/// ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]).
struct ReplayObservation {
    sha256: String,
    entries: Option<u32>,
    tpot_applicability: Option<BenchTpotApplicability>,
}

fn observe_replay_population(resolved_path: &Path) -> Result<ReplayObservation, InferlabError> {
    let bytes = std::fs::read(resolved_path).map_err(|source| InferlabError::Read {
        path: resolved_path.to_path_buf(),
        source,
    })?;
    let sha256 = base16ct::lower::encode_string(&Sha256::digest(&bytes));
    let mut entries = 0_u32;
    let mut saw_output_one = false;
    let mut saw_output_many = false;
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        entries = entries
            .checked_add(1)
            .ok_or_else(|| InferlabError::InvalidConfig {
                message: format!(
                    "replay population {} exceeds the supported entry count",
                    resolved_path.display()
                ),
            })?;
        let Ok(entry) = serde_json::from_slice::<serde_json::Value>(line) else {
            // A malformed entry fails preparation with the runner's typed
            // error; resolution only records the byte digest.
            return Ok(ReplayObservation {
                sha256: sha256.clone(),
                entries: None,
                tpot_applicability: None,
            });
        };
        match entry
            .get("output_length")
            .and_then(serde_json::Value::as_u64)
        {
            Some(1) => saw_output_one = true,
            Some(output) if output >= 2 => saw_output_many = true,
            _ => {
                return Ok(ReplayObservation {
                    sha256: sha256.clone(),
                    entries: None,
                    tpot_applicability: None,
                });
            }
        }
    }
    if saw_output_one && saw_output_many {
        return Err(InferlabError::InvalidConfig {
            message: format!(
                "replay population {} must not mix TPOT-inapplicable (output one) and TPOT-applicable (output at least two) entries",
                resolved_path.display()
            ),
        });
    }
    Ok(ReplayObservation {
        sha256,
        entries: Some(entries),
        tpot_applicability: Some(if saw_output_many {
            BenchTpotApplicability::Applicable
        } else {
            BenchTpotApplicability::Inapplicable
        }),
    })
}

fn resolve_bench_slo_policy(
    definition: &BenchDefinition,
) -> Result<ResolvedBenchSloPolicy, InferlabError> {
    let (aggregate, request) = match definition {
        BenchDefinition::Serving {
            aggregate_slos,
            request_slo,
            ..
        }
        | BenchDefinition::AdaptiveServing {
            aggregate_slos,
            request_slo,
            ..
        } => (aggregate_slos, request_slo),
    };
    Ok(ResolvedBenchSloPolicy {
        aggregate: aggregate
            .iter()
            .map(resolve_aggregate_slo)
            .collect::<Result<Vec<_>, _>>()?,
        request: request.clone(),
    })
}

fn resolve_aggregate_slo(slo: &AggregateSlo) -> Result<ResolvedAggregateSlo, InferlabError> {
    let metric = slo.metric;
    let bound = match (slo.at_most, slo.at_least) {
        (Some(value), None) => AggregateSloBound::AtMost(value),
        (None, Some(value)) => AggregateSloBound::AtLeast(value),
        _ => {
            return Err(InferlabError::InvalidConfig {
                message: format!(
                    "resolved Bench metric {:?} has no unique SLO bound",
                    metric.name()
                ),
            });
        }
    };
    Ok(ResolvedAggregateSlo { metric, bound })
}

fn dataset_cache_home() -> Result<PathBuf, InferlabError> {
    if let Some(path) = std::env::var_os("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(path));
    }
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join(".cache"))
        .ok_or_else(|| InferlabError::InvalidConfig {
            message: "neither XDG_CACHE_HOME nor HOME is set for the dataset cache".to_owned(),
        })
}

pub(crate) use execution::resolved_request_count;
use execution::{required_population_count, resolve_bench_execution};
#[cfg(test)]
mod tests {
    use super::{
        ResolvedBenchPrompt, ResolvedBenchRequestSource, apply_bench_overrides,
        required_population_count, resolve_bench_definition, resolve_bench_execution,
        resolve_bench_request_source,
    };
    use crate::toml_override::InvocationOverride;
    use crate::workload::domain::{
        BenchPromptRoute, BenchRenderingAuthority, BenchRequestRepresentation, ResolvedBenchCorpus,
        ResolvedBenchImageSource, ResolvedBenchImages, ResolvedBenchSource,
    };
    use crate::workspace::{
        BenchDefinition, BenchOutputStop, BenchPrefixLength, BenchPrompt, BenchPromptSelection,
        BenchRandomShape, BenchRequestSource, BenchTokenSelector, BenchTpotApplicability,
        validate_bench,
    };
    use sha2::Digest;
    use std::path::Path;

    #[test]
    fn synthetic_request_sources_resolve_effective_prefix_and_total_weight()
    -> Result<(), Box<dyn std::error::Error>> {
        let prefix = resolve_bench_request_source(
            &BenchRequestSource::Random {
                prompt: BenchPromptSelection::explicit(BenchPrompt::Flat),
                input_tokens: BenchTokenSelector::Fixed(8000),
                output_tokens: BenchTokenSelector::Fixed(1000),
                output_stop: BenchOutputStop::Length,
                prefix_sharing: Some(
                    BenchPrefixLength::Ratio {
                        shared_prefix_ratio: 0.75,
                    }
                    .into(),
                ),
                shared_system_content: None,
                corpus: None,
                images: None,
            },
            Path::new("/workspace"),
        )?;
        let mixture = resolve_bench_request_source(
            &BenchRequestSource::RandomMixture {
                prompt: BenchPromptSelection::explicit(BenchPrompt::ServerChat),
                output_stop: BenchOutputStop::Length,
                shapes: vec![
                    BenchRandomShape {
                        input_tokens: 1024,
                        output_tokens: 128,
                        weight: 7,
                    },
                    BenchRandomShape {
                        input_tokens: 8192,
                        output_tokens: 1024,
                        weight: 3,
                    },
                ],
                prefix_sharing: None,
                images: None,
            },
            Path::new("/workspace"),
        )?;
        let prompt = ResolvedBenchPrompt::from_definition(&BenchPrompt::Flat);

        assert!(matches!(
            prompt,
            ResolvedBenchPrompt {
                declared: None,
                definition: BenchPrompt::Flat,
                request_representation: BenchRequestRepresentation::FlatPrompt,
                route: BenchPromptRoute::Completions,
                rendering_authority: BenchRenderingAuthority::LocalFlat,
            }
        ));
        assert!(matches!(
            prefix,
            ResolvedBenchRequestSource::Random {
                prefix_sharing: Some(sharing),
                ..
            } if sharing.shared_prefix_ratio == Some(0.75)
        ));
        assert!(matches!(
            mixture,
            ResolvedBenchRequestSource::RandomMixture {
                total_weight: 10,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn linear_session_definition_resolves_session_counts_and_delay_controls()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
session_source = { dataset = "sharegpt", max_input_tokens = 8192, inter_turn_delay_scale = 0.25, max_inter_turn_delay_seconds = 3.0 }
concurrency = [2, 4]
sessions_per_concurrency = 3
warmup_sessions_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("agentic", &definition)?;
        let resolved = serde_json::to_value(resolve_bench_definition(
            &definition,
            &definition,
            Path::new("/workspace"),
        )?)?;
        assert_eq!(resolved["session_source"]["dataset"], "sharegpt");
        assert_eq!(resolved["session_source"]["inter_turn_delay_scale"], 0.25);
        assert_eq!(
            resolved["session_source"]["max_inter_turn_delay_seconds"],
            3.0
        );

        let execution_plan = resolve_bench_execution("agentic", &definition)?;
        assert_eq!(required_population_count("agentic", &execution_plan)?, 17);
        let execution = serde_json::to_value(execution_plan)?;
        assert_eq!(execution["cases"][0]["session_count"], 6);
        assert_eq!(execution["cases"][0]["warmup_session_count"], 2);
        assert_eq!(execution["cases"][1]["session_count"], 12);
        assert_eq!(execution["cases"][1]["warmup_session_count"], 4);
        Ok(())
    }

    #[test]
    fn agentic_definition_resolves_profile_defaults_and_catalog_policy()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
agentic_source = { dataset = "semianalysis_agentx_062126_256k", profile = "inferencex" }
concurrency = [2]
timeout_seconds = 3600
"#,
        )?;

        validate_bench("agentx", &definition)?;
        let resolved = serde_json::to_value(resolve_bench_definition(
            &definition,
            &definition,
            Path::new("/workspace"),
        )?)?;
        assert_eq!(
            resolved["agentic_source"]["catalog"]["revision"],
            "8fecd2fc56694469f758f0afbbb6335ad3043740"
        );
        assert_eq!(resolved["agentic_source"]["catalog"]["scenario"], "agentx");
        assert_eq!(
            resolved["seed"], resolved["agentic_source"]["catalog"]["default_seed"],
            "an omitted agentic seed resolves to the profile default"
        );

        let execution = serde_json::to_value(resolve_bench_execution("agentx", &definition)?)?;
        assert_eq!(execution["cases"][0]["duration_seconds"], 3600);
        assert_eq!(execution["cases"][0]["load_shape"]["concurrency"], 2);
        assert_eq!(
            required_population_count("agentx", &resolve_bench_execution("agentx", &definition)?)?,
            0
        );
        Ok(())
    }

    #[test]
    fn linear_session_overrides_change_delay_controls_without_replacing_the_source()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
session_source = { dataset = "sharegpt", max_input_tokens = 8192 }
concurrency = [1]
sessions_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        let delays = InvocationOverride::parse_all(&[
            "session_source.inter_turn_delay_scale=0.0".to_owned(),
            "session_source.max_inter_turn_delay_seconds=1.5".to_owned(),
        ])?;

        let (effective, _) = apply_bench_overrides("agentic", definition.clone(), &delays)?;
        let BenchDefinition::Serving {
            session_source: Some(source),
            ..
        } = effective
        else {
            return Err(std::io::Error::other("session source boundary changed").into());
        };
        assert_eq!(source.inter_turn_delay_scale, 0.0);
        assert_eq!(source.max_inter_turn_delay_seconds, Some(1.5));

        let replacement =
            InvocationOverride::parse_all(&["session_source.dataset=\"speed_bench\"".to_owned()])?;
        let error = apply_bench_overrides("agentic", definition, &replacement)
            .err()
            .ok_or("session source replacement unexpectedly succeeded")?;
        assert!(
            error
                .to_string()
                .contains("may change only its inter-turn delay controls")
        );
        Ok(())
    }

    #[test]
    fn replay_source_resolves_observed_file_facts() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let population = workspace.path().join("populations/x.jsonl");
        std::fs::create_dir_all(population.parent().ok_or("population has no parent")?)?;
        std::fs::write(
            &population,
            concat!(
                "{\"session_id\":\"inferlab-00000000\",\"text_input\":\"a b\",\"output_length\":8}\n",
                "{\"session_id\":\"inferlab-00000001\",\"text_input\":\"c d\",\"output_length\":16}\n",
            ),
        )?;
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "replay", path = "populations/x.jsonl", prompt = { kind = "flat" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("replay", &definition)?;
        let resolved = resolve_bench_definition(&definition, &definition, workspace.path())?;
        let ResolvedBenchSource::Requests {
            request_source:
                ResolvedBenchRequestSource::Replay {
                    path,
                    resolved_path,
                    observed_sha256: Some(observed_sha256),
                    observed_entries: Some(2),
                    observed_tpot_applicability: Some(BenchTpotApplicability::Applicable),
                    ..
                },
        } = &resolved.source
        else {
            return Err(std::io::Error::other("replay source did not resolve").into());
        };
        assert_eq!(path, "populations/x.jsonl");
        assert_eq!(resolved_path, &population);
        let expected =
            base16ct::lower::encode_string(&sha2::Sha256::digest(std::fs::read(&population)?));
        assert_eq!(observed_sha256, &expected);
        assert_eq!(resolved.prompt.definition, BenchPrompt::Flat);
        Ok(())
    }

    #[test]
    fn replay_resolution_fails_for_a_missing_file() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "replay", path = "populations/missing.jsonl", prompt = { kind = "flat" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        let Err(error) = resolve_bench_definition(&definition, &definition, workspace.path())
        else {
            return Err(std::io::Error::other("a missing replay file resolved").into());
        };
        assert!(
            error.to_string().contains("populations/missing.jsonl"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn replay_resolution_rejects_mixed_tpot_classes() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        std::fs::write(
            workspace.path().join("mixed.jsonl"),
            concat!(
                "{\"session_id\":\"inferlab-00000000\",\"text_input\":\"a b\",\"output_length\":1}\n",
                "{\"session_id\":\"inferlab-00000001\",\"text_input\":\"c d\",\"output_length\":2}\n",
            ),
        )?;
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "replay", path = "mixed.jsonl", prompt = { kind = "flat" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("replay", &definition)?;
        let error = resolve_bench_definition(&definition, &definition, workspace.path())
            .err()
            .ok_or("mixed replay population was accepted")?;
        assert!(error.to_string().contains("TPOT"), "{error}");
        Ok(())
    }

    #[test]
    fn replay_overrides_cannot_change_path_or_expected_digest()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "replay", path = "populations/x.jsonl", prompt = { kind = "flat" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        for override_text in [
            "request_source.path=\"populations/y.jsonl\"",
            "request_source.expected_sha256=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
        ] {
            let overrides = InvocationOverride::parse_all(&[override_text.to_owned()])?;
            let error = apply_bench_overrides("replay", definition.clone(), &overrides)
                .err()
                .ok_or("replay source identity override unexpectedly succeeded")?;
            assert!(
                error.to_string().contains(
                    "cannot change request_source.path or request_source.expected_sha256"
                ),
                "{error}"
            );
        }
        // Other replay fields remain ordinary override targets.
        let overrides = InvocationOverride::parse_all(&[
            "request_source.prefix_sharing={ shared_prefix_tokens = 4 }".to_owned(),
        ])?;
        let (effective, _) = apply_bench_overrides("replay", definition, &overrides)?;
        let BenchDefinition::Serving {
            request_source:
                Some(BenchRequestSource::Replay {
                    prefix_sharing: Some(sharing),
                    ..
                }),
            ..
        } = effective
        else {
            return Err(std::io::Error::other("replay prefix override did not apply").into());
        };
        if sharing.shared_prefix_tokens != Some(4) {
            return Err(std::io::Error::other("replay prefix override did not apply").into());
        }
        Ok(())
    }

    #[test]
    fn random_corpus_resolves_observed_digest_and_observes_absent_files()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let corpus = workspace.path().join("corpus/shakespeare.txt");
        std::fs::create_dir_all(corpus.parent().ok_or("corpus has no parent")?)?;
        std::fs::write(&corpus, "to be or not to be\n")?;
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, corpus = { path = "corpus/shakespeare.txt" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("corpus", &definition)?;
        let resolved = resolve_bench_definition(&definition, &definition, workspace.path())?;
        let ResolvedBenchSource::Requests {
            request_source:
                ResolvedBenchRequestSource::Random {
                    corpus:
                        Some(ResolvedBenchCorpus {
                            path,
                            resolved_path,
                            observed_sha256: Some(observed_sha256),
                            ..
                        }),
                    ..
                },
        } = &resolved.source
        else {
            return Err(std::io::Error::other("random corpus did not resolve").into());
        };
        assert_eq!(path, "corpus/shakespeare.txt");
        assert_eq!(resolved_path, &corpus);
        let expected =
            base16ct::lower::encode_string(&sha2::Sha256::digest(std::fs::read(&corpus)?));
        assert_eq!(observed_sha256, &expected);

        let missing = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, corpus = { path = "corpus/missing.txt" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        validate_bench("corpus-missing", &missing)?;
        // A missing corpus fails resolution, before any process launches
        // ([[RFC-0004:C-BENCH-REQUEST-SOURCES]]).
        let Err(error) = resolve_bench_definition(&missing, &missing, workspace.path()) else {
            return Err(std::io::Error::other("a missing corpus resolved").into());
        };
        assert!(error.to_string().contains("corpus/missing.txt"), "{error}");
        Ok(())
    }

    #[test]
    fn corpus_overrides_cannot_change_path_or_expected_digest()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, corpus = { path = "corpus/x.txt" } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        for override_text in [
            "request_source.corpus.path=\"corpus/y.txt\"",
            "request_source.corpus.expected_sha256=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            "request_source.corpus={ path = \"corpus/y.txt\" }",
        ] {
            let overrides = InvocationOverride::parse_all(&[override_text.to_owned()])?;
            let error = apply_bench_overrides("corpus", definition.clone(), &overrides)
                .err()
                .ok_or("corpus identity override unexpectedly succeeded")?;
            assert!(
                error.to_string().contains(
                    "cannot change request_source.corpus.path or request_source.corpus.expected_sha256"
                ),
                "{error}"
            );
        }
        // Other random fields remain ordinary override targets.
        let overrides =
            InvocationOverride::parse_all(&["request_source.input_tokens=16".to_owned()])?;
        let (effective, _) = apply_bench_overrides("corpus", definition, &overrides)?;
        let BenchDefinition::Serving {
            request_source:
                Some(BenchRequestSource::Random {
                    input_tokens: BenchTokenSelector::Fixed(16),
                    ..
                }),
            ..
        } = effective
        else {
            return Err(std::io::Error::other("corpus input override did not apply").into());
        };
        Ok(())
    }

    #[test]
    fn random_images_resolve_observed_digest_and_reject_missing_directories()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = tempfile::tempdir()?;
        let pool = workspace.path().join("images/pool");
        std::fs::create_dir_all(&pool)?;
        std::fs::write(pool.join("alpha.png"), b"alpha")?;
        std::fs::write(pool.join("beta.png"), b"beta")?;
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, images = { width = 512, height = 384, count = 2, source = { path = "images/pool" } } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("images", &definition)?;
        let resolved = resolve_bench_definition(&definition, &definition, workspace.path())?;
        let ResolvedBenchSource::Requests {
            request_source:
                ResolvedBenchRequestSource::Random {
                    images:
                        Some(ResolvedBenchImages {
                            width: 512,
                            height: 384,
                            count: 2,
                            source:
                                Some(ResolvedBenchImageSource {
                                    path,
                                    resolved_path,
                                    observed_sha256: Some(observed_sha256),
                                    sampling: crate::workspace::BenchImageSampling::ShuffleCycle,
                                    ..
                                }),
                        }),
                    ..
                },
        } = &resolved.source
        else {
            return Err(std::io::Error::other("random images did not resolve").into());
        };
        assert_eq!(path, "images/pool");
        assert_eq!(resolved_path, &pool);
        assert_eq!(
            observed_sha256,
            &crate::digest::hash_directory_entries(&pool)?
        );
        // The omitted prompt resolves to the server_chat authority.
        assert_eq!(resolved.prompt.definition, BenchPrompt::ServerChat);
        assert_eq!(resolved.prompt.declared, None);

        let missing = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, images = { width = 512, height = 384, source = { path = "images/missing" } } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        validate_bench("images-missing", &missing)?;
        let Err(error) = resolve_bench_definition(&missing, &missing, workspace.path()) else {
            return Err(std::io::Error::other("a missing image directory resolved").into());
        };
        assert!(error.to_string().contains("images/missing"), "{error}");
        Ok(())
    }

    #[test]
    fn images_overrides_cannot_change_the_source_identity() -> Result<(), Box<dyn std::error::Error>>
    {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, images = { width = 512, height = 384, count = 2, source = { path = "images/pool" } } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        for override_text in [
            "request_source.images.source.path=\"images/other\"",
            "request_source.images.source.expected_sha256=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            "request_source.images.source.sampling=\"sequential-cycle\"",
            "request_source.images.source={ path = \"images/other\" }",
            // The whole-table spelling arrives as one item and must not slip
            // a new source identity past the guard.
            "request_source.images={ width = 256, height = 384, source = { path = \"images/other\" } }",
        ] {
            let overrides = InvocationOverride::parse_all(&[override_text.to_owned()])?;
            let error = apply_bench_overrides("images", definition.clone(), &overrides)
                .err()
                .ok_or("image source identity override unexpectedly succeeded")?;
            assert!(
                error
                    .to_string()
                    .contains("cannot change request_source.images.source"),
                "{error}"
            );
        }
        // Dimensions and count remain ordinary override targets.
        let overrides = InvocationOverride::parse_all(&[
            "request_source.images.width=256".to_owned(),
            "request_source.images.count=3".to_owned(),
        ])?;
        let (effective, _) = apply_bench_overrides("images", definition, &overrides)?;
        let BenchDefinition::Serving {
            request_source:
                Some(BenchRequestSource::Random {
                    images:
                        Some(crate::workspace::BenchImagesDeclaration {
                            width: 256,
                            count: 3,
                            ..
                        }),
                    ..
                }),
            ..
        } = effective
        else {
            return Err(std::io::Error::other("image dimension overrides did not apply").into());
        };
        Ok(())
    }

    fn random_prompt(
        definition: &BenchDefinition,
    ) -> Result<&crate::workspace::BenchPromptSelection, std::io::Error> {
        match definition {
            BenchDefinition::Serving {
                request_source: Some(BenchRequestSource::Random { prompt, .. }),
                ..
            } => Ok(prompt),
            _ => Err(std::io::Error::other("expected a random request source")),
        }
    }

    #[test]
    fn undeclared_prompt_survives_the_override_round_trip_with_images()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2, images = { width = 512, height = 384 } }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        // Even an empty override list round-trips the definition through TOML;
        // the omitted prompt must not come back as a declared flat authority
        // (which the images validation would reject), and it stays server_chat.
        for overrides in [vec![], vec!["request_source.input_tokens=16".to_owned()]] {
            let (effective, _) = apply_bench_overrides(
                "images",
                definition.clone(),
                &InvocationOverride::parse_all(&overrides)?,
            )?;
            let prompt = random_prompt(&effective)?;
            assert_eq!(prompt.declared(), None);
            assert_eq!(prompt.effective(), &BenchPrompt::ServerChat);
        }
        Ok(())
    }

    #[test]
    fn images_added_by_override_settle_an_omitted_prompt_to_server_chat()
    -> Result<(), Box<dyn std::error::Error>> {
        let definition = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 8, output_tokens = 2 }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        assert_eq!(random_prompt(&definition)?.effective(), &BenchPrompt::Flat);
        let (effective, _) = apply_bench_overrides(
            "images",
            definition,
            &InvocationOverride::parse_all(&[
                "request_source.images={ width = 64, height = 64 }".to_owned()
            ])?,
        )?;
        let prompt = random_prompt(&effective)?;
        assert_eq!(prompt.declared(), None);
        assert_eq!(prompt.effective(), &BenchPrompt::ServerChat);
        Ok(())
    }

    #[test]
    fn artifact_level_defaults_to_diagnostic_and_preserves_an_explicit_level()
    -> Result<(), Box<dyn std::error::Error>> {
        let defaulted = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
request_source = { kind = "random", input_tokens = 128, output_tokens = 32 }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        let explicit = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
artifact_level = "performance"
request_source = { kind = "random", input_tokens = 128, output_tokens = 32 }
concurrency = [1]
prompts_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;

        validate_bench("defaulted", &defaulted)?;
        validate_bench("explicit", &explicit)?;
        let defaulted = serde_json::to_value(resolve_bench_definition(
            &defaulted,
            &defaulted,
            Path::new("/workspace"),
        )?)?;
        let explicit = serde_json::to_value(resolve_bench_definition(
            &explicit,
            &explicit,
            Path::new("/workspace"),
        )?)?;
        assert_eq!(defaulted["artifact_level"], "diagnostic");
        assert_eq!(explicit["artifact_level"], "performance");
        Ok(())
    }

    #[test]
    fn performance_artifact_level_remains_valid_for_session_and_agentic_sources()
    -> Result<(), Box<dyn std::error::Error>> {
        let session = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
artifact_level = "performance"
session_source = { dataset = "sharegpt", max_input_tokens = 8192 }
concurrency = [1]
sessions_per_concurrency = 1
timeout_seconds = 60
"#,
        )?;
        let agentic = toml::from_str::<BenchDefinition>(
            r#"
kind = "serving"
artifact_level = "performance"
agentic_source = { dataset = "semianalysis_agentx_062126_256k", profile = "inferencex" }
concurrency = [2]
timeout_seconds = 3600
"#,
        )?;

        validate_bench("session", &session)?;
        validate_bench("agentic", &agentic)?;
        assert_eq!(
            serde_json::to_value(resolve_bench_definition(
                &session,
                &session,
                Path::new("/workspace")
            )?)?["artifact_level"],
            "performance"
        );
        assert_eq!(
            serde_json::to_value(resolve_bench_definition(
                &agentic,
                &agentic,
                Path::new("/workspace")
            )?)?["artifact_level"],
            "performance"
        );
        Ok(())
    }

    #[test]
    fn output_stop_defaults_to_length_and_is_rejected_on_replay()
    -> Result<(), Box<dyn std::error::Error>> {
        let parse = |source: &str| {
            toml::from_str::<BenchDefinition>(&format!(
                "kind = \"serving\"\nrequest_source = {source}\nconcurrency = [1]\nprompts_per_concurrency = 1\ntimeout_seconds = 60\n"
            ))
        };
        let omitted = parse(r#"{ kind = "random", input_tokens = 8, output_tokens = 4 }"#)?;
        let canonical = serde_json::to_value(&omitted)?;
        assert_eq!(canonical["request_source"]["output_stop"], "length");

        let eos = parse(
            r#"{ kind = "random", input_tokens = 8, output_tokens = 4, output_stop = "eos" }"#,
        )?;
        let resolved = resolve_bench_definition(&eos, &eos, Path::new("/workspace"))?;
        let ResolvedBenchSource::Requests { request_source } = &resolved.source else {
            return Err("random source did not resolve to requests".into());
        };
        let wire = serde_json::to_value(super::super::super::wire::bench_request_source_input(
            request_source,
        )?)?;
        assert_eq!(wire["output_stop"], "eos");

        let replay = parse(
            r#"{ kind = "replay", path = "p.jsonl", prompt = { kind = "flat" }, output_stop = "eos" }"#,
        );
        assert!(
            replay.is_err_and(|error| error.to_string().contains("output_stop")),
            "a replay source carries its stop controls in the replayed entries"
        );
        Ok(())
    }
}
