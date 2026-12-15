use super::domain::{
    BenchAgenticCatalog, BenchDatasetCatalog, BenchPopulation, BenchPromptRoute,
    BenchRenderingAuthority, BenchRequestRepresentation, DatasetCacheState, MeasurementModel,
    ResolvedBenchAgenticSource, ResolvedBenchDefinition, ResolvedBenchImages, ResolvedBenchPrompt,
    ResolvedBenchRequestSource, ResolvedBenchSessionSource, ResolvedBenchSource, WorkloadEndpoint,
    WorkloadEndpointProtocol,
};
use crate::InferlabError;
use crate::adapter::project_setting_values;
use crate::toolchain::BundledEvalTask;
use crate::workspace::{
    BenchArtifactLevel, BenchCacheStart, BenchOutputStop, BenchPrefixLength, BenchPrefixSharing,
    BenchPrompt, BenchSharedSystemContent, BenchTokenSelector, EvalDefinition, EvalPrompt,
    EvalTaskSource, RequestSlo, effective_lm_eval_base_seed,
};
use inferlab_protocol::{
    BenchAgenticCatalogInput, BenchAgenticSourceInput, BenchArtifactLevelInput,
    BenchCacheStartInput, BenchCorpusInput, BenchDatasetCacheState, BenchDatasetCatalogInput,
    BenchDatasetFilterInput, BenchDefinitionInput, BenchInclusiveUniformInput,
    BenchOutputStopInput, BenchPopulationInput, BenchPrefixSharingInput, BenchPromptInput,
    BenchPromptRouteInput, BenchRandomShapeInput, BenchRenderingAuthorityInput,
    BenchRequestRepresentationInput, BenchRequestSloInput, BenchRequestSourceInput,
    BenchSessionDatasetCatalogInput, BenchSessionSourceInput, BenchSessionTemplateInput,
    BenchSharedSystemContentInput, BenchTokenDistributionKindInput, BenchTokenSelectorInput,
    ClientEndpointInput, EndpointProtocol, EvalDefinitionInput, EvalPromptInput,
    EvalTaskSourceInput, MeasurementModelInput, ServerMetricsEndpointInput, SettingValue,
};
use std::collections::BTreeMap;

pub(super) fn endpoint_input(endpoint: &WorkloadEndpoint) -> ClientEndpointInput {
    ClientEndpointInput {
        protocol: match endpoint.protocol {
            WorkloadEndpointProtocol::Http => EndpointProtocol::Http,
        },
        host: endpoint.host.clone(),
        port: endpoint.port,
        completions_path: endpoint.completions_path.clone(),
        chat_completions_path: endpoint.chat_completions_path.clone(),
        server_metrics: endpoint.server_metrics.as_ref().map(|metrics| {
            ServerMetricsEndpointInput {
                path: metrics.path.clone(),
                port_name: metrics.port_name.clone(),
                url: metrics.url.clone(),
            }
        }),
        prompt_cache_read_zero_representation: endpoint.prompt_cache_read_zero_representation,
    }
}

pub(super) fn model_input(model: &MeasurementModel) -> MeasurementModelInput {
    MeasurementModelInput {
        locator: model.locator.clone(),
        served_name: model.served_name.clone(),
    }
}

struct BenchSourceInputs {
    request: Option<BenchRequestSourceInput>,
    session: Option<BenchSessionSourceInput>,
    agentic: Option<BenchAgenticSourceInput>,
}

fn bench_source_inputs(
    definition: &ResolvedBenchDefinition,
) -> Result<BenchSourceInputs, InferlabError> {
    match &definition.source {
        ResolvedBenchSource::Requests { request_source } => Ok(BenchSourceInputs {
            request: Some(bench_request_source_input(request_source)?),
            session: None,
            agentic: None,
        }),
        ResolvedBenchSource::Sessions { session_source } => Ok(BenchSourceInputs {
            request: None,
            session: Some(bench_session_source_input(session_source)),
            agentic: None,
        }),
        ResolvedBenchSource::Agentic { agentic_source } => Ok(BenchSourceInputs {
            request: None,
            session: None,
            agentic: Some(bench_agentic_source_input(agentic_source)),
        }),
    }
}

pub(super) fn bench_population_source_inputs(
    definition: &ResolvedBenchDefinition,
) -> Result<
    (
        Option<BenchRequestSourceInput>,
        Option<BenchSessionSourceInput>,
    ),
    InferlabError,
> {
    let sources = bench_source_inputs(definition)?;
    if sources.agentic.is_some() {
        return Err(InferlabError::InvalidConfig {
            message: "agentic sources are materialized by AIPerf and have no InferLab population preparation request"
                .to_owned(),
        });
    }
    Ok((sources.request, sources.session))
}

pub(super) fn bench_request_body_input(
    definition: &ResolvedBenchDefinition,
) -> Result<BTreeMap<String, SettingValue>, InferlabError> {
    project_setting_values("Bench request body", &definition.request_body)
}

pub(super) fn bench_definition_input(
    definition: &ResolvedBenchDefinition,
) -> Result<BenchDefinitionInput, InferlabError> {
    let sources = bench_source_inputs(definition)?;
    Ok(BenchDefinitionInput {
        request_source: sources.request,
        session_source: sources.session,
        agentic_source: sources.agentic,
        prompt: prompt_input(&definition.prompt)?,
        server_metrics: definition.server_metrics,
        artifact_level: match definition.artifact_level {
            BenchArtifactLevel::Performance => BenchArtifactLevelInput::Performance,
            BenchArtifactLevel::Diagnostic => BenchArtifactLevelInput::Diagnostic,
        },
        seed: definition.seed,
        request_body: bench_request_body_input(definition)?,
        request_slo: definition.request_slo.as_ref().map(request_slo_input),
        timeout_seconds: definition.timeout_seconds,
        cache_start: match definition.cache_start {
            BenchCacheStart::Uncontrolled => BenchCacheStartInput::Uncontrolled,
            BenchCacheStart::Cold => BenchCacheStartInput::Cold,
            BenchCacheStart::Primed => BenchCacheStartInput::Primed,
        },
    })
}

pub(super) fn bench_agentic_source_input(
    source: &ResolvedBenchAgenticSource,
) -> BenchAgenticSourceInput {
    BenchAgenticSourceInput {
        dataset: source.dataset.clone(),
        profile: source.profile.clone(),
        catalog: Box::new(bench_agentic_catalog_input(&source.catalog)),
    }
}

fn bench_agentic_catalog_input(catalog: &BenchAgenticCatalog) -> BenchAgenticCatalogInput {
    BenchAgenticCatalogInput {
        repository: catalog.repository.clone(),
        revision: catalog.revision.clone(),
        filename: catalog.filename.clone(),
        sha256: catalog.sha256.clone(),
        cache_path: catalog.cache_path.clone(),
        cache_state: catalog.cache_state.map(|state| match state {
            DatasetCacheState::Missing => BenchDatasetCacheState::Missing,
            DatasetCacheState::Present => BenchDatasetCacheState::Present,
        }),
        trace_count: catalog.trace_count,
        approximate_bytes: catalog.approximate_bytes,
        license: catalog.license.clone(),
        source_format: catalog.source_format.clone(),
        aiperf_loader: catalog.aiperf_loader.clone(),
        materialization_identity: catalog.materialization_identity.clone(),
        scenario: catalog.scenario.clone(),
        concurrency_semantics: catalog.concurrency_semantics.clone(),
        replay_semantics: catalog.replay_semantics.clone(),
        cache_bust: catalog.cache_bust.clone(),
        trajectory_start_min: catalog.trajectory_start_min,
        trajectory_start_max: catalog.trajectory_start_max,
        global_idle_gap_cap_seconds: catalog.global_idle_gap_cap_seconds,
        trace_idle_gap_cap_seconds: catalog.trace_idle_gap_cap_seconds,
        cache_warmup_requests_per_lane: catalog.cache_warmup_requests_per_lane,
        warmup_grace_seconds: catalog.warmup_grace_seconds,
        dataset_configuration_timeout_seconds: catalog.dataset_configuration_timeout_seconds,
        service_profile_configuration_timeout_seconds: catalog
            .service_profile_configuration_timeout_seconds,
        default_duration_seconds: catalog.default_duration_seconds,
        default_seed: catalog.default_seed,
        minimum_duration_seconds: catalog.minimum_duration_seconds,
        failure_threshold: catalog.failure_threshold,
        dataset_entries: catalog.dataset_entries,
        streaming: catalog.streaming,
        ignore_eos: catalog.ignore_eos,
        use_server_token_count: catalog.use_server_token_count,
        gpu_telemetry: catalog.gpu_telemetry,
        metric_slice_seconds: catalog.metric_slice_seconds,
        stats_interval_seconds: catalog.stats_interval_seconds,
        http_tcp_user_timeout_ms: catalog.http_tcp_user_timeout_ms,
        realtime_metrics: catalog.realtime_metrics,
        record_progress_stall_timeout_seconds: catalog.record_progress_stall_timeout_seconds,
        required_artifacts: catalog.required_artifacts.clone(),
        unavailable_dimensions: catalog.unavailable_dimensions.clone(),
        inferencex_repository: catalog.inferencex_repository.clone(),
        inferencex_revision: catalog.inferencex_revision.clone(),
        inferencex_reference: catalog.inferencex_reference.clone(),
        aiperf_revision: catalog.aiperf_revision.clone(),
        aiperf_version: catalog.aiperf_version.clone(),
    }
}

pub(super) fn bench_session_source_input(
    source: &ResolvedBenchSessionSource,
) -> BenchSessionSourceInput {
    BenchSessionSourceInput {
        dataset: source.dataset.clone(),
        profile: source.profile.clone(),
        max_input_tokens: source.max_input_tokens,
        output_tokens: source.output_tokens,
        output_stop: output_stop_input(source.output_stop),
        inter_turn_delay_scale: source.inter_turn_delay_scale,
        max_inter_turn_delay_seconds: source.max_inter_turn_delay_seconds,
        catalog: Box::new(BenchSessionDatasetCatalogInput {
            dataset: source.catalog.dataset.clone(),
            profile: source.catalog.profile.clone(),
            source: source.catalog.source.clone(),
            upstream_identity: source.catalog.upstream_identity.clone(),
            url: source.catalog.url.clone(),
            sha256: source.catalog.sha256.clone(),
            source_format: source.catalog.source_format.clone(),
            configuration: source.catalog.configuration.clone(),
            split: source.catalog.split.clone(),
            filter: source
                .catalog
                .filter
                .as_ref()
                .map(|filter| BenchDatasetFilterInput {
                    field: filter.field.clone(),
                    value: filter.value.clone(),
                }),
            license: source.catalog.license.clone(),
            cache_path: source.catalog.cache_path.clone(),
            cache_state: match source.catalog.cache_state {
                DatasetCacheState::Missing => BenchDatasetCacheState::Missing,
                DatasetCacheState::Present => BenchDatasetCacheState::Present,
            },
            materialization_identity: source.catalog.materialization_identity.clone(),
            provides_output_targets: source.catalog.provides_output_targets,
        }),
    }
}

const fn output_stop_input(output_stop: BenchOutputStop) -> BenchOutputStopInput {
    match output_stop {
        BenchOutputStop::Length => BenchOutputStopInput::Length,
        BenchOutputStop::Eos => BenchOutputStopInput::Eos,
    }
}

pub(super) fn bench_request_source_input(
    source: &ResolvedBenchRequestSource,
) -> Result<BenchRequestSourceInput, InferlabError> {
    Ok(match source {
        ResolvedBenchRequestSource::Random {
            input_tokens,
            output_tokens,
            output_stop,
            prefix_sharing,
            shared_system_content,
            corpus,
            images,
        } => BenchRequestSourceInput::Random {
            input_tokens: token_selector_input(input_tokens),
            output_tokens: token_selector_input(output_tokens),
            output_stop: output_stop_input(*output_stop),
            prefix_sharing: prefix_sharing.as_ref().map(prefix_sharing_input),
            shared_system_content: shared_system_content
                .as_ref()
                .map(shared_system_content_input),
            corpus: corpus.as_ref().map(|corpus| BenchCorpusInput {
                path: corpus.path.clone(),
                expected_sha256: corpus.expected_sha256.clone(),
            }),
            images: images.as_ref().map(images_input),
        },
        ResolvedBenchRequestSource::RandomMixture {
            shapes,
            total_weight,
            output_stop,
            prefix_sharing,
        } => BenchRequestSourceInput::RandomMixture {
            shapes: shapes
                .iter()
                .map(|shape| BenchRandomShapeInput {
                    input_tokens: shape.input_tokens,
                    output_tokens: shape.output_tokens,
                    weight: shape.weight,
                })
                .collect(),
            total_weight: *total_weight,
            output_stop: output_stop_input(*output_stop),
            prefix_sharing: prefix_sharing.as_ref().map(prefix_sharing_input),
        },
        ResolvedBenchRequestSource::Dataset {
            dataset,
            profile,
            max_input_tokens,
            output_tokens,
            output_stop,
            catalog,
        } => BenchRequestSourceInput::Dataset {
            dataset: dataset.clone(),
            profile: profile.clone(),
            max_input_tokens: *max_input_tokens,
            output_tokens: *output_tokens,
            output_stop: output_stop_input(*output_stop),
            catalog: Box::new(catalog_input(catalog)),
        },
        ResolvedBenchRequestSource::Replay {
            path,
            expected_sha256,
            prefix_sharing,
            ..
        } => BenchRequestSourceInput::Replay {
            path: path.clone(),
            expected_sha256: expected_sha256.clone(),
            prefix_sharing: prefix_sharing.as_ref().map(prefix_sharing_input),
        },
    })
}

pub(super) fn prompt_input(
    prompt: &ResolvedBenchPrompt,
) -> Result<BenchPromptInput, InferlabError> {
    let request_representation = match prompt.request_representation {
        BenchRequestRepresentation::FlatPrompt => BenchRequestRepresentationInput::FlatPrompt,
        BenchRequestRepresentation::StructuredMessages => {
            BenchRequestRepresentationInput::StructuredMessages
        }
    };
    let route = match prompt.route {
        BenchPromptRoute::Completions => BenchPromptRouteInput::Completions,
        BenchPromptRoute::ChatCompletions => BenchPromptRouteInput::ChatCompletions,
    };
    let rendering_authority = match prompt.rendering_authority {
        BenchRenderingAuthority::LocalFlat => BenchRenderingAuthorityInput::LocalFlat,
        BenchRenderingAuthority::LocalTemplate => BenchRenderingAuthorityInput::LocalTemplate,
        BenchRenderingAuthority::Server => BenchRenderingAuthorityInput::Server,
    };
    Ok(match &prompt.definition {
        BenchPrompt::Flat => BenchPromptInput::Flat {
            request_representation,
            route,
            rendering_authority,
        },
        BenchPrompt::RenderedChat {
            chat_template,
            chat_template_kwargs,
        } => BenchPromptInput::RenderedChat {
            chat_template: chat_template.clone(),
            chat_template_kwargs: project_setting_values(
                "Bench rendered-chat template kwargs",
                chat_template_kwargs,
            )?,
            request_representation,
            route,
            rendering_authority,
        },
        BenchPrompt::ServerChat => BenchPromptInput::ServerChat {
            request_representation,
            route,
            rendering_authority,
        },
    })
}

fn images_input(images: &ResolvedBenchImages) -> inferlab_protocol::BenchImagesInput {
    inferlab_protocol::BenchImagesInput {
        width: images.width,
        height: images.height,
        count: images.count,
        source: images
            .source
            .as_ref()
            .map(|source| inferlab_protocol::BenchImageSourceInput {
                path: source.path.clone(),
                resolved_path: source.resolved_path.clone(),
                expected_sha256: source.expected_sha256.clone(),
                sampling: match source.sampling {
                    crate::workspace::BenchImageSampling::RandomWithReplacement => {
                        inferlab_protocol::BenchImageSamplingInput::RandomWithReplacement
                    }
                    crate::workspace::BenchImageSampling::ShuffleCycle => {
                        inferlab_protocol::BenchImageSamplingInput::ShuffleCycle
                    }
                    crate::workspace::BenchImageSampling::SequentialCycle => {
                        inferlab_protocol::BenchImageSamplingInput::SequentialCycle
                    }
                },
            }),
    }
}

fn prefix_sharing_input(sharing: &BenchPrefixSharing) -> BenchPrefixSharingInput {
    // One group is the ungrouped population, so it stays off the wire.
    let groups = sharing.groups.filter(|groups| *groups > 1);
    let zipf_exponent = match sharing.popularity {
        Some(crate::workspace::BenchPrefixPopularity::Zipf(exponent)) => Some(exponent),
        Some(crate::workspace::BenchPrefixPopularity::Uniform) | None => None,
    };
    match sharing.length() {
        BenchPrefixLength::Tokens {
            shared_prefix_tokens,
        } => BenchPrefixSharingInput::Tokens {
            shared_prefix_tokens,
            groups,
            zipf_exponent,
        },
        BenchPrefixLength::Ratio {
            shared_prefix_ratio,
        } => BenchPrefixSharingInput::Ratio {
            shared_prefix_ratio,
            groups,
            zipf_exponent,
        },
    }
}

fn shared_system_content_input(
    sharing: &BenchSharedSystemContent,
) -> BenchSharedSystemContentInput {
    match sharing {
        BenchSharedSystemContent::Tokens { tokens } => {
            BenchSharedSystemContentInput::Tokens { tokens: *tokens }
        }
        BenchSharedSystemContent::Ratio { ratio } => {
            BenchSharedSystemContentInput::Ratio { ratio: *ratio }
        }
    }
}

fn token_selector_input(selector: &BenchTokenSelector) -> BenchTokenSelectorInput {
    match selector {
        BenchTokenSelector::Fixed(value) => BenchTokenSelectorInput::Fixed(*value),
        BenchTokenSelector::InclusiveUniform { min, max } => {
            BenchTokenSelectorInput::InclusiveUniform(BenchInclusiveUniformInput {
                kind: BenchTokenDistributionKindInput::InclusiveUniform,
                min: *min,
                max: *max,
            })
        }
    }
}

pub(super) fn catalog_input(catalog: &BenchDatasetCatalog) -> BenchDatasetCatalogInput {
    BenchDatasetCatalogInput {
        dataset: catalog.dataset.clone(),
        profile: catalog.profile.clone(),
        source: catalog.source.clone(),
        upstream_identity: catalog.upstream_identity.clone(),
        url: catalog.url.clone(),
        aiperf_dataset: catalog.aiperf_dataset.clone(),
        sha256: catalog.sha256.clone(),
        source_format: catalog.source_format.clone(),
        aiperf_format: catalog.aiperf_format.clone(),
        configuration: catalog.configuration.clone(),
        split: catalog.split.clone(),
        filter: catalog
            .filter
            .as_ref()
            .map(|filter| BenchDatasetFilterInput {
                field: filter.field.clone(),
                value: filter.value.clone(),
            }),
        license: catalog.license.clone(),
        cache_path: catalog.cache_path.clone(),
        cache_state: match catalog.cache_state {
            DatasetCacheState::Missing => BenchDatasetCacheState::Missing,
            DatasetCacheState::Present => BenchDatasetCacheState::Present,
        },
        materialization_identity: catalog.materialization_identity.clone(),
        provides_output_targets: catalog.provides_output_targets,
    }
}

pub(super) fn population_input(population: &BenchPopulation) -> BenchPopulationInput {
    BenchPopulationInput {
        path: population.path.clone(),
        evidence_path: population.evidence_path.clone(),
        sha256: population.sha256.clone(),
        entries: population.entries,
        tpot_applicable: population.tpot_applicable,
        session_templates: population
            .session_templates
            .iter()
            .map(|template| BenchSessionTemplateInput {
                template_identity: template.template_identity.clone(),
                turn_count: template.turn_count,
            })
            .collect(),
    }
}

fn eval_prompt_input(prompt: &EvalPrompt) -> EvalPromptInput {
    match prompt {
        EvalPrompt::Flat => EvalPromptInput::Flat,
        EvalPrompt::ServerChat => EvalPromptInput::ServerChat,
    }
}

pub(super) fn eval_definition_input(
    definition: &EvalDefinition,
    bundled_task: Option<&BundledEvalTask>,
) -> Result<EvalDefinitionInput, InferlabError> {
    Ok(match definition {
        EvalDefinition::OpenAiSmoke {
            prompt,
            max_tokens,
            timeout_seconds,
            vision,
        } => EvalDefinitionInput::OpenAiSmoke {
            prompt: prompt.clone(),
            max_tokens: *max_tokens,
            timeout_seconds: *timeout_seconds,
            vision: *vision,
        },
        EvalDefinition::LmEval {
            task,
            prompt,
            request_body,
            limit,
            few_shot,
            seed,
            trials,
            max_tokens,
            concurrency,
            metric,
            metric_filter,
            threshold,
            // Planning leaves only the selected threshold in the effective
            // definition ([[RFC-0004:C-LM-EVAL]]).
            model_thresholds: _,
            timeout_seconds,
        } => EvalDefinitionInput::LmEval {
            task: Box::new(match task {
                EvalTaskSource::BuiltIn(name) => {
                    EvalTaskSourceInput::BuiltIn { name: name.clone() }
                }
                EvalTaskSource::Bundled { bundled } => {
                    let task = bundled_task
                        .filter(|task| &task.name == bundled)
                        .ok_or_else(|| InferlabError::InvalidConfig {
                            message: format!(
                                "bundled Eval task {bundled:?} has no matching toolchain resolution"
                            ),
                        })?;
                    EvalTaskSourceInput::Bundled {
                        name: task.name.clone(),
                        task_identity: task.task_identity.clone(),
                        path: task.path.clone(),
                        task_closure_sha256: task.task_closure_sha256.clone(),
                        task_definition_sha256: task.task_definition_sha256.clone(),
                        prompt_asset_sha256: task.prompt_asset_sha256.clone(),
                        dataset_asset_sha256: task.dataset_asset_sha256.clone(),
                        scorer_sha256: task.scorer_sha256.clone(),
                    }
                }
                EvalTaskSource::WorkspaceYaml { yaml } => {
                    EvalTaskSourceInput::WorkspaceYaml { path: yaml.clone() }
                }
            }),
            prompt: eval_prompt_input(prompt.effective()),
            declared_prompt: prompt.declared().map(eval_prompt_input),
            request_body: project_setting_values("Eval request body", request_body)?,
            limit: *limit,
            few_shot: *few_shot,
            seed: *seed,
            base_seed: effective_lm_eval_base_seed(*seed),
            trials: *trials,
            max_tokens: *max_tokens,
            concurrency: *concurrency,
            metric: metric.clone(),
            metric_filter: metric_filter.clone(),
            threshold: *threshold,
            timeout_seconds: *timeout_seconds,
        },
    })
}

fn request_slo_input(slo: &RequestSlo) -> BenchRequestSloInput {
    BenchRequestSloInput {
        request_latency_ms: slo.request_latency_ms,
        ttft_ms: slo.ttft_ms,
        tpot_ms: slo.tpot_ms,
        minimum_good_request_ratio: slo.minimum_good_request_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lm_eval_definition(seed: Option<u64>) -> EvalDefinition {
        EvalDefinition::LmEval {
            task: EvalTaskSource::BuiltIn("gsm8k".to_owned()),
            prompt: Default::default(),
            request_body: BTreeMap::new(),
            limit: None,
            few_shot: None,
            seed,
            trials: 3,
            max_tokens: None,
            concurrency: None,
            metric: "exact_match".to_owned(),
            metric_filter: None,
            threshold: 0.9,
            model_thresholds: BTreeMap::new(),
            timeout_seconds: 300,
        }
    }

    #[test]
    fn eval_definition_input_resolves_the_base_seed_once() -> Result<(), Box<dyn std::error::Error>>
    {
        let undeclared = eval_definition_input(&lm_eval_definition(None), None)?;
        let EvalDefinitionInput::LmEval {
            seed, base_seed, ..
        } = undeclared
        else {
            return Err("expected an lm-eval wire definition".into());
        };
        assert_eq!(seed, None, "an undeclared seed stays absent on the wire");
        assert_eq!(
            base_seed, 1234,
            "the resolved base seed applies the fallback"
        );

        let declared = eval_definition_input(&lm_eval_definition(Some(41)), None)?;
        let EvalDefinitionInput::LmEval {
            seed, base_seed, ..
        } = declared
        else {
            return Err("expected an lm-eval wire definition".into());
        };
        assert_eq!(seed, Some(41));
        assert_eq!(base_seed, 41, "a declared seed is the resolved base seed");
        Ok(())
    }
}
