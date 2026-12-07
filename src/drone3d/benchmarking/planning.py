"""Application-independent benchmark experiment planning and validation."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Protocol, Sequence

from drone3d.contracts import (
    AcceptanceOperator,
    AdapterSelectionMode,
    BenchmarkAcceptanceCriterion,
    BenchmarkAdapterCapabilitySnapshot,
    BenchmarkConfigurationOverride,
    BenchmarkDatasetSnapshot,
    BenchmarkDatasetReference,
    BenchmarkDefinition,
    BenchmarkDefinitionReference,
    BenchmarkDiagnosticSeverity,
    BenchmarkEvaluationConfiguration,
    BenchmarkExperiment,
    BenchmarkExperimentPlan,
    BenchmarkImageFormatCount,
    BenchmarkMetricCapabilitySnapshot,
    BenchmarkMetricConfiguration,
    BenchmarkMetricParameter,
    BenchmarkPlannedMetric,
    BenchmarkPlannedVariant,
    BenchmarkPlanningIssue,
    BenchmarkPlanningIssueSeverity,
    BenchmarkPlanningReport,
    BenchmarkPlanningStatus,
    BenchmarkProvenanceField,
    BenchmarkRequiredInputs,
    BenchmarkVariant,
    BenchmarkOverrideScope,
    DatasetSelectionMode,
    MaximumFailedTrialsCriterion,
    MaximumInvalidTrialsCriterion,
    MinimumSuccessfulTrialsCriterion,
    MinimumFrameCoverageCriterion,
    ProvenanceAvailability,
    RequiredCalibrationCriterion,
    RequiredGeometryCriterion,
    RequiredProvenanceCriterion,
    RequiredScaleCriterion,
    RequiredSuccessfulMetricsCriterion,
    ReconstructionArtifactKind,
    ReconstructionGeometryRepresentation,
    ScaleStatus,
    build_benchmark_experiment_plan,
)
from drone3d.contracts.evaluation import AlignmentMode
from drone3d.evaluation.metrics import MetricCapability, MetricEngine

if TYPE_CHECKING:
    from drone3d.datasets.reconstruction import (
        ReconstructionAdapterCapabilities,
        ReconstructionAdapterIdentity,
        ReconstructionAdapterInputRequirements,
    )


class BenchmarkDefinitionRegistry(Protocol):
    def resolve_benchmark_definition(
        self,
        reference: BenchmarkDefinitionReference,
    ) -> BenchmarkDefinition | None: ...


class DatasetPlanningResolver(Protocol):
    def resolve_dataset(self, reference: BenchmarkDatasetReference) -> BenchmarkDatasetSnapshot: ...


class ReconstructionAdapterMetadata(Protocol):
    """The planner reads only these metadata attributes and never dispatches execution."""

    adapter_identity: ReconstructionAdapterIdentity
    adapter_capabilities: ReconstructionAdapterCapabilities
    adapter_input_requirements: ReconstructionAdapterInputRequirements


class DatasetPlanningResolutionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class AdapterResolutionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class CatalogDatasetResolver:
    """Resolve catalog identity and metadata without reading dataset payloads."""

    def __init__(self, store: object):
        self._store = store

    def reader_for(self, dataset_id: str, import_id: str | None = None):
        from drone3d.datasets.reader import DatasetReader

        return DatasetReader(self._store, dataset_id, import_id=import_id)

    def resolve_dataset(self, reference: object) -> BenchmarkDatasetSnapshot:
        from drone3d.datasets.catalog import DatasetImportRevisionError
        from drone3d.datasets.models import DatasetStatus, ObservationKind
        from drone3d.datasets.reader import DatasetReader, DatasetReadError

        dataset_id = reference.dataset_id
        try:
            dataset = self._store.get_dataset(dataset_id)
            imports = self._store.list_imports_for_dataset(dataset_id)
            if reference.import_id is not None:
                imported = next(
                    (item for item in imports if item.import_id == reference.import_id),
                    None,
                )
                if imported is None:
                    raise DatasetPlanningResolutionError(
                        "dataset_import_not_found",
                        f"Dataset import revision {reference.import_id!r} was not found.",
                    )
            elif len(imports) == 1:
                imported = imports[0]
            elif not imports:
                raise DatasetPlanningResolutionError(
                    "dataset_import_missing",
                    "Dataset has no registered import revision.",
                )
            else:
                raise DatasetPlanningResolutionError(
                    "dataset_import_ambiguous",
                    "Dataset has multiple import revisions; the variant must select one explicitly.",
                )

            if reference.schema_version is not None and dataset.schema_version != reference.schema_version:
                raise DatasetPlanningResolutionError(
                    "dataset_schema_mismatch",
                    "Dataset schema version differs from the requested variant.",
                )
            if dataset.status is DatasetStatus.DELETED:
                raise DatasetPlanningResolutionError(
                    "dataset_deleted",
                    "Deleted datasets cannot be planned.",
                )

            reader = DatasetReader(self._store, dataset_id, import_id=imported.import_id)
            observations = tuple(reader.iter_observations())
        except DatasetPlanningResolutionError:
            raise
        except (DatasetImportRevisionError, DatasetReadError, LookupError, ValueError) as error:
            raise DatasetPlanningResolutionError("dataset_unavailable", str(error)) from error

        image_format_counts: Counter[str] = Counter()
        calibration_count = 0
        for observation in observations:
            if observation.kind is ObservationKind.IMAGE_FRAME:
                image_format_counts[observation.record.pixel_format.value] += 1
            elif observation.kind is ObservationKind.CAMERA_CALIBRATION:
                calibration_count += 1

        dataset_status = dataset.status.value
        if dataset_status == "deleted":
            raise DatasetPlanningResolutionError("dataset_deleted", "Deleted datasets cannot be planned.")
        return BenchmarkDatasetSnapshot(
            dataset_id=dataset.dataset_id,
            schema_version=dataset.schema_version,
            import_id=imported.import_id,
            total_observation_count=len(observations),
            image_count=sum(image_format_counts.values()),
            image_formats=tuple(sorted(image_format_counts)),
            image_format_counts=tuple(
                BenchmarkImageFormatCount(image_format=image_format, count=count)
                for image_format, count in sorted(image_format_counts.items())
            ),
            calibration_count=calibration_count,
            dataset_status=dataset_status,
            validation_status=dataset.validation_status.value,
        )


class ReconstructionAdapterCatalog:
    """Resolve an exact adapter ID/version from metadata-only adapter objects."""

    def __init__(self, adapters: Sequence[ReconstructionAdapterMetadata]):
        self._adapters: dict[tuple[str, str | None], ReconstructionAdapterMetadata] = {}
        for adapter in adapters:
            identity = adapter.adapter_identity
            key = (identity.adapter_id, identity.version)
            if key in self._adapters:
                raise ValueError(f"duplicate adapter identity: {key!r}")
            self._adapters[key] = adapter

    def resolve(
        self,
        adapter_id: str,
        version: str | None,
    ) -> ReconstructionAdapterMetadata:
        matches = [
            adapter
            for (candidate_id, _), adapter in self._adapters.items()
            if candidate_id == adapter_id
        ]
        if not matches:
            raise AdapterResolutionError(
                "adapter_not_found",
                f"No reconstruction adapter is registered as {adapter_id!r}.",
            )
        if version is not None:
            resolved = self._adapters.get((adapter_id, version))
            if resolved is None:
                raise AdapterResolutionError(
                    "adapter_version_not_found",
                    f"Adapter {adapter_id!r} version {version!r} is not registered.",
                )
            return resolved
        if len(matches) > 1:
            raise AdapterResolutionError(
                "adapter_version_ambiguous",
                f"Adapter {adapter_id!r} has multiple versions; select one explicitly.",
            )
        return matches[0]

    def list_adapters(self) -> tuple[ReconstructionAdapterMetadata, ...]:
        return tuple(
            self._adapters[key]
            for key in sorted(self._adapters, key=lambda item: (item[0], item[1] or ""))
        )


class BenchmarkExperimentPlanner:
    """Validate a benchmark experiment without executing reconstruction or metrics."""

    def __init__(
        self,
        *,
        definition_registry: BenchmarkDefinitionRegistry,
        dataset_resolver: DatasetPlanningResolver,
        adapter_catalog: ReconstructionAdapterCatalog,
        metric_engine: MetricEngine,
    ) -> None:
        self._definition_registry = definition_registry
        self._dataset_resolver = dataset_resolver
        self._adapter_catalog = adapter_catalog
        self._metric_engine = metric_engine

    def plan(self, experiment: BenchmarkExperiment) -> BenchmarkExperimentPlan:
        issues: list[BenchmarkPlanningIssue] = []

        def issue(
            code: str,
            message: str,
            severity: BenchmarkPlanningIssueSeverity,
            *,
            variant_id: str | None = None,
            metric_id: str | None = None,
        ) -> None:
            issues.append(BenchmarkPlanningIssue(
                code=code,
                message=message,
                severity=severity,
                variant_id=variant_id,
                metric_id=metric_id,
            ))

        try:
            definition = self._definition_registry.resolve_benchmark_definition(
                experiment.benchmark_definition
            )
        except Exception as error:
            definition = None
            issue(
                "definition_integrity_failure",
                f"Benchmark definition could not be verified: {error}",
                BenchmarkPlanningIssueSeverity.ERROR,
            )
        if definition is None:
            if not any(item.code == "definition_integrity_failure" for item in issues):
                issue(
                    "definition_not_registered",
                    "The exact benchmark definition ID/version/digest is not registered.",
                    BenchmarkPlanningIssueSeverity.ERROR,
                )
            return self._build_plan(
                experiment,
                None,
                None,
                (),
                (),
                issues,
            )

        if definition.reference() != experiment.benchmark_definition:
            issue(
                "definition_reference_mismatch",
                "Experiment reference does not match the resolved immutable definition.",
                BenchmarkPlanningIssueSeverity.ERROR,
            )

        effective_evaluation = definition.evaluation_configuration
        metric_overrides: dict[str, BenchmarkMetricConfiguration] = {}
        variant_overrides = {}
        for override in experiment.configuration_overrides:
            if override.scope is BenchmarkOverrideScope.EVALUATION:
                if not isinstance(override.configuration, BenchmarkEvaluationConfiguration):
                    issue(
                        "invalid_evaluation_override",
                        "Evaluation override is not the shared evaluation configuration type.",
                        BenchmarkPlanningIssueSeverity.ERROR,
                    )
                else:
                    if (
                        definition.evaluation_configuration.require_exact_frame_coverage
                        and not override.configuration.require_exact_frame_coverage
                    ):
                        issue(
                            "evaluation_override_weakens_definition",
                            "Experiment override cannot disable exact frame coverage required by the definition.",
                            BenchmarkPlanningIssueSeverity.ERROR,
                        )
                    if (
                        override.configuration.minimum_correspondence_count
                        < definition.evaluation_configuration.minimum_correspondence_count
                    ):
                        issue(
                            "evaluation_override_weakens_definition",
                            "Experiment override cannot lower the definition's minimum correspondence count.",
                            BenchmarkPlanningIssueSeverity.ERROR,
                        )
                    effective_evaluation = override.configuration
            elif override.scope is BenchmarkOverrideScope.METRIC:
                if override.target_id not in {item.metric_id for item in definition.metrics}:
                    issue(
                        "unknown_metric_override",
                        f"Metric override targets unrequested metric {override.target_id!r}.",
                        BenchmarkPlanningIssueSeverity.ERROR,
                        metric_id=override.target_id,
                    )
                elif isinstance(override.configuration, BenchmarkMetricConfiguration):
                    metric_overrides[override.target_id] = override.configuration
            elif override.scope is BenchmarkOverrideScope.VARIANT:
                variant_overrides[override.target_id] = override.configuration

        planned_metrics = self._plan_metrics(
            definition,
            metric_overrides,
            effective_evaluation,
            issues,
            issue,
        )
        planned_variants = tuple(
            self._plan_variant(
                definition,
                variant,
                variant_overrides.get(variant.variant_id),
                issues,
                issue,
            )
            for variant in experiment.variants
        )
        self._validate_provenance(definition, experiment, planned_variants, issues, issue)
        self._validate_acceptance_criteria(definition, planned_metrics, planned_variants, issues, issue)
        return self._build_plan(
            experiment,
            definition,
            effective_evaluation,
            planned_variants,
            planned_metrics,
            issues,
        )

    def _plan_metrics(self, definition, overrides, effective_evaluation, issues, issue):
        planned = []
        constraints = definition.scientific_constraints
        if not constraints.required_coordinate_frames:
            issue(
                "missing_coordinate_frame_constraint",
                "Benchmark scientific constraints must declare at least one coordinate frame.",
                BenchmarkPlanningIssueSeverity.ERROR,
            )
        if not constraints.required_scale_statuses:
            issue(
                "missing_scale_constraint",
                "Benchmark scientific constraints must declare at least one scale status.",
                BenchmarkPlanningIssueSeverity.ERROR,
            )
        if not constraints.required_pose_directions:
            issue(
                "missing_pose_direction_constraint",
                "Benchmark scientific constraints must declare at least one pose direction.",
                BenchmarkPlanningIssueSeverity.ERROR,
            )

        for specification in definition.metrics:
            capability = self._metric_engine.capability_for(specification.metric_id)
            if capability is None:
                issue(
                    "metric_not_supported",
                    f"Metric {specification.metric_id!r} is not registered.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=specification.metric_id,
                )
                continue
            if capability.version != specification.definition_version:
                issue(
                    "metric_version_not_supported",
                    f"Metric version {specification.definition_version!r} is not registered.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=specification.metric_id,
                )
                continue
            if effective_evaluation.minimum_correspondence_count < capability.minimum_valid_samples:
                issue(
                    "evaluation_sample_minimum_too_low",
                    f"Evaluation minimum is below metric minimum {capability.minimum_valid_samples}.",
                    BenchmarkPlanningIssueSeverity.ERROR,
                    metric_id=specification.metric_id,
                )
            if specification.configuration.parameters:
                issue(
                    "metric_parameters_not_supported",
                    "The current metric engine exposes no declared scalar configuration parameters.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=specification.metric_id,
                )
            for coordinate_frame in constraints.required_coordinate_frames:
                if coordinate_frame not in capability.required_coordinate_frames:
                    issue(
                        "metric_coordinate_frame_unsupported",
                        f"Metric does not support required coordinate frame {coordinate_frame.value!r}.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        metric_id=specification.metric_id,
                    )
            for scale_status in constraints.required_scale_statuses:
                if scale_status not in capability.required_scale_statuses:
                    issue(
                        "metric_scale_unsupported",
                        f"Metric does not support required scale status {scale_status.value!r}.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        metric_id=specification.metric_id,
                    )
            for pose_direction in constraints.required_pose_directions:
                if pose_direction not in capability.supported_pose_directions:
                    issue(
                        "metric_pose_direction_unsupported",
                        f"Metric does not support required pose direction {pose_direction.value!r}.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        metric_id=specification.metric_id,
                    )

            configuration = overrides.get(specification.metric_id, specification.configuration)
            supported_alignments = capability.supported_alignments
            if configuration.alignment_mode is None:
                if len(supported_alignments) == 1:
                    alignment_mode = supported_alignments[0]
                else:
                    alignment_mode = None
                    issue(
                        "metric_alignment_unspecified",
                        "Metric supports multiple alignments; the benchmark must select one explicitly.",
                        BenchmarkPlanningIssueSeverity.ERROR,
                        metric_id=specification.metric_id,
                    )
            else:
                alignment_mode = configuration.alignment_mode
                if alignment_mode not in supported_alignments:
                    issue(
                        "metric_alignment_unsupported",
                        f"Metric does not support alignment {alignment_mode.value!r}.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        metric_id=specification.metric_id,
                    )
            frame_interval = configuration.frame_interval
            if specification.metric_id == "rpe" and frame_interval is None:
                issue(
                    "metric_frame_interval_unspecified",
                    "RPE planning requires an explicit frame interval.",
                    BenchmarkPlanningIssueSeverity.ERROR,
                    metric_id=specification.metric_id,
                )
            if specification.metric_id != "rpe" and frame_interval is not None:
                issue(
                    "metric_frame_interval_unsupported",
                    "The requested metric does not declare frame-interval support.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=specification.metric_id,
                )
            effective_configuration = BenchmarkMetricConfiguration(
                alignment_mode=alignment_mode,
                frame_interval=frame_interval,
                parameters=configuration.parameters,
            )
            capability_snapshot = BenchmarkMetricCapabilitySnapshot(
                metric_id=capability.metric_id,
                version=capability.version,
                required_coordinate_frames=capability.required_coordinate_frames,
                required_scale_statuses=capability.required_scale_statuses,
                supported_alignments=capability.supported_alignments,
                supported_pose_directions=capability.supported_pose_directions,
                minimum_valid_samples=capability.minimum_valid_samples,
                output_units=capability.output_units,
            )
            planned.append(BenchmarkPlannedMetric(
                specification=specification,
                effective_configuration=effective_configuration,
                capability=capability_snapshot,
            ))
        return tuple(planned)

    def _plan_variant(self, definition, variant, model_override, issues, issue):
        def add(code, message, severity, *, variant_id=variant.variant_id):
            issue(code, message, severity, variant_id=variant_id)

        if (
            definition.dataset_requirements.selection_mode is DatasetSelectionMode.EXPLICIT
            and variant.dataset.dataset_id not in definition.dataset_requirements.dataset_ids
        ):
            add("dataset_not_allowed", "Dataset is not selected by the benchmark definition.", BenchmarkPlanningIssueSeverity.ERROR)
        if (
            definition.adapter_requirements.selection_mode is AdapterSelectionMode.EXPLICIT
            and variant.adapter_id not in definition.adapter_requirements.adapter_ids
        ):
            add("adapter_not_allowed", "Adapter is not selected by the benchmark definition.", BenchmarkPlanningIssueSeverity.ERROR)

        try:
            dataset = self._dataset_resolver.resolve_dataset(variant.dataset)
        except DatasetPlanningResolutionError as error:
            add(error.code, str(error), BenchmarkPlanningIssueSeverity.ERROR)
            return None
        except Exception as error:
            add("dataset_resolution_failed", str(error), BenchmarkPlanningIssueSeverity.ERROR)
            return None

        if (
            definition.dataset_requirements.schema_versions
            and dataset.schema_version not in definition.dataset_requirements.schema_versions
        ):
            add("dataset_schema_not_allowed", "Dataset schema is outside benchmark requirements.", BenchmarkPlanningIssueSeverity.ERROR)
        if dataset.total_observation_count < definition.dataset_requirements.minimum_observation_count:
            add("dataset_observation_count_too_low", "Dataset has fewer observations than required.", BenchmarkPlanningIssueSeverity.ERROR)
        if dataset.validation_status == "invalid":
            add("dataset_invalid", "Dataset catalog marks this dataset invalid.", BenchmarkPlanningIssueSeverity.ERROR)
        elif dataset.validation_status == "not_validated":
            add("dataset_not_validated", "Dataset has not completed catalog validation.", BenchmarkPlanningIssueSeverity.WARNING)
        if dataset.dataset_status == "archived":
            add("dataset_archived", "Dataset is archived but remains readable.", BenchmarkPlanningIssueSeverity.WARNING)

        try:
            adapter = self._adapter_catalog.resolve(variant.adapter_id, variant.adapter_version)
        except AdapterResolutionError as error:
            add(error.code, str(error), BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)
            return None
        identity = adapter.adapter_identity
        capabilities = adapter.adapter_capabilities
        input_requirements = adapter.adapter_input_requirements
        if identity.adapter_id != variant.adapter_id:
            add("adapter_identity_mismatch", "Resolved adapter identity does not match the requested ID.", BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)
        if variant.adapter_version is not None and identity.version != variant.adapter_version:
            add("adapter_version_mismatch", "Resolved adapter version does not match the request.", BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)

        required_geometry = set(definition.adapter_requirements.required_geometry_representations)
        for criterion in definition.acceptance_criteria:
            if isinstance(criterion, RequiredGeometryCriterion):
                required_geometry.update(criterion.representations)
        unsupported_geometry = required_geometry - set(capabilities.geometry_representations)
        if unsupported_geometry:
            add(
                "geometry_not_supported",
                "Adapter does not declare required geometry: "
                + ", ".join(sorted(item.value for item in unsupported_geometry)),
                BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
            )
        geometry_support_flags = {
            ReconstructionGeometryRepresentation.SPARSE_POINT_CLOUD: capabilities.supports_sparse_geometry,
            ReconstructionGeometryRepresentation.DENSE_POINT_CLOUD: capabilities.supports_dense_geometry,
            ReconstructionGeometryRepresentation.DEPTH_MAP: capabilities.supports_depth_maps,
            ReconstructionGeometryRepresentation.CAMERA_TRAJECTORY: capabilities.supports_camera_poses,
        }
        inconsistent_geometry = {
            representation
            for representation in required_geometry
            if representation in capabilities.geometry_representations
            and representation in geometry_support_flags
            and not geometry_support_flags[representation]
        }
        if inconsistent_geometry:
            add(
                "adapter_geometry_capability_inconsistent",
                "Adapter geometry flags conflict with its declared representations.",
                BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
            )
        unsupported_artifacts = (
            set(definition.adapter_requirements.required_artifact_kinds)
            - set(capabilities.output_artifact_kinds)
        )
        if unsupported_artifacts:
            add(
                "artifact_kind_not_supported",
                "Adapter does not declare required artifact kinds: "
                + ", ".join(sorted(item.value for item in unsupported_artifacts)),
                BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
            )

        calibration_required = input_requirements.requires_calibration or any(
            isinstance(item, RequiredCalibrationCriterion)
            for item in definition.acceptance_criteria
        )
        if calibration_required and not capabilities.supports_calibration:
            add("calibration_not_supported", "Adapter does not support calibration.", BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)
        if calibration_required and dataset.calibration_count == 0:
            add("calibration_missing", "Dataset has no validated calibration observation.", BenchmarkPlanningIssueSeverity.ERROR)

        required_scales = set(definition.scientific_constraints.required_scale_statuses)
        for criterion in definition.acceptance_criteria:
            if isinstance(criterion, RequiredScaleCriterion):
                required_scales.update(criterion.statuses)
        unsupported_scales = required_scales - set(capabilities.supported_scale_statuses)
        if unsupported_scales:
            add(
                "scale_not_supported",
                "Adapter does not declare required scale statuses: "
                + ", ".join(sorted(item.value for item in unsupported_scales)),
                BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
            )

        if input_requirements.minimum_images > 1 and not capabilities.supports_multiple_images:
            add("multiple_images_not_supported", "Adapter does not declare multiple-image support.", BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)
        supported_formats = tuple(sorted(set(input_requirements.supported_image_formats)))
        if not supported_formats:
            add("image_formats_unreported", "Adapter did not declare supported image formats.", BenchmarkPlanningIssueSeverity.NOT_SUPPORTED)
        image_counts = {item.image_format: item.count for item in dataset.image_format_counts}
        supported_image_count = sum(image_counts.get(image_format, 0) for image_format in supported_formats)
        if supported_image_count < input_requirements.minimum_images:
            add("insufficient_supported_images", "Dataset does not contain enough images in supported formats.", BenchmarkPlanningIssueSeverity.ERROR)
        if supported_image_count < dataset.image_count:
            add("unsupported_image_formats_present", "Some dataset image formats are unsupported and must be excluded.", BenchmarkPlanningIssueSeverity.WARNING)
        if (
            input_requirements.maximum_images is not None
            and supported_image_count > input_requirements.maximum_images
        ):
            add(
                "adapter_image_subset_required",
                "Dataset has more supported images than the adapter accepts; a bounded subset must be selected before execution.",
                BenchmarkPlanningIssueSeverity.WARNING,
            )

        effective_model = model_override if model_override is not None else variant.model_identity
        adapter_snapshot = BenchmarkAdapterCapabilitySnapshot(
            adapter_id=identity.adapter_id,
            name=identity.name,
            version=identity.version,
            supports_calibration=capabilities.supports_calibration,
            supports_sparse_geometry=capabilities.supports_sparse_geometry,
            supports_dense_geometry=capabilities.supports_dense_geometry,
            supports_depth_maps=capabilities.supports_depth_maps,
            supports_camera_poses=capabilities.supports_camera_poses,
            supports_multiple_images=capabilities.supports_multiple_images,
            geometry_representations=capabilities.geometry_representations,
            output_artifact_kinds=capabilities.output_artifact_kinds,
            supported_scale_statuses=capabilities.supported_scale_statuses,
            minimum_images=input_requirements.minimum_images,
            maximum_images=input_requirements.maximum_images,
            requires_calibration=input_requirements.requires_calibration,
            supported_image_formats=supported_formats,
        )
        required_inputs = BenchmarkRequiredInputs(
            minimum_image_count=input_requirements.minimum_images,
            maximum_image_count=input_requirements.maximum_images,
            supported_image_formats=supported_formats,
            calibration_required=calibration_required,
            required_geometry_representations=tuple(sorted(required_geometry, key=lambda item: item.value)),
            required_artifact_kinds=tuple(sorted(definition.adapter_requirements.required_artifact_kinds, key=lambda item: item.value)),
        )
        return BenchmarkPlannedVariant(
            variant_id=variant.variant_id,
            resolved_dataset=dataset,
            adapter=adapter_snapshot,
            source_variant=variant,
            effective_model_identity=effective_model,
            required_inputs=required_inputs,
        )

    def _validate_provenance(self, definition, experiment, planned_variants, issues, issue):
        required_fields = set(definition.provenance_requirements)
        for criterion in definition.acceptance_criteria:
            if isinstance(criterion, RequiredProvenanceCriterion):
                required_fields.update(criterion.fields)
        resolved_by_id = {
            item.variant_id: item
            for item in planned_variants
            if item is not None
        }
        for variant in experiment.variants:
            variant_facts = {fact.field: fact for fact in variant.provenance.facts}
            experiment_facts = {fact.field: fact for fact in experiment.provenance.facts}
            for field in sorted(required_fields, key=lambda item: item.value):
                resolved = resolved_by_id.get(variant.variant_id)
                if resolved is not None and field is BenchmarkProvenanceField.DATASET_SCHEMA_VERSION:
                    continue
                if resolved is not None and field is BenchmarkProvenanceField.DATASET_IMPORT_ID:
                    continue
                if (
                    resolved is not None
                    and field is BenchmarkProvenanceField.ADAPTER_VERSION
                    and resolved.adapter.version is not None
                ):
                    continue
                fact = variant_facts.get(field) or experiment_facts.get(field)
                if fact is None or fact.availability is not ProvenanceAvailability.AVAILABLE:
                    issue(
                        "required_provenance_missing",
                        f"Required provenance field {field.value!r} is unavailable for variant {variant.variant_id!r}.",
                        BenchmarkPlanningIssueSeverity.ERROR,
                        variant_id=variant.variant_id,
                    )

    def _validate_acceptance_criteria(self, definition, planned_metrics, planned_variants, issues, issue):
        metric_by_id = {item.specification.metric_id: item for item in planned_metrics}
        resolved_variants = {item.variant_id: item for item in planned_variants if item is not None}
        for criterion in definition.acceptance_criteria:
            if isinstance(criterion, BenchmarkAcceptanceCriterion):
                metric = metric_by_id.get(criterion.metric_id)
                if metric is None:
                    issue(
                        "acceptance_metric_unresolved",
                        f"Acceptance criterion metric {criterion.metric_id!r} is unavailable.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        metric_id=criterion.metric_id,
                    )
                else:
                    matching_values = {
                        value_id
                        for value_id, unit in metric.capability.output_units
                        if unit == criterion.unit
                    }
                    if criterion.value_id is not None:
                        if criterion.value_id not in matching_values:
                            issue(
                                "acceptance_output_unsupported",
                                f"Metric {criterion.metric_id!r} does not declare output "
                                f"{criterion.value_id!r} in unit {criterion.unit!r}.",
                                BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                                metric_id=criterion.metric_id,
                            )
                    elif not matching_values:
                        issue(
                            "acceptance_unit_unsupported",
                            f"Metric {criterion.metric_id!r} does not declare unit {criterion.unit!r}.",
                            BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                            metric_id=criterion.metric_id,
                        )
                    elif len(matching_values) > 1:
                        issue(
                            "acceptance_output_ambiguous",
                            "Acceptance criterion must identify one output key when a metric has "
                            "multiple values in the requested unit.",
                            BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                            metric_id=criterion.metric_id,
                        )
            elif isinstance(criterion, RequiredSuccessfulMetricsCriterion):
                for metric_id in criterion.metric_ids:
                    if metric_id not in metric_by_id:
                        issue(
                            "required_metric_unresolved",
                            f"Required metric {metric_id!r} is not available in the plan.",
                            BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                            metric_id=metric_id,
                        )
            elif isinstance(criterion, RequiredGeometryCriterion):
                for variant in resolved_variants.values():
                    missing = set(criterion.representations) - set(variant.adapter.geometry_representations)
                    if missing:
                        issue(
                            "acceptance_geometry_unsupported",
                            "Adapter cannot satisfy required geometry criterion.",
                            BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                            variant_id=variant.variant_id,
                        )
            elif isinstance(criterion, RequiredCalibrationCriterion):
                for variant in resolved_variants.values():
                    if variant.resolved_dataset.calibration_count == 0:
                        issue(
                            "acceptance_calibration_missing",
                            "Dataset cannot satisfy required calibration criterion.",
                            BenchmarkPlanningIssueSeverity.ERROR,
                            variant_id=variant.variant_id,
                        )
            elif isinstance(criterion, RequiredScaleCriterion):
                for variant in resolved_variants.values():
                    if not set(criterion.statuses).issubset(variant.adapter.supported_scale_statuses):
                        issue(
                            "acceptance_scale_unsupported",
                            "Adapter cannot satisfy required scale criterion.",
                            BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                            variant_id=variant.variant_id,
                        )
            elif isinstance(
                criterion,
                (
                    MinimumFrameCoverageCriterion,
                    MinimumSuccessfulTrialsCriterion,
                    MaximumFailedTrialsCriterion,
                    MaximumInvalidTrialsCriterion,
                ),
            ):
                continue

    @staticmethod
    def _build_plan(
        experiment,
        definition,
        effective_evaluation,
        planned_variants,
        planned_metrics,
        issues,
    ) -> BenchmarkExperimentPlan:
        status = (
            BenchmarkPlanningStatus.NOT_SUPPORTED
            if any(item.severity is BenchmarkPlanningIssueSeverity.NOT_SUPPORTED for item in issues)
            else BenchmarkPlanningStatus.INVALID
            if any(item.severity is BenchmarkPlanningIssueSeverity.ERROR for item in issues)
            else BenchmarkPlanningStatus.VALID_WITH_WARNINGS
            if issues
            else BenchmarkPlanningStatus.VALID
        )
        report = BenchmarkPlanningReport(status=status, issues=tuple(issues))
        variants = tuple(item for item in planned_variants if item is not None)
        definition_reference = experiment.benchmark_definition
        required_provenance = () if definition is None else definition.provenance_requirements
        acceptance_criteria = () if definition is None else definition.acceptance_criteria
        plan_values = {
            "definition_reference": definition_reference,
            "experiment_id": experiment.experiment_id,
            "status": status,
            "effective_evaluation_configuration": effective_evaluation,
            "variants": variants,
            "metrics": tuple(planned_metrics),
            "required_provenance_fields": required_provenance,
            "acceptance_criteria": acceptance_criteria,
            "validation": report,
        }
        return build_benchmark_experiment_plan(**plan_values)