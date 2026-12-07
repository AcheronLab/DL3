"""Deterministic benchmark trial materialization and shared-service execution."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from typing import Callable, Mapping, Protocol, Sequence

from drone3d.contracts import (
    BenchmarkAdapterCapabilitySnapshot,
    BenchmarkArtifactReference,
    BenchmarkDiagnostic,
    BenchmarkDiagnosticSeverity,
    BenchmarkExperiment,
    BenchmarkExperimentPlan,
    BenchmarkDatasetReference,
    BenchmarkMetricCapabilitySnapshot,
    BenchmarkPlanningIssue,
    BenchmarkPlanningIssueSeverity,
    BenchmarkPlanningReport,
    BenchmarkPlanningStatus,
    BenchmarkProvenance,
    BenchmarkProvenanceFact,
    BenchmarkProvenanceField,
    BenchmarkTrial,
    BenchmarkTrialStatus,
    RequiredSuccessfulMetricsCriterion,
    ProvenanceAvailability,
    ReconstructionImageSource,
    ReconstructionInputSelection,
)
from drone3d.contracts.calibration import CameraCalibration
from drone3d.contracts.image import ImageFrameMetadata
from drone3d.contracts.reconstruction import ReconstructionRunResult, ReconstructionStatus
from drone3d.contracts.evaluation import (
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationRequest,
    MetricStatus,
)
from drone3d.datasets.models import ObservationKind
from drone3d.evaluation.metrics import MetricEngine

from .planning import (
    AdapterResolutionError,
    DatasetPlanningResolutionError,
    ReconstructionAdapterCatalog,
)


class BenchmarkExecutionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class BenchmarkTrialStore(Protocol):
    def get_benchmark_plan(self, plan_sha256: str) -> BenchmarkExperimentPlan | None: ...

    def resolve_benchmark_definition(self, reference: object) -> object | None: ...

    def resolve_benchmark_definition(self, reference: object) -> object | None: ...

    def record_benchmark_trials(self, trials: tuple[BenchmarkTrial, ...]) -> tuple[str, ...]: ...

    def get_benchmark_trial(self, trial_id: str) -> BenchmarkTrial | None: ...

    def update_benchmark_trial(
        self,
        trial_id: str,
        updated: BenchmarkTrial,
        *,
        expected_status: BenchmarkTrialStatus | None = None,
    ) -> None: ...


class EvaluationRequestFactory(Protocol):
    def __call__(
        self,
        trial: BenchmarkTrial,
        reconstruction_run_id: str,
        reconstruction_result: ReconstructionRunResult,
    ) -> EvaluationRequest | None: ...


class BenchmarkPlanValidator(Protocol):
    def validate(self, plan: BenchmarkExperimentPlan) -> BenchmarkPlanningReport: ...


class BenchmarkPlanRevalidator:
    """Recheck immutable plan identities against current read-only catalogs."""

    def __init__(
        self,
        *,
        state_store: BenchmarkTrialStore,
        dataset_resolver: object,
        adapter_catalog: ReconstructionAdapterCatalog,
        metric_engine: MetricEngine,
    ) -> None:
        self.state_store = state_store
        self.dataset_resolver = dataset_resolver
        self.adapter_catalog = adapter_catalog
        self.metric_engine = metric_engine

    def validate(self, plan: BenchmarkExperimentPlan) -> BenchmarkPlanningReport:
        issues: list[BenchmarkPlanningIssue] = []

        def add(code, message, severity, *, variant_id=None, metric_id=None):
            issues.append(BenchmarkPlanningIssue(
                code=code,
                message=message,
                severity=severity,
                variant_id=variant_id,
                metric_id=metric_id,
            ))

        try:
            definition = self.state_store.resolve_benchmark_definition(plan.definition_reference)
        except Exception as error:
            definition = None
            add(
                "definition_integrity_failure",
                f"Registered definition failed integrity validation: {error}",
                BenchmarkPlanningIssueSeverity.ERROR,
            )
        if definition is None and not issues:
            add(
                "definition_not_registered",
                "Exact benchmark definition is no longer registered.",
                BenchmarkPlanningIssueSeverity.ERROR,
            )

        for variant in plan.variants:
            try:
                dataset = self.dataset_resolver.resolve_dataset(BenchmarkDatasetReference(
                    dataset_id=variant.resolved_dataset.dataset_id,
                    schema_version=variant.resolved_dataset.schema_version,
                    import_id=variant.resolved_dataset.import_id,
                ))
            except Exception as error:
                add(
                    "dataset_revision_unavailable",
                    f"Exact dataset revision cannot be resolved: {error}",
                    BenchmarkPlanningIssueSeverity.ERROR,
                    variant_id=variant.variant_id,
                )
            else:
                if dataset != variant.resolved_dataset:
                    add(
                        "dataset_revision_changed",
                        "Dataset snapshot differs from the persisted plan.",
                        BenchmarkPlanningIssueSeverity.ERROR,
                        variant_id=variant.variant_id,
                    )
            try:
                adapter = self.adapter_catalog.resolve(
                    variant.adapter.adapter_id,
                    variant.adapter.version,
                )
            except AdapterResolutionError as error:
                add(error.code, str(error), BenchmarkPlanningIssueSeverity.NOT_SUPPORTED, variant_id=variant.variant_id)
            else:
                if self._adapter_snapshot(adapter) != variant.adapter:
                    add(
                        "adapter_capabilities_changed",
                        "Resolved adapter identity or capabilities differ from the persisted plan.",
                        BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                        variant_id=variant.variant_id,
                    )

        for metric in plan.metrics:
            capability = self.metric_engine.capability_for(metric.specification.metric_id)
            if capability is None or capability.version != metric.specification.definition_version:
                add(
                    "metric_capability_unavailable",
                    "Exact metric implementation/version is no longer registered.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=metric.specification.metric_id,
                )
                continue
            current = BenchmarkMetricCapabilitySnapshot(
                metric_id=capability.metric_id,
                version=capability.version,
                required_coordinate_frames=capability.required_coordinate_frames,
                required_scale_statuses=capability.required_scale_statuses,
                supported_alignments=capability.supported_alignments,
                supported_pose_directions=capability.supported_pose_directions,
                minimum_valid_samples=capability.minimum_valid_samples,
                output_units=capability.output_units,
            )
            if current != metric.capability:
                add(
                    "metric_capability_changed",
                    "Metric capability metadata differs from the persisted plan.",
                    BenchmarkPlanningIssueSeverity.NOT_SUPPORTED,
                    metric_id=metric.specification.metric_id,
                )

        status = (
            BenchmarkPlanningStatus.NOT_SUPPORTED
            if any(item.severity is BenchmarkPlanningIssueSeverity.NOT_SUPPORTED for item in issues)
            else BenchmarkPlanningStatus.INVALID
            if any(item.severity is BenchmarkPlanningIssueSeverity.ERROR for item in issues)
            else BenchmarkPlanningStatus.VALID_WITH_WARNINGS
            if issues
            else BenchmarkPlanningStatus.VALID
        )
        return BenchmarkPlanningReport(status=status, issues=tuple(issues))

    @staticmethod
    def _adapter_snapshot(adapter) -> object:
        identity = adapter.adapter_identity
        capabilities = adapter.adapter_capabilities
        requirements = adapter.adapter_input_requirements
        return BenchmarkAdapterCapabilitySnapshot(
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
            minimum_images=requirements.minimum_images,
            maximum_images=requirements.maximum_images,
            requires_calibration=requirements.requires_calibration,
            supported_image_formats=tuple(sorted(set(requirements.supported_image_formats))),
        )


def benchmark_trial_identity(plan_sha256: str, variant_id: str) -> tuple[str, str]:
    digest = sha256(f"{plan_sha256}:{variant_id}".encode("utf-8")).hexdigest()
    trial_id = f"trial-{digest}"
    return trial_id, f"{trial_id}.attempt-1"


class BenchmarkTrialMaterializer:
    """Materialize one immutable pending attempt per planned variant."""

    def __init__(self, *, state_store: BenchmarkTrialStore, planner: object, dataset_resolver: object):
        self.state_store = state_store
        self.planner = planner
        self.dataset_resolver = dataset_resolver

    def materialize(
        self,
        plan_sha256: str,
        experiment: BenchmarkExperiment,
        selections: Mapping[str, ReconstructionInputSelection],
    ) -> tuple[BenchmarkTrial, ...]:
        plan = self.state_store.get_benchmark_plan(plan_sha256)
        if plan is None:
            raise BenchmarkExecutionError("plan_not_found", "Persisted benchmark plan was not found.")
        if plan.status not in {
            BenchmarkPlanningStatus.VALID,
            BenchmarkPlanningStatus.VALID_WITH_WARNINGS,
        }:
            raise BenchmarkExecutionError("plan_not_valid", "Only validated plans can be materialized.")
        if experiment.execution_intent.value != "execute":
            raise BenchmarkExecutionError("plan_only", "PLAN_ONLY experiments cannot materialize executable trials.")
        if experiment.experiment_id != plan.experiment_id:
            raise BenchmarkExecutionError("experiment_mismatch", "Experiment ID differs from persisted plan.")
        if experiment.benchmark_definition != plan.definition_reference:
            raise BenchmarkExecutionError("definition_reference_mismatch", "Experiment definition reference differs from plan.")
        if set(selections) != {variant.variant_id for variant in plan.variants}:
            raise BenchmarkExecutionError(
                "selection_set_mismatch",
                "Exactly one explicit reconstruction input selection is required per planned variant.",
            )

        resolved_definition = self.state_store.resolve_benchmark_definition(plan.definition_reference)
        if resolved_definition is None:
            raise BenchmarkExecutionError("definition_not_found", "Exact benchmark definition is no longer registered.")
        current_plan = self.planner.plan(experiment)
        if current_plan.plan_sha256 != plan.plan_sha256:
            raise BenchmarkExecutionError("stale_plan", "Current dataset/adapter resolution differs from the persisted plan.")

        created_at = datetime.now(timezone.utc)
        trials: list[BenchmarkTrial] = []
        for planned_variant in plan.variants:
            variant = planned_variant.source_variant
            selection = selections[variant.variant_id]
            source_references = self._validate_selection(planned_variant, selection)
            trial_id, attempt_id = benchmark_trial_identity(plan.plan_sha256, variant.variant_id)
            evaluation_required = any(metric.specification.required for metric in plan.metrics) or any(
                isinstance(criterion, RequiredSuccessfulMetricsCriterion)
                for criterion in plan.acceptance_criteria
            )
            facts = self._materialization_provenance(variant, experiment, planned_variant)
            trials.append(BenchmarkTrial(
                trial_id=trial_id,
                experiment_id=plan.experiment_id,
                variant_id=variant.variant_id,
                status=BenchmarkTrialStatus.PENDING,
                reconstruction_run_id=None,
                evaluation_run_id=None,
                warnings=(),
                failures=(),
                definition_reference=plan.definition_reference,
                plan_sha256=plan.plan_sha256,
                attempt_id=attempt_id,
                created_at=created_at,
                started_at=None,
                completed_at=None,
                dataset=BenchmarkDatasetReference(
                    dataset_id=planned_variant.resolved_dataset.dataset_id,
                    schema_version=planned_variant.resolved_dataset.schema_version,
                    import_id=planned_variant.resolved_dataset.import_id,
                ),
                input_selection=selection,
                source_references=source_references,
                effective_model_identity=planned_variant.effective_model_identity,
                evaluation_required=evaluation_required,
                provenance=facts,
            ))
        self.state_store.record_benchmark_trials(tuple(trials))
        return tuple(trials)

    def _validate_selection(self, planned_variant, selection) -> tuple[ReconstructionImageSource, ...]:
        inputs = planned_variant.required_inputs
        if selection.dataset_id != planned_variant.resolved_dataset.dataset_id:
            raise BenchmarkExecutionError("selection_dataset_mismatch", "Input selection dataset differs from plan.")
        if not inputs.minimum_image_count <= len(selection.image_observation_ids):
            raise BenchmarkExecutionError("too_few_images", "Selection has fewer images than the adapter requires.")
        if inputs.maximum_image_count is not None and len(selection.image_observation_ids) > inputs.maximum_image_count:
            raise BenchmarkExecutionError("too_many_images", "Selection exceeds the adapter image limit.")
        if len(selection.image_observation_ids) > 1 and not planned_variant.adapter.supports_multiple_images:
            raise BenchmarkExecutionError("multiple_images_unsupported", "Adapter does not support multiple images.")

        reader_factory = getattr(self.dataset_resolver, "reader_for", None)
        if reader_factory is None:
            raise BenchmarkExecutionError("dataset_reader_unavailable", "Dataset resolver cannot validate source observations.")
        reader = reader_factory(selection.dataset_id)
        observations = []
        sources = []
        for observation_id in selection.image_observation_ids:
            try:
                observation = reader.get_observation(ObservationKind.IMAGE_FRAME, observation_id)
            except Exception as error:
                raise BenchmarkExecutionError("source_observation_missing", str(error)) from error
            if not isinstance(observation.record, ImageFrameMetadata) or observation.payload is None:
                raise BenchmarkExecutionError(
                    "source_observation_invalid",
                    f"Image observation {observation_id!r} has no valid metadata or payload reference.",
                )
            if observation.record.pixel_format.value not in inputs.supported_image_formats:
                raise BenchmarkExecutionError(
                    "source_format_unsupported",
                    f"Image format {observation.record.pixel_format.value!r} is not supported by the adapter.",
                )
            observations.append(observation)
            sources.append(ReconstructionImageSource(
                dataset_id=observation.dataset_id,
                observation_kind="image_frame",
                observation_id=observation.observation_id,
                source_path=observation.payload.source_path,
                payload_sha256=observation.payload.sha256,
                metadata=observation.record,
            ))

        first, second = observations
        first_metadata, second_metadata = first.record, second.record
        first_time = first_metadata.capture_timestamp.source_timestamp
        second_time = second_metadata.capture_timestamp.source_timestamp
        if first_metadata.camera_id != second_metadata.camera_id:
            raise BenchmarkExecutionError("camera_mismatch", "Selected images must use the same camera.")
        if first_metadata.resolution != second_metadata.resolution:
            raise BenchmarkExecutionError("resolution_mismatch", "Selected images must have identical resolutions.")
        if first.payload.sha256 == second.payload.sha256:
            raise BenchmarkExecutionError("duplicate_payload", "Selected images must have distinct payload digests.")
        if (first_time.clock_domain, first_time.clock_id) != (second_time.clock_domain, second_time.clock_id):
            raise BenchmarkExecutionError("clock_mismatch", "Selected images must share a source clock.")
        if first_time.value_ns >= second_time.value_ns:
            raise BenchmarkExecutionError("frame_order_invalid", "Selected images must be ordered chronologically.")

        if inputs.calibration_required and selection.calibration_observation_id is None:
            raise BenchmarkExecutionError("calibration_missing", "The adapter/definition requires an explicit calibration reference.")
        if selection.calibration_observation_id is not None:
            try:
                calibration = reader.get_observation(
                    ObservationKind.CAMERA_CALIBRATION,
                    selection.calibration_observation_id,
                )
            except Exception as error:
                raise BenchmarkExecutionError("calibration_missing", str(error)) from error
            if not isinstance(calibration.record, CameraCalibration):
                raise BenchmarkExecutionError("calibration_invalid", "Selected calibration metadata is invalid.")
            if (
                calibration.record.camera_id != first_metadata.camera_id
                or calibration.record.resolution != first_metadata.resolution
            ):
                raise BenchmarkExecutionError("calibration_mismatch", "Calibration does not match selected images.")
        return tuple(sources)

    @staticmethod
    def _materialization_provenance(variant, experiment, planned_variant) -> BenchmarkProvenance:
        facts_by_field = {}
        for fact in (*experiment.provenance.facts, *variant.provenance.facts):
            existing = facts_by_field.get(fact.field)
            if existing is not None and existing != fact:
                raise BenchmarkExecutionError(
                    "provenance_conflict",
                    f"Conflicting provenance values exist for {fact.field.value!r}.",
                )
            facts_by_field[fact.field] = fact

        resolved_facts = {
            BenchmarkProvenanceField.DATASET_SCHEMA_VERSION: planned_variant.resolved_dataset.schema_version,
            BenchmarkProvenanceField.DATASET_IMPORT_ID: planned_variant.resolved_dataset.import_id,
            BenchmarkProvenanceField.ADAPTER_VERSION: planned_variant.adapter.version,
        }
        for field, value in resolved_facts.items():
            if value is not None:
                facts_by_field[field] = BenchmarkProvenanceFact(
                    field=field,
                    availability=ProvenanceAvailability.AVAILABLE,
                    value=value,
                    reason=None,
                )
        return BenchmarkProvenance(facts=tuple(
            facts_by_field[field]
            for field in sorted(facts_by_field, key=lambda item: item.value)
        ))


class ReconstructionExecutionFactory(Protocol):
    def __call__(self, trial: BenchmarkTrial) -> object: ...


class CatalogReconstructionExecutionFactory:
    """Bind the persisted trial to the shared reconstruction lifecycle service."""

    def __init__(
        self,
        *,
        state_store: BenchmarkTrialStore,
        dataset_resolver: object,
        adapter_catalog: ReconstructionAdapterCatalog,
        artifact_root: object,
        decoder: object | None = None,
    ) -> None:
        self.state_store = state_store
        self.dataset_resolver = dataset_resolver
        self.adapter_catalog = adapter_catalog
        self.artifact_root = artifact_root
        self.decoder = decoder

    def __call__(self, trial: BenchmarkTrial):
        plan = self.state_store.get_benchmark_plan(trial.plan_sha256)
        if plan is None:
            raise BenchmarkExecutionError("plan_not_found", "Persisted trial plan is unavailable.")
        planned_variant = next(
            (item for item in plan.variants if item.variant_id == trial.variant_id),
            None,
        )
        if planned_variant is None:
            raise BenchmarkExecutionError("variant_not_found", "Trial variant is absent from its plan.")
        adapter = self.adapter_catalog.resolve(
            planned_variant.adapter.adapter_id,
            planned_variant.adapter.version,
        )
        reader_factory = getattr(self.dataset_resolver, "reader_for", None)
        if reader_factory is None:
            raise BenchmarkExecutionError("dataset_reader_unavailable", "Dataset resolver cannot create a reader.")
        from drone3d.datasets.reconstruction import ReconstructionExecutionService

        return ReconstructionExecutionService(
            reader_factory(trial.dataset.dataset_id),
            self.state_store,
            decoder=self.decoder,
            algorithm=adapter,
            adapter_id=planned_variant.adapter.adapter_id,
            artifact_root=self.artifact_root,
        )


class BenchmarkTrialExecutionService:
    """Execute one already materialized trial through shared services only."""

    def __init__(
        self,
        *,
        state_store: BenchmarkTrialStore,
        plan_store: object,
        plan_validator: BenchmarkPlanValidator,
        reconstruction_service_factory: ReconstructionExecutionFactory,
        evaluation_service: object | None = None,
        evaluation_request_factory: EvaluationRequestFactory | None = None,
    ) -> None:
        self.state_store = state_store
        self.plan_store = plan_store
        self.plan_validator = plan_validator
        self.reconstruction_service_factory = reconstruction_service_factory
        self.evaluation_service = evaluation_service
        self.evaluation_request_factory = evaluation_request_factory

    def execute_trial(self, trial_id: str) -> BenchmarkTrial:
        trial = self.state_store.get_benchmark_trial(trial_id)
        if trial is None:
            raise BenchmarkExecutionError("trial_not_found", "Persisted benchmark trial was not found.")
        if trial.status is not BenchmarkTrialStatus.PENDING:
            raise BenchmarkExecutionError(
                "trial_not_pending",
                "Only PENDING trials can begin execution; attempts are never silently retried.",
            )
        plan = self.plan_store.get_benchmark_plan(trial.plan_sha256)
        if plan is None or plan.plan_sha256 != trial.plan_sha256:
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.INVALID,
                (BenchmarkDiagnostic(
                    code="plan_integrity_failure",
                    message="Persisted plan is unavailable or altered.",
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                ),),
            )
        if plan.status not in {BenchmarkPlanningStatus.VALID, BenchmarkPlanningStatus.VALID_WITH_WARNINGS}:
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.INVALID,
                (BenchmarkDiagnostic(
                    code="plan_not_valid",
                    message="Trial plan is no longer valid for execution.",
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                ),),
            )
        current_validation = self.plan_validator.validate(plan)
        if current_validation.status not in {
            BenchmarkPlanningStatus.VALID,
            BenchmarkPlanningStatus.VALID_WITH_WARNINGS,
        }:
            unsupported = current_validation.status is BenchmarkPlanningStatus.NOT_SUPPORTED
            diagnostics = tuple(
                BenchmarkDiagnostic(
                    code=item.code,
                    message=item.message,
                    severity=(
                        BenchmarkDiagnosticSeverity.ERROR
                        if item.severity is BenchmarkPlanningIssueSeverity.ERROR
                        else BenchmarkDiagnosticSeverity.WARNING
                    ),
                )
                for item in current_validation.issues
            ) or (BenchmarkDiagnostic(
                code="plan_revalidation_failed",
                message="Current dataset or capability state is incompatible with the persisted plan.",
                severity=BenchmarkDiagnosticSeverity.ERROR,
            ),)
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.NOT_SUPPORTED if unsupported else BenchmarkTrialStatus.INVALID,
                diagnostics,
            )

        started = datetime.now(timezone.utc)
        running = trial.model_copy(update={
            "status": BenchmarkTrialStatus.RUNNING,
            "started_at": started,
            "warnings": trial.warnings + tuple(
                BenchmarkDiagnostic(
                    code=item.code,
                    message=item.message,
                    severity=BenchmarkDiagnosticSeverity.WARNING,
                )
                for item in current_validation.issues
                if item.severity is BenchmarkPlanningIssueSeverity.WARNING
            ),
        })
        self.state_store.update_benchmark_trial(
            trial_id,
            running,
            expected_status=BenchmarkTrialStatus.PENDING,
        )
        trial = running

        try:
            recon_service = self.reconstruction_service_factory(trial)
            reconstruction_run_id, reconstruction_result = recon_service.execute(trial.input_selection)
        except AdapterResolutionError as error:
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.NOT_SUPPORTED,
                (BenchmarkDiagnostic(
                    code=error.code,
                    message=str(error),
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                ),),
            )
        except Exception as error:
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.FAILED,
                (BenchmarkDiagnostic(
                    code="reconstruction_execution_failed",
                    message=str(error),
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                ),),
            )

        execution_provenance = self._execution_provenance(trial, reconstruction_result)
        trial = trial.model_copy(update={
            "reconstruction_run_id": reconstruction_run_id,
            "execution_provenance": execution_provenance,
        })
        self.state_store.update_benchmark_trial(
            trial_id,
            trial,
            expected_status=BenchmarkTrialStatus.RUNNING,
        )
        if reconstruction_result.status is not ReconstructionStatus.SUCCEEDED:
            reason_codes = {item.reason.value for item in reconstruction_result.issues}
            target = (
                BenchmarkTrialStatus.NOT_SUPPORTED
                if reconstruction_result.status is ReconstructionStatus.NOT_IMPLEMENTED
                or "algorithm_not_available" in reason_codes
                or "algorithm_not_configured" in reason_codes
                or "unsupported_image_format" in reason_codes
                or "unsupported_distortion" in reason_codes
                else BenchmarkTrialStatus.INVALID
                if reconstruction_result.status in {
                    ReconstructionStatus.NOT_AVAILABLE,
                    ReconstructionStatus.INSUFFICIENT_DATA,
                    ReconstructionStatus.QUALITY_REJECTED,
                }
                else BenchmarkTrialStatus.FAILED
            )
            diagnostics = tuple(
                BenchmarkDiagnostic(
                    code=item.reason.value,
                    message=item.message,
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                )
                for item in reconstruction_result.issues
            ) or (BenchmarkDiagnostic(
                code="reconstruction_not_succeeded",
                message=f"Reconstruction finished with status {reconstruction_result.status.value}.",
                severity=BenchmarkDiagnosticSeverity.ERROR,
            ),)
            return self._finish_failure(trial, target, diagnostics)

        plan = self.plan_store.get_benchmark_plan(trial.plan_sha256)
        planned_variant = next(item for item in plan.variants if item.variant_id == trial.variant_id)
        artifact_references = tuple(
            BenchmarkArtifactReference(
                kind=artifact.kind,
                sha256=artifact.sha256,
                storage_reference=artifact.storage_reference or artifact.sha256,
                run_id=reconstruction_run_id,
                filename=artifact.filename,
            )
            for artifact in reconstruction_result.artifacts
        )
        trial = trial.model_copy(update={"artifact_references": artifact_references})
        self.state_store.update_benchmark_trial(
            trial_id,
            trial,
            expected_status=BenchmarkTrialStatus.RUNNING,
        )

        evaluation_available = self.evaluation_service is not None and self.evaluation_request_factory is not None
        if trial.evaluation_required and not evaluation_available:
            return self._finish_failure(
                trial,
                BenchmarkTrialStatus.INVALID,
                (BenchmarkDiagnostic(
                    code="required_evaluation_unavailable",
                    message="The plan requires evaluation but no evaluation resolver/service is configured.",
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                ),),
            )

        if plan.metrics and evaluation_available:
            try:
                request = self.evaluation_request_factory(trial, reconstruction_run_id, reconstruction_result)
            except Exception as error:
                request = None
                request_error = str(error)
            else:
                request_error = ""
            if request is None and trial.evaluation_required:
                return self._finish_failure(
                    trial,
                    BenchmarkTrialStatus.INVALID,
                    (BenchmarkDiagnostic(
                        code="evaluation_inputs_unavailable",
                        message=request_error or "Required prediction or ground-truth inputs are unavailable.",
                        severity=BenchmarkDiagnosticSeverity.ERROR,
                    ),),
                )
            if request is None:
                trial = trial.model_copy(update={
                    "warnings": trial.warnings + (BenchmarkDiagnostic(
                        code="optional_evaluation_inputs_unavailable",
                        message=request_error or "Optional evaluation inputs are unavailable; reconstruction-only result retained.",
                        severity=BenchmarkDiagnosticSeverity.WARNING,
                    ),),
                )
                self.state_store.update_benchmark_trial(
                    trial_id,
                    trial,
                    expected_status=BenchmarkTrialStatus.RUNNING,
                )
            else:
                if (
                    request.dataset_id != trial.dataset.dataset_id
                    or request.reconstruction_run_id != reconstruction_run_id
                ):
                    return self._finish_failure(
                        trial,
                        BenchmarkTrialStatus.INVALID,
                        (BenchmarkDiagnostic(
                            code="evaluation_request_identity_mismatch",
                            message="Evaluation request does not reference this trial's dataset and reconstruction run.",
                            severity=BenchmarkDiagnosticSeverity.ERROR,
                        ),),
                    )
                metric_config = {
                    item.specification.metric_id: self._metric_configuration(item.effective_configuration)
                    for item in plan.metrics
                }
                try:
                    report = self.evaluation_service.execute(
                        request,
                        metric_ids=tuple(item.specification.metric_id for item in plan.metrics),
                        metric_configuration=metric_config,
                    )
                    evaluation_run_id = self.state_store.record_evaluation(report)
                except Exception as error:
                    return self._finish_failure(
                        trial,
                        BenchmarkTrialStatus.FAILED if trial.evaluation_required else BenchmarkTrialStatus.PARTIAL,
                        (BenchmarkDiagnostic(
                            code="evaluation_execution_or_persistence_failed",
                            message=str(error),
                            severity=BenchmarkDiagnosticSeverity.ERROR,
                        ),),
                    )
                report_digest = sha256(canonical_benchmark_json(report).encode("utf-8")).hexdigest()
                trial = trial.model_copy(update={
                    "evaluation_run_id": evaluation_run_id,
                    "evaluation_report_sha256": report_digest,
                    "evaluation_provenance": self._evaluation_provenance(report),
                    "warnings": trial.warnings + self._evaluation_warnings(report),
                })
                self.state_store.update_benchmark_trial(
                    trial_id,
                    trial,
                    expected_status=BenchmarkTrialStatus.RUNNING,
                )
                outcome = self._evaluation_outcome(plan, report)
                if outcome is not BenchmarkTrialStatus.SUCCEEDED:
                    if not trial.evaluation_required and outcome in {
                        BenchmarkTrialStatus.FAILED,
                        BenchmarkTrialStatus.INVALID,
                        BenchmarkTrialStatus.NOT_SUPPORTED,
                    }:
                        outcome = BenchmarkTrialStatus.PARTIAL
                    diagnostics = self._evaluation_failures(report)
                    if not diagnostics:
                        diagnostics = (BenchmarkDiagnostic(
                            code="evaluation_not_succeeded",
                            message=f"Evaluation finished with status {report.status.value}.",
                            severity=BenchmarkDiagnosticSeverity.ERROR,
                        ),)
                    return self._finish_failure(trial, outcome, diagnostics)
        elif plan.metrics and not trial.evaluation_required:
            trial = trial.model_copy(update={
                "warnings": trial.warnings + (BenchmarkDiagnostic(
                    code="evaluation_not_required",
                    message="The definition does not require evaluation; this is a reconstruction-only trial.",
                    severity=BenchmarkDiagnosticSeverity.WARNING,
                ),),
            })
            self.state_store.update_benchmark_trial(
                trial_id,
                trial,
                expected_status=BenchmarkTrialStatus.RUNNING,
            )

        completed = trial.model_copy(update={
            "status": BenchmarkTrialStatus.SUCCEEDED,
            "completed_at": datetime.now(timezone.utc),
        })
        self.state_store.update_benchmark_trial(
            trial_id,
            completed,
            expected_status=BenchmarkTrialStatus.RUNNING,
        )
        return completed

    @staticmethod
    def _metric_configuration(configuration) -> dict[str, object]:
        result = {parameter.name: parameter.value for parameter in configuration.parameters}
        if configuration.alignment_mode is not None:
            result["alignment"] = configuration.alignment_mode.value
        if configuration.frame_interval is not None:
            result["frame_interval"] = configuration.frame_interval.value
        return result

    @staticmethod
    def _evaluation_outcome(plan, report: EvaluationReport) -> BenchmarkTrialStatus:
        if report.status is EvaluationReportStatus.FAILED:
            return BenchmarkTrialStatus.FAILED
        if report.status is EvaluationReportStatus.INVALID:
            return BenchmarkTrialStatus.INVALID
        required_ids = {item.specification.metric_id for item in plan.metrics if item.specification.required}
        required_ids.update(
            metric_id
            for criterion in plan.acceptance_criteria
            if isinstance(criterion, RequiredSuccessfulMetricsCriterion)
            for metric_id in criterion.metric_ids
        )
        results_by_id = {result.metric_id: result for result in report.metric_report.results}
        if required_ids - results_by_id.keys():
            return BenchmarkTrialStatus.INVALID
        for metric_id in required_ids:
            result_status = results_by_id[metric_id].status
            if result_status is MetricStatus.NOT_SUPPORTED:
                return BenchmarkTrialStatus.NOT_SUPPORTED
            if result_status is MetricStatus.FAILED:
                return BenchmarkTrialStatus.FAILED
            if result_status in {MetricStatus.INVALID_INPUT, MetricStatus.INSUFFICIENT_DATA}:
                return BenchmarkTrialStatus.INVALID
            if result_status is MetricStatus.PARTIAL:
                return BenchmarkTrialStatus.PARTIAL
        if report.status is EvaluationReportStatus.PARTIAL:
            return BenchmarkTrialStatus.PARTIAL
        return BenchmarkTrialStatus.SUCCEEDED

    @staticmethod
    def _evaluation_warnings(report: EvaluationReport) -> tuple[BenchmarkDiagnostic, ...]:
        warnings = [
            BenchmarkDiagnostic(code=item.code, message=item.message, severity=BenchmarkDiagnosticSeverity.WARNING)
            for item in report.warnings
        ]
        for result in report.metric_report.results:
            if result.status is MetricStatus.PARTIAL:
                warnings.extend(
                    BenchmarkDiagnostic(code=item.code, message=item.message, severity=BenchmarkDiagnosticSeverity.WARNING)
                    for item in result.diagnostics
                )
        return tuple(warnings)

    @staticmethod
    def _evaluation_failures(report: EvaluationReport) -> tuple[BenchmarkDiagnostic, ...]:
        failures = []
        for result in report.metric_report.results:
            if result.status in {
                MetricStatus.FAILED,
                MetricStatus.INVALID_INPUT,
                MetricStatus.INSUFFICIENT_DATA,
                MetricStatus.NOT_SUPPORTED,
            }:
                failures.extend(
                    BenchmarkDiagnostic(code=item.code, message=item.message, severity=BenchmarkDiagnosticSeverity.ERROR)
                    for item in result.diagnostics
                )
        return tuple(failures)

    @staticmethod
    def _execution_provenance(trial, reconstruction_result) -> BenchmarkProvenance:
        import platform

        facts = {
            fact.field: fact
            for fact in (trial.execution_provenance.facts if trial.execution_provenance else ())
        }
        environment = (
            reconstruction_result.metadata.execution_environment
            if reconstruction_result is not None and reconstruction_result.metadata is not None
            else None
        )
        values = {
            BenchmarkProvenanceField.RUNTIME_NAME: platform.python_implementation().lower(),
            BenchmarkProvenanceField.RUNTIME_VERSION: platform.python_version(),
            BenchmarkProvenanceField.BACKEND: environment.backend if environment else None,
        }
        for field, value in values.items():
            facts[field] = BenchmarkProvenanceFact(
                field=field,
                availability=ProvenanceAvailability.AVAILABLE if value is not None else ProvenanceAvailability.NOT_CAPTURED,
                value=value,
                reason=None if value is not None else "Reconstruction metadata did not capture this field.",
            )
        dependencies = environment.dependency_versions if environment is not None else {}
        facts[BenchmarkProvenanceField.DEPENDENCY_VERSIONS] = BenchmarkProvenanceFact(
            field=BenchmarkProvenanceField.DEPENDENCY_VERSIONS,
            availability=ProvenanceAvailability.AVAILABLE if dependencies else ProvenanceAvailability.NOT_CAPTURED,
            value=json.dumps(dependencies, sort_keys=True, separators=(",", ":")) if dependencies else None,
            reason=None if dependencies else "Reconstruction metadata did not capture dependency versions.",
        )
        return BenchmarkProvenance(facts=tuple(facts[field] for field in sorted(facts, key=lambda item: item.value)))

    @staticmethod
    def _evaluation_provenance(report: EvaluationReport) -> BenchmarkProvenance:
        provenance = report.provenance
        values = {
            BenchmarkProvenanceField.SOFTWARE_VERSION: provenance.software_version,
            BenchmarkProvenanceField.RUNTIME_NAME: provenance.runtime_name,
            BenchmarkProvenanceField.RUNTIME_VERSION: provenance.runtime_version,
            BenchmarkProvenanceField.BACKEND: provenance.backend,
            BenchmarkProvenanceField.DATASET_SCHEMA_VERSION: (
                str(provenance.dataset_schema_version)
                if provenance.dataset_schema_version is not None else None
            ),
            BenchmarkProvenanceField.DATASET_IMPORT_ID: provenance.dataset_import_id,
        }
        return BenchmarkProvenance(facts=tuple(
            BenchmarkProvenanceFact(
                field=field,
                availability=ProvenanceAvailability.AVAILABLE if value is not None else ProvenanceAvailability.NOT_CAPTURED,
                value=value,
                reason=None if value is not None else "Evaluation report did not capture this field.",
            )
            for field, value in sorted(values.items(), key=lambda item: item[0].value)
        ))

    def _finish_failure(
        self,
        trial: BenchmarkTrial,
        status: BenchmarkTrialStatus,
        diagnostics: tuple[BenchmarkDiagnostic, ...],
    ) -> BenchmarkTrial:
        updated = trial.model_copy(update={
            "status": status,
            "completed_at": datetime.now(timezone.utc),
            "execution_provenance": trial.execution_provenance or self._execution_provenance(trial, None),
            "failures": trial.failures + diagnostics,
        })
        self.state_store.update_benchmark_trial(
            trial.trial_id,
            updated,
            expected_status=trial.status,
        )
        return updated
                report = self.evaluation_service.execute(
                    request,
                    metric_ids=tuple(item.specification.metric_id for item in plan.metrics),
                    metric_configuration=metric_config,
                )
                evaluation_run_id = self.state_store.record_evaluation(report)
            except Exception as error:
                return self._finish_failure(
                    trial,
                    BenchmarkTrialStatus.FAILED,
                    BenchmarkDiagnostic(
                        code="evaluation_execution_or_persistence_failed",
                        message=str(error),
                        severity=BenchmarkDiagnosticSeverity.ERROR,
                    ),
                )
            report_digest = sha256(canonical_benchmark_json(report).encode("utf-8")).hexdigest()
            trial = trial.model_copy(update={
                "evaluation_run_id": evaluation_run_id,
                "evaluation_report_sha256": report_digest,
            })
            self.state_store.update_benchmark_trial(trial_id, trial)
            outcome = self._evaluation_outcome(plan, report)
            if outcome is not BenchmarkTrialStatus.SUCCEEDED:
                diagnostic = BenchmarkDiagnostic(
                    code="required_evaluation_not_succeeded",
                    message=f"Evaluation finished with status {report.status.value}.",
                    severity=BenchmarkDiagnosticSeverity.ERROR,
                )
                return self._finish_failure(trial, outcome, diagnostic)

        provenance = self._execution_provenance(trial, reconstruction_result)
        completed = trial.model_copy(update={
            "status": BenchmarkTrialStatus.SUCCEEDED,
            "completed_at": datetime.now(timezone.utc),
            "execution_provenance": provenance,
        })
        self.state_store.update_benchmark_trial(trial_id, completed)
        return completed

    @staticmethod
    def _metric_configuration(configuration) -> dict[str, object]:
        result = {parameter.name: parameter.value for parameter in configuration.parameters}
        if configuration.alignment_mode is not None:
            result["alignment"] = configuration.alignment_mode.value
        if configuration.frame_interval is not None:
            result["frame_interval"] = configuration.frame_interval.value
        return result

    @staticmethod
    def _evaluation_outcome(plan, report: EvaluationReport) -> BenchmarkTrialStatus:
        if report.status is EvaluationReportStatus.FAILED:
            return BenchmarkTrialStatus.FAILED
        if report.status is EvaluationReportStatus.INVALID:
            return BenchmarkTrialStatus.INVALID
        required_ids = {item.specification.metric_id for item in plan.metrics if item.specification.required}
        if any(
            result.metric_id in required_ids and result.status is not MetricStatus.SUCCESS
            for result in report.metric_report.results
        ) or required_ids - {result.metric_id for result in report.metric_report.results}:
            if any(result.status is MetricStatus.FAILED for result in report.metric_report.results):
                return BenchmarkTrialStatus.FAILED
            return BenchmarkTrialStatus.PARTIAL if report.status is EvaluationReportStatus.PARTIAL else BenchmarkTrialStatus.INVALID
        if report.status is EvaluationReportStatus.PARTIAL:
            return BenchmarkTrialStatus.PARTIAL
        return BenchmarkTrialStatus.SUCCEEDED

    @staticmethod
    def _execution_provenance(trial, reconstruction_result) -> BenchmarkProvenance:
        facts = {fact.field: fact for fact in (trial.provenance.facts if trial.provenance else ())}
        environment = (
            reconstruction_result.metadata.execution_environment
            if reconstruction_result.metadata is not None
            else None
        )
        runtime_values = {
            BenchmarkProvenanceField.RUNTIME_NAME: environment.runtime_name if environment else None,
            BenchmarkProvenanceField.RUNTIME_VERSION: environment.runtime_version if environment else None,
            BenchmarkProvenanceField.BACKEND: environment.backend if environment else None,
        }
        for field, value in runtime_values.items():
            facts[field] = BenchmarkProvenanceFact(
                field=field,
                availability=ProvenanceAvailability.AVAILABLE if value is not None else ProvenanceAvailability.NOT_CAPTURED,
                value=value,
                reason=None if value is not None else "Reconstruction metadata did not capture this field.",
            )
        if environment is not None:
            facts[BenchmarkProvenanceField.DEPENDENCY_VERSIONS] = BenchmarkProvenanceFact(
                field=BenchmarkProvenanceField.DEPENDENCY_VERSIONS,
                availability=(
                    ProvenanceAvailability.AVAILABLE
                    if environment.dependency_versions
                    else ProvenanceAvailability.NOT_CAPTURED
                ),
                value=json.dumps(environment.dependency_versions, sort_keys=True, separators=(",", ":"))
                if environment.dependency_versions else None,
                reason=None if environment.dependency_versions else "Reconstruction metadata did not capture dependency versions.",
            )
        return BenchmarkProvenance(facts=tuple(facts[field] for field in sorted(facts, key=lambda item: item.value)))

    def _finish_failure(
        self,
        trial: BenchmarkTrial,
        status: BenchmarkTrialStatus,
        diagnostic: BenchmarkDiagnostic,
    ) -> BenchmarkTrial:
        failed = trial.model_copy(update={
            "status": status,
            "completed_at": datetime.now(timezone.utc),
            "failures": trial.failures + (diagnostic,),
        })
        self.state_store.update_benchmark_trial(trial.trial_id, failed)
        return failed