"""Application-independent reconstruction evaluation orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Protocol, Sequence

from drone3d.contracts import (
    EvaluationPoseSample,
    EvaluationProvenance,
    EvaluationReport,
    EvaluationReportStatus,
    EvaluationRequest,
    EvaluationRequestStatus,
    EvaluationWarning,
    MetricStatus,
)
from drone3d.evaluation.correspondence import validate_evaluation_inputs
from drone3d.evaluation.metrics import MetricEngine


class PredictionResolver(Protocol):
    def __call__(self, request: EvaluationRequest) -> Sequence[EvaluationPoseSample] | None: ...


class GroundTruthResolver(Protocol):
    def __call__(self, request: EvaluationRequest) -> Sequence[EvaluationPoseSample] | None: ...


class EvaluationOrchestrationService:
    """Resolve inputs, validate, correlate frames, execute metrics, and report."""

    def __init__(
        self,
        *,
        prediction_resolver: Callable[[EvaluationRequest], Sequence[EvaluationPoseSample] | None],
        ground_truth_resolver: Callable[[EvaluationRequest], Sequence[EvaluationPoseSample] | None],
        metric_engine: MetricEngine | None = None,
        software_version: str | None = None,
    ) -> None:
        self.prediction_resolver = prediction_resolver
        self.ground_truth_resolver = ground_truth_resolver
        self.metric_engine = metric_engine or MetricEngine()
        self.software_version = software_version

    def execute(
        self,
        request: EvaluationRequest,
        *,
        metric_ids: Sequence[str],
        metric_configuration: dict[str, dict[str, object]] | None = None,
    ) -> EvaluationReport:
        warnings: list[EvaluationWarning] = []
        prediction_poses = self.prediction_resolver(request)
        ground_truth_poses = self.ground_truth_resolver(request)

        unresolved_reference = False
        if prediction_poses is None:
            unresolved_reference = True
            warnings.append(EvaluationWarning(
                code="missing_prediction_reference",
                message="Prediction reference could not be resolved.",
            ))
            prediction_poses = ()
        if ground_truth_poses is None:
            unresolved_reference = True
            warnings.append(EvaluationWarning(
                code="missing_ground_truth_reference",
                message="Ground-truth reference could not be resolved.",
            ))
            ground_truth_poses = ()

        validation = validate_evaluation_inputs(
            request,
            prediction_poses=prediction_poses,
            ground_truth_poses=ground_truth_poses,
        )

        if unresolved_reference or validation.status is EvaluationRequestStatus.REJECTED:
            metric_report = self.metric_engine.execute(
                request,
                prediction_poses,
                ground_truth_poses,
                metric_ids=(),
                configuration=metric_configuration,
            )
            status = EvaluationReportStatus.INVALID
        else:
            metric_report = self.metric_engine.execute(
                request,
                prediction_poses,
                ground_truth_poses,
                metric_ids=metric_ids,
                configuration=metric_configuration,
            )
            statuses = tuple(result.status for result in metric_report.results)
            if not statuses:
                status = EvaluationReportStatus.INVALID
            elif any(status_value in {
                MetricStatus.INVALID_INPUT,
                MetricStatus.INSUFFICIENT_DATA,
                MetricStatus.FAILED,
                MetricStatus.NOT_SUPPORTED,
            } for status_value in statuses):
                status = EvaluationReportStatus.PARTIAL
            elif any(status_value is MetricStatus.PARTIAL for status_value in statuses):
                status = EvaluationReportStatus.PARTIAL
            else:
                status = EvaluationReportStatus.SUCCEEDED

        import platform

        return EvaluationReport(
            evaluation_id=request.evaluation_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            request=request,
            status=status,
            validation=validation,
            metric_report=metric_report,
            provenance=EvaluationProvenance(
                software_version=self.software_version,
                runtime_name="cpython",
                runtime_version=platform.python_version(),
                backend="cpu",
                dataset_import_id=request.dataset_import_id,
            ),
            warnings=tuple(warnings),
        )
