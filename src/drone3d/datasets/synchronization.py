"""Explicit, non-interpolating associations between images and IMU samples."""

from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain
from typing import Iterable, Iterator

from drone3d.contracts import ClockSynchronization, IMUSample, IMUSampleBatch

from .models import ObservationKind
from .reader import DatasetObservation, InvalidReaderQueryError
from .temporal import (
    ClockTimeline,
    TemporalQuery,
    TimestampAlignment,
    TimedObservation,
    _resolve_timestamp,
)


class MatchKind(str, Enum):
    EXACT = "exact"
    NEAREST = "nearest"
    UNMATCHED_IMAGE = "unmatched_image"
    UNMATCHED_IMU = "unmatched_imu"


@dataclass(frozen=True)
class SynchronizedGroup:
    """One deterministic image/IMU association or an explicit unmatched item."""

    image: TimedObservation | None
    imu: TimedObservation | None
    match_kind: MatchKind
    temporal_distance_ns: int | None
    uncertainty_ns: int | None

    def __post_init__(self) -> None:
        if self.match_kind in {MatchKind.EXACT, MatchKind.NEAREST}:
            if self.image is None or self.imu is None:
                raise ValueError("matched groups require both an image and an IMU sample")
            if self.temporal_distance_ns is None or self.uncertainty_ns is None:
                raise ValueError("matched groups require distance and uncertainty")
            if self.temporal_distance_ns < 0 or self.uncertainty_ns < 0:
                raise ValueError("distance and uncertainty cannot be negative")
            if ClockTimeline.from_timestamp(
                self.image.timeline_timestamp
            ) != ClockTimeline.from_timestamp(self.imu.timeline_timestamp):
                raise ValueError("matched observations must use the same timeline")
            if (
                self.image.observation.dataset_id != self.imu.observation.dataset_id
                or self.image.observation.import_id != self.imu.observation.import_id
            ):
                raise ValueError("matched observations must belong to the same dataset import")
            expected_distance = abs(
                self.image.timeline_timestamp.value_ns
                - self.imu.timeline_timestamp.value_ns
            )
            if expected_distance != self.temporal_distance_ns:
                raise ValueError("reported distance does not match the associated timestamps")
            if (self.match_kind is MatchKind.EXACT) != (expected_distance == 0):
                raise ValueError("exact and nearest match labels must match the temporal distance")
        elif self.match_kind is MatchKind.UNMATCHED_IMAGE:
            if self.image is None or self.imu is not None:
                raise ValueError("unmatched-image groups require only an image")
            if self.temporal_distance_ns is not None or self.uncertainty_ns is None:
                raise ValueError("unmatched-image group metadata is inconsistent")
            if self.uncertainty_ns < 0:
                raise ValueError("uncertainty cannot be negative")
        elif self.match_kind is MatchKind.UNMATCHED_IMU:
            if self.image is not None or self.imu is None:
                raise ValueError("unmatched-IMU groups require only an IMU sample")
            if self.temporal_distance_ns is not None or self.uncertainty_ns is None:
                raise ValueError("unmatched-IMU group metadata is inconsistent")
            if self.uncertainty_ns < 0:
                raise ValueError("uncertainty cannot be negative")


def _validate_timed_item(item: TimedObservation, expected_kind: ObservationKind) -> None:
    allowed = (
        {ObservationKind.IMU_SAMPLE, ObservationKind.IMU_BATCH}
        if expected_kind is ObservationKind.IMU_SAMPLE
        else {expected_kind}
    )
    if item.observation.kind not in allowed:
        raise InvalidReaderQueryError(
            f"expected {expected_kind.value}, received {item.observation.kind.value}"
        )
    if ClockTimeline.from_timestamp(item.timeline_timestamp) != ClockTimeline.from_timestamp(
        item.original_timestamp
    ) and item.mapping is None and item.alignment is TimestampAlignment.SOURCE:
        raise InvalidReaderQueryError("timed observation contains an inconsistent clock mapping")


def _expand_imu(item: TimedObservation) -> Iterator[TimedObservation]:
    if item.observation.kind is ObservationKind.IMU_SAMPLE and isinstance(item.record, IMUSample):
        yield replace(item, sample_id=item.record.sample_id)
        return
    if item.observation.kind is not ObservationKind.IMU_BATCH or not isinstance(
        item.record, IMUSampleBatch
    ):
        raise InvalidReaderQueryError("IMU stream contains a non-IMU observation")

    timeline = ClockTimeline.from_timestamp(item.timeline_timestamp)
    mappings: tuple[ClockSynchronization, ...] = ()
    if item.mapping is not None and item.alignment is TimestampAlignment.EXPLICIT_MAPPING:
        mappings = (item.mapping,)
    query = TemporalQuery(timeline=timeline, mappings=mappings)
    for sample in item.record.samples:
        source = sample.timestamp.source_timestamp
        aligned, alignment, uncertainty, mapping = _resolve_timestamp(
            source, sample.timestamp, query
        )
        yield replace(
            item,
            original_timestamp=source,
            timeline_timestamp=aligned,
            alignment=alignment,
            uncertainty_ns=uncertainty,
            record=sample,
            mapping=mapping,
            sample_id=sample.sample_id,
        )


def _unmatched_imu(item: TimedObservation) -> SynchronizedGroup:
    return SynchronizedGroup(
        image=None,
        imu=item,
        match_kind=MatchKind.UNMATCHED_IMU,
        temporal_distance_ns=None,
        uncertainty_ns=item.uncertainty_ns,
    )


def iter_synchronized_groups(
    images: Iterable[TimedObservation],
    imu_observations: Iterable[TimedObservation],
    *,
    maximum_temporal_distance_ns: int,
) -> Iterator[SynchronizedGroup]:
    """Greedily match each ordered image to one nearest available IMU sample.

    Inputs must be ascending temporal query results on the same timeline.
    A batch is considered sample-by-sample, but each sample retains the
    original batch observation identity. No sample is reused or interpolated.
    Unmatched IMU items are emitted explicitly as ``UNMATCHED_IMU`` groups.
    """
    if (
        isinstance(maximum_temporal_distance_ns, bool)
        or not isinstance(maximum_temporal_distance_ns, int)
        or maximum_temporal_distance_ns < 0
    ):
        raise InvalidReaderQueryError("maximum temporal distance must be a nonnegative integer")

    image_iterator = iter(images)
    imu_iterator = iter(chain.from_iterable(_expand_imu(item) for item in imu_observations))
    next_imu = next(imu_iterator, None)
    last_image_time: int | None = None
    last_imu_time: int | None = None
    timeline: ClockTimeline | None = None
    revision: tuple[str, str | None] | None = None

    def check_timeline(item: TimedObservation, expected: ObservationKind, last: int | None) -> int:
        nonlocal timeline, revision
        _validate_timed_item(item, expected)
        current_revision = (item.observation.dataset_id, item.observation.import_id)
        if revision is None:
            revision = current_revision
        elif revision != current_revision:
            raise InvalidReaderQueryError("synchronization inputs cannot cross dataset import revisions")
        item_timeline = ClockTimeline.from_timestamp(item.timeline_timestamp)
        if timeline is None:
            timeline = item_timeline
        elif timeline != item_timeline:
            raise InvalidReaderQueryError("image and IMU observations use different timelines")
        value = item.timeline_timestamp.value_ns
        if last is not None and value < last:
            raise InvalidReaderQueryError("synchronization inputs must be ordered ascending")
        return value

    if next_imu is not None:
        last_imu_time = check_timeline(next_imu, ObservationKind.IMU_SAMPLE, None)
    for image in image_iterator:
        image_time = check_timeline(image, ObservationKind.IMAGE_FRAME, last_image_time)
        last_image_time = image_time
        lower = image_time - maximum_temporal_distance_ns
        upper = image_time + maximum_temporal_distance_ns

        while next_imu is not None and next_imu.timeline_timestamp.value_ns < lower:
            yield _unmatched_imu(next_imu)
            next_imu = next(imu_iterator, None)
            if next_imu is not None:
                last_imu_time = check_timeline(next_imu, ObservationKind.IMU_SAMPLE, last_imu_time)

        best: TimedObservation | None = None
        best_key: tuple[int, int, str, str, str] | None = None
        while next_imu is not None and next_imu.timeline_timestamp.value_ns <= upper:
            candidate = next_imu
            distance = abs(candidate.timeline_timestamp.value_ns - image_time)
            key = (
                distance,
                candidate.timeline_timestamp.value_ns,
                candidate.observation.kind.value,
                candidate.observation.observation_id,
                candidate.sample_id or "",
            )
            if best_key is None or key < best_key:
                if best is not None:
                    yield _unmatched_imu(best)
                best, best_key = candidate, key
            else:
                yield _unmatched_imu(candidate)

            next_imu = next(imu_iterator, None)
            if next_imu is not None:
                last_imu_time = check_timeline(next_imu, ObservationKind.IMU_SAMPLE, last_imu_time)

        if best is None:
            yield SynchronizedGroup(
                image=image,
                imu=None,
                match_kind=MatchKind.UNMATCHED_IMAGE,
                temporal_distance_ns=None,
                uncertainty_ns=image.uncertainty_ns,
            )
        else:
            distance = abs(best.timeline_timestamp.value_ns - image_time)
            yield SynchronizedGroup(
                image=image,
                imu=best,
                match_kind=MatchKind.EXACT if distance == 0 else MatchKind.NEAREST,
                temporal_distance_ns=distance,
                uncertainty_ns=image.uncertainty_ns + best.uncertainty_ns,
            )

    while next_imu is not None:
        yield _unmatched_imu(next_imu)
        next_imu = next(imu_iterator, None)
        if next_imu is not None:
            last_imu_time = check_timeline(next_imu, ObservationKind.IMU_SAMPLE, last_imu_time)
