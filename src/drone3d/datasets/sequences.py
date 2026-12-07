"""Bounded-memory ordered image sequences for downstream processing."""

from collections import deque
from dataclasses import dataclass, replace
from typing import Iterable, Iterator

from drone3d.contracts import Timestamp

from .models import ObservationKind
from .reader import InvalidReaderQueryError
from .synchronization import SynchronizedGroup
from .temporal import ClockTimeline, TimedObservation


@dataclass(frozen=True)
class FrameSequence:
    """One overlapping or disjoint window of observed image frames."""

    frames: tuple[TimedObservation, ...]
    temporal_gaps_ns: tuple[int, ...]
    imu_associations: tuple[SynchronizedGroup, ...] | None = None
    unmatched_imu_observations: tuple[TimedObservation, ...] = ()

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("frame sequence cannot be empty")
        if any(frame.observation.kind is not ObservationKind.IMAGE_FRAME for frame in self.frames):
            raise ValueError("frame sequences contain image observations only")
        timeline = ClockTimeline.from_timestamp(self.frames[0].timeline_timestamp)
        revision = (
            self.frames[0].observation.dataset_id,
            self.frames[0].observation.import_id,
        )
        previous = self.frames[0].timeline_timestamp.value_ns
        for frame in self.frames[1:]:
            if (frame.observation.dataset_id, frame.observation.import_id) != revision:
                raise ValueError("frame sequence cannot cross dataset import revisions")
            if ClockTimeline.from_timestamp(frame.timeline_timestamp) != timeline:
                raise ValueError("frame sequence must use one clock timeline")
            current = frame.timeline_timestamp.value_ns
            if current < previous:
                raise ValueError("frame sequence must be ordered ascending")
            previous = current
        if any(gap < 0 for gap in self.temporal_gaps_ns):
            raise ValueError("temporal gaps cannot be negative")
        if any(
            item.observation.kind not in {
                ObservationKind.IMU_SAMPLE,
                ObservationKind.IMU_BATCH,
            }
            for item in self.unmatched_imu_observations
        ):
            raise ValueError("unmatched sequence observations must be IMU records")
        if self.imu_associations is not None:
            if len(self.imu_associations) != len(self.frames):
                raise ValueError("one IMU association is required per frame")
            for frame, group in zip(self.frames, self.imu_associations, strict=True):
                if (
                    group.image is None
                    or group.image.observation.observation_id
                    != frame.observation.observation_id
                ):
                    raise ValueError("IMU association does not reference its sequence frame")

    @property
    def start_timestamp(self) -> Timestamp:
        return self.frames[0].timeline_timestamp

    @property
    def end_timestamp(self) -> Timestamp:
        return self.frames[-1].timeline_timestamp


def iter_frame_sequences(
    images: Iterable[TimedObservation],
    *,
    sequence_length: int,
    stride: int = 1,
    temporal_stride_ns: int | None = None,
    window_ns: int | None = None,
    maximum_gap_ns: int | None = None,
    imu_groups: Iterable[SynchronizedGroup] | None = None,
) -> Iterator[FrameSequence]:
    """Yield fixed-length windows without assuming a camera frame rate.

    ``stride`` counts frames between sequence starts. ``window_ns`` limits the
    observed first-to-last timestamp span. ``maximum_gap_ns`` only reports
    intervals exceeding a caller-provided threshold; it never creates frames.
    """
    for name, value in (("sequence_length", sequence_length), ("stride", stride)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise InvalidReaderQueryError(f"{name} must be a positive integer")
    for name, value in (
        ("temporal_stride_ns", temporal_stride_ns),
        ("window_ns", window_ns),
        ("maximum_gap_ns", maximum_gap_ns),
    ):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < (1 if name == "temporal_stride_ns" else 0)
        ):
            adjective = "positive" if name == "temporal_stride_ns" else "nonnegative"
            raise InvalidReaderQueryError(f"{name} must be a {adjective} integer")
    if temporal_stride_ns is not None and stride != 1:
        raise InvalidReaderQueryError(
            "use either frame stride or temporal_stride_ns, not both"
        )

    group_iterator = iter(imu_groups) if imu_groups is not None else None
    next_group = next(group_iterator, None) if group_iterator is not None else None
    pending_unmatched_imu: list[TimedObservation] = []
    buffer: deque[
        tuple[TimedObservation, SynchronizedGroup | None, tuple[TimedObservation, ...]]
    ] = deque()
    timeline: ClockTimeline | None = None
    revision: tuple[str, str | None] | None = None
    seen = 0
    next_temporal_start: int | None = None
    pending_sequence: FrameSequence | None = None

    def next_image_group() -> tuple[SynchronizedGroup | None, tuple[TimedObservation, ...]]:
        nonlocal next_group
        while next_group is not None and next_group.image is None:
            if next_group.imu is not None:
                pending_unmatched_imu.append(next_group.imu)
            next_group = next(group_iterator, None)
        group = next_group
        if group is not None:
            next_group = next(group_iterator, None)
        unmatched = tuple(pending_unmatched_imu)
        pending_unmatched_imu.clear()
        return group, unmatched

    for image in images:
        if image.observation.kind is not ObservationKind.IMAGE_FRAME:
            raise InvalidReaderQueryError("frame sequences accept image-frame observations only")
        current_timeline = ClockTimeline.from_timestamp(image.timeline_timestamp)
        current_revision = (
            image.observation.dataset_id,
            image.observation.import_id,
        )
        if timeline is None:
            timeline = current_timeline
        elif timeline != current_timeline:
            raise InvalidReaderQueryError("frame sequence contains incompatible clock timelines")
        if revision is None:
            revision = current_revision
        elif revision != current_revision:
            raise InvalidReaderQueryError("frame sequence cannot cross dataset import revisions")
        if buffer and image.timeline_timestamp.value_ns < buffer[-1][0].timeline_timestamp.value_ns:
            raise InvalidReaderQueryError("frame observations must be ordered ascending")

        group = None
        unmatched_imu: tuple[TimedObservation, ...] = ()
        if group_iterator is not None:
            group, unmatched_imu = next_image_group()
            if group is None:
                raise InvalidReaderQueryError("IMU groups ended before the image stream")
            assert group.image is not None
            if (
                group.image.observation.observation_id
                != image.observation.observation_id
            ):
                raise InvalidReaderQueryError(
                    "IMU groups must correspond to the image stream in the same order"
                )
            if ClockTimeline.from_timestamp(
                group.image.timeline_timestamp
            ) != current_timeline:
                raise InvalidReaderQueryError("IMU groups use a different clock timeline")

        buffer.append((image, group, unmatched_imu))
        if len(buffer) > sequence_length:
            buffer.popleft()
        if len(buffer) == sequence_length:
            start_index = seen - sequence_length + 1
            frame_stride_matches = (
                temporal_stride_ns is None and start_index % stride == 0
            )
            temporal_stride_matches = temporal_stride_ns is not None and (
                next_temporal_start is None
                or buffer[0][0].timeline_timestamp.value_ns >= next_temporal_start
            )
            if frame_stride_matches or temporal_stride_matches:
                frames = tuple(item[0] for item in buffer)
                duration = (
                    frames[-1].timeline_timestamp.value_ns
                    - frames[0].timeline_timestamp.value_ns
                )
                if window_ns is None or duration <= window_ns:
                    gaps: tuple[int, ...] = ()
                    if maximum_gap_ns is not None:
                        gaps = tuple(
                            current.timeline_timestamp.value_ns
                            - previous.timeline_timestamp.value_ns
                            for previous, current in zip(frames, frames[1:])
                            if current.timeline_timestamp.value_ns
                            - previous.timeline_timestamp.value_ns
                            > maximum_gap_ns
                        )
                    associations = (
                        tuple(item[1] for item in buffer if item[1] is not None)
                        if group_iterator is not None
                        else None
                    )
                    sequence = FrameSequence(
                        frames=frames,
                        temporal_gaps_ns=gaps,
                        imu_associations=associations,
                        unmatched_imu_observations=tuple(
                            unmatched
                            for item in buffer
                            for unmatched in item[2]
                        ),
                    )
                    if pending_sequence is not None:
                        yield pending_sequence
                    pending_sequence = sequence
                    if temporal_stride_ns is not None:
                        next_temporal_start = (
                            buffer[0][0].timeline_timestamp.value_ns + temporal_stride_ns
                        )
        seen += 1

    if group_iterator is not None:
        extra_group, trailing_unmatched = next_image_group()
        if extra_group is not None:
            raise InvalidReaderQueryError("IMU groups contain images absent from the frame stream")
        if pending_sequence is not None and trailing_unmatched:
            pending_sequence = replace(
                pending_sequence,
                unmatched_imu_observations=(
                    pending_sequence.unmatched_imu_observations + trailing_unmatched
                ),
            )
    if pending_sequence is not None:
        yield pending_sequence
