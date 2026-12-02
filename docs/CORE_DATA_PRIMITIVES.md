# Core Data Contract Architecture

The public, hardware-independent Pydantic contracts live in `drone3d.contracts`. They inherit the strict `ContractModel`: unknown fields are rejected, assignments are validated, and values are not generally coerced. They describe metadata and values, not persistence, network transport, image buffers, or reconstruction algorithms.

## Timestamps and synchronization

`Nanoseconds` and `Timestamp.value_ns` represent signed 64-bit nanoseconds. Python models hold integers. JSON serialization writes every nanosecond value as a canonical base-10 string, including synchronization offsets and uncertainty, so JavaScript consumers do not round unsafe integers. Validation accepts a Python integer or canonical decimal string; it rejects booleans, floats, malformed strings, and values outside `[-2^63, 2^63 - 1]`.

Every `Timestamp` requires a nonblank `clock_id`, `ClockDomain`, and `TimestampSemantics`:

- `unix_epoch`: wall-clock nanoseconds from the Unix epoch.
- `host_monotonic`: nanoseconds from a host monotonic origin.
- `device`: device-native clock; each distinct device clock has its own ID.
- Semantics identify `capture`, exposure start/midpoint/end, sensor/device sample, device report, host receive, or processing event.

`TimestampAssociation` always retains `source_timestamp`. With no alignment fields it means unsynchronized; no comparison or conversion is implied. A synchronized association must provide both `aligned_timestamp` and `ClockSynchronization`. The synchronization identifies both clock domains and IDs and declares `target_ns = source_ns + offset_ns`; aligned time must agree with this mapping and retain the event semantics. `uncertainty_ns` is a nonnegative absolute error bound, not a standard deviation. An offset alone does not model clock drift or an offset's validity interval.

Image frames, IMU samples, telemetry, and poses use timestamp associations so source times survive alignment. Consumers must not compare different clock IDs or domains unless a matching synchronization is supplied.

## Coordinate frames and geometry

`CoordinateFrame` contains the Phase 0 canonical, right-handed conventions:

- `world_enu`: X East, Y North, Z Up.
- `camera_optical`: X right, Y down, Z forward.
- `drone_body_flu`: X forward, Y left, Z Up.

`Vector3` contains finite components. `Position3D.coordinates_m` is in meters and names its frame. `VectorMeasurement` adds an explicit unit, frame, and provenance. `ScalarMeasurement` adds a unit and provenance. `PositionMeasurement` and `OrientationMeasurement` attach provenance to positions and rotations.

`QuaternionWXYZ` stores `(w, x, y, z)`. Its norm must be within `1e-6` of one; it is not silently normalized. Both `q` and `-q` are accepted and the supplied sign is preserved; they represent the same rotation. Producers may maintain sign continuity across a sequence.

`RigidTransform` is a finite, row-major 4x4 homogeneous matrix with a proper orthonormal rotation, determinant +1, and last row `(0, 0, 0, 1)` within `1e-6`. It is named `T_destination_source`: it maps source-frame coordinates into destination-frame coordinates. Composition is `T_A_B @ T_B_C = T_A_C`; `left.compose(right)` computes `left @ right`, applying `right` first. `inverse()` returns the reversed mapping. No geometry dependency is used.

`CameraPose` is `T_world_camera`; `DronePose` is `T_world_body`. Both carry timestamp, provenance, and `ScaleStatus` (`metric`, `relative`, `unknown`, `estimated`, `externally_calibrated`); the default is `unknown`. A camera calibration's `camera_to_body` field is named by its direction and must be `T_body_camera`.

## Image metadata

`ImageFrameMetadata` identifies a frame, nonnegative sequence number, camera, capture time, optional host receive time, positive image resolution, pixel format, color space, channel layout, and optional nonnegative exposure duration and scalar camera metadata. Its coordinate-frame reference is `camera_optical`. Format/layout combinations are checked; RGB channel order does not imply a particular transfer function, while YUV requires a BT.601, BT.709, or BT.2020 color space. Metadata never contains raw image bytes; image payload ownership and storage are separate.

## IMU

`IMUSample` identifies its sensor and frame, carries a sensor/device-sample timestamp, and requires accelerometer and gyroscope `VectorMeasurement`s. Acceleration is `m/s^2`, angular velocity is `rad/s`, and optional magnetic field is `T`; vectors must use the sample frame and retain provenance. `IMUSampleBatch` requires nonempty, unique, ordered samples from one sensor, source clock identity, and coordinate frame. It does not interpolate, resample, or synchronize them.

## Camera calibration

`CameraCalibration` binds a camera ID and image resolution to a finite 3x3 row-major intrinsic matrix, lens distortion, `T_body_camera`, provenance, optional calibration timestamp, and scalar metadata. Focal lengths must be positive and the intrinsic matrix's last row is `(0, 0, 1)`. Resolution dimensions are positive.

`LensDistortion` accepts no coefficients for `none`; 4, 5, 8, 12, or 14 coefficients for `brown_conrady`; and 4 for `equidistant_fisheye`. Brown-Conrady order follows `(k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y)`, truncated to the selected supported length. Equidistant fisheye order is `(k1, k2, k3, k4)`. Values must be finite. These are stored conventions only; no calibration or image undistortion is performed.

## Telemetry and provenance

`DataProvenance` distinguishes `directly_measured`, `device_reported`, `calculated`, `visual_estimated`, and `ai_estimated`. These labels describe origin, not accuracy or uncertainty. Every reported scalar, vector, position, orientation, and flight state carries provenance.

`TelemetrySample` identifies the device and source timestamp. Position, orientation, linear/angular velocity, battery percent/voltage, flight state, altitude, and temperature are optional. Values use `m`, `m/s`, `rad/s`, `%`, `V`, and `Cel` as appropriate; battery percent is constrained to 0–100. Position uses `world_enu`; orientation maps `drone_body_flu` into `world_enu`. `unsupported_fields` explicitly records known unsupported fields and cannot overlap populated values. An absent field means unavailable/not reported, not zero. The generic flight-state enum is a normalized contract vocabulary, not a claim that a particular aircraft reports those states.

In particular, these schemas do not assert Tello support for IMU, position, orientation, voltage, or flight-state fields. Hardware adapters must report actual capabilities and provenance; no SDK mapping or unit conversion is included here.

## JSON examples

```python
from drone3d.contracts import ClockDomain, Timestamp, TimestampSemantics

timestamp = Timestamp(
	value_ns=9_007_199_254_740_993,
	clock_domain=ClockDomain.DEVICE,
	clock_id="camera-1-clock",
	semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
)
timestamp.model_dump_json()
# {"value_ns":"9007199254740993", ...}
```

An unsynchronized observation is explicit and retains the original clock:

```python
from drone3d.contracts import TimestampAssociation

observation = TimestampAssociation(source_timestamp=timestamp)
assert not observation.is_synchronized
```

An aligned observation supplies both the target timestamp and its clock mapping:

```python
from drone3d.contracts import ClockSynchronization, TimestampAssociation

mapping = ClockSynchronization(
	source_clock_domain=ClockDomain.DEVICE,
	source_clock_id="camera-1-clock",
	target_clock_domain=ClockDomain.HOST_MONOTONIC,
	target_clock_id="host-clock",
	offset_ns="-1200",
	uncertainty_ns="250",
)
aligned = Timestamp(
	value_ns=9_007_199_254_739_793,
	clock_domain=ClockDomain.HOST_MONOTONIC,
	clock_id="host-clock",
	semantics=timestamp.semantics,
)
observation = TimestampAssociation(
	source_timestamp=timestamp,
	aligned_timestamp=aligned,
	synchronization=mapping,
)
```

Call `model_dump_json()` for wire JSON and `model_validate_json()` to restore contracts. Nanosecond strings are parsed back to Python integers. Plain `model_dump()` is a Python representation and retains integer nanoseconds.

## Boundaries and open integration work

These contracts do not implement clock estimation/drift correction, uncertainty propagation, calibration solving, payload storage, interpolation, Tello communication, or capability discovery. Device-native field mappings, per-camera instance/frame identity beyond `camera_id`, covariance representation for poses and IMU samples, and synchronization validity intervals remain integration decisions. Adapters must convert external conventions explicitly and retain raw source timestamps and provenance.
