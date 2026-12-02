# Core Data Primitive Conventions

This note records decisions for the reusable primitives in `drone3d.contracts.primitives`. Domain schemas remain out of scope.

## Timestamps

`Timestamp.value_ns` is a signed 64-bit integer in Python. JSON encodes it as a canonical base-10 string, including for values that JavaScript cannot represent exactly as a number. The Pydantic validator accepts Python integers or canonical decimal strings and rejects booleans, floats, noncanonical strings, and values outside `[-2^63, 2^63 - 1]`.

Every timestamp requires a clock domain and event semantics:

- `unix_epoch`: nanoseconds from the Unix epoch; this is the wall-clock domain.
- `host_monotonic`: nanoseconds from a host monotonic clock origin; not directly comparable to epoch timestamps.
- `device`: device-native clock; `clock_id` is required so different device clocks are not implicitly treated as interchangeable.

Semantics distinguish exposure start/midpoint/end, sensor sample, device report, host receive, and processing event. Producers must select the event their timestamp actually denotes; no synchronization or clock conversion is implied by these primitives.

## Coordinate frames

Canonical identifiers preserve Phase 0 conventions:

- `world_enu`: right-handed, X East, Y North, Z Up.
- `camera_optical`: X right, Y down, Z forward.
- `drone_body_flu`: X forward, Y left, Z Up.

Transforms retain `T_A_B` meaning “maps coordinates from frame B into frame A.” These enum members name canonical frame conventions; they do not yet identify individual camera instances or implement transforms.

## Units and provenance

Units use compact, explicit symbols. Canonical geometric and inertial quantities use SI units and radians; pixels, percent, volts, and degrees Celsius are included for image dimensions and common telemetry. A future adapter may preserve a device-native value with its source unit and separately provide a normalized SI value; no conversion is performed here.

Provenance is one of directly measured, device reported, calculated, visual estimated, or AI estimated. These labels describe origin, not accuracy or uncertainty.
