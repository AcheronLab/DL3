"""Deterministic synthetic scenes for testing the real two-view SfM pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin


@dataclass(frozen=True)
class SyntheticCamera:
    fx: float
    fy: float
    cx: float
    cy: float

    def intrinsics(self) -> tuple[tuple[float, float, float], ...]:
        return (
            (self.fx, 0.0, self.cx),
            (0.0, self.fy, self.cy),
            (0.0, 0.0, 1.0),
        )


@dataclass(frozen=True)
class SyntheticScene:
    width: int
    height: int
    points_world: object
    camera1_rotation_world: object
    camera1_translation_world: object
    camera2_rotation_world: object
    camera2_translation_world: object
    camera: SyntheticCamera
    seed: int
    view1: object = None
    view2: object = None

    def as_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "camera": {"fx": self.camera.fx, "fy": self.camera.fy, "cx": self.camera.cx, "cy": self.camera.cy},
            "seed": self.seed,
        }


def _rotation_x(angle: float) -> object:
    import numpy as np
    c, s = cos(angle), sin(angle)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def _rotation_y(angle: float) -> object:
    import numpy as np
    c, s = cos(angle), sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)


def generate_synthetic_scene(
    *,
    seed: int = 314159,
    width: int = 640,
    height: int = 480,
    point_count: int = 1600,
    baseline_m: float = 0.28,
    yaw_radians: float = 0.12,
    planar: bool = False,
    pure_rotation: bool = False,
    insufficient_texture: bool = False,
) -> SyntheticScene:
    """Generate projected RGB views and a known non-coplanar 3D scene."""
    import numpy as np
    from PIL import Image, ImageDraw

    if width != 640 or height != 480:
        raise ValueError("synthetic SfM scene dimensions must be 640 x 480")

    rng = np.random.default_rng(seed)
    camera = SyntheticCamera(fx=520.0, fy=520.0, cx=320.0, cy=240.0)

    grid_size = int(point_count ** 0.5)
    grid_x, grid_y = np.meshgrid(
        np.linspace(-2.1, 2.1, grid_size),
        np.linspace(-1.6, 1.6, grid_size),
    )
    x = grid_x.ravel()[:point_count]
    y = grid_y.ravel()[:point_count]
    z = 6.5 + 1.6 * np.sin(grid_x.ravel()[:point_count] * 1.2) + 0.9 * np.cos(grid_y.ravel()[:point_count] * 1.4)
    z += rng.normal(0.0, 0.08, point_count)
    if planar:
        z[:] = 6.5

    points_world = np.column_stack((x, y, z)).astype(np.float64)
    camera1_rotation_world = np.eye(3, dtype=np.float64)
    camera1_translation_world = np.zeros(3, dtype=np.float64)

    if pure_rotation:
        baseline_m = 0.0
    rotation_y = _rotation_y(yaw_radians)
    rotation_x = _rotation_x(-0.018)
    camera2_rotation_world = rotation_x @ rotation_y
    camera2_translation_world = np.array((baseline_m, -0.025 * baseline_m, 0.0), dtype=np.float64)

    def render(rotation: object, translation: object) -> Image.Image:
        yy, xx = np.indices((height, width))
        image_array = np.stack(
            (
                (40 + ((xx // 20 + yy // 20) % 2) * 160).astype(np.uint8),
                (70 + ((xx // 13) % 3) * 45).astype(np.uint8),
                (90 + ((yy // 11) % 4) * 35).astype(np.uint8),
            ),
            axis=-1,
        )
        if insufficient_texture:
            image_array[:] = (128, 128, 128)
            return Image.fromarray(image_array, "RGB")

        image = Image.fromarray(image_array, "RGB")

        for row in range(24):
            for column in range(32):
                parity = (row + column) & 1
                color = (36 + 8 * (column % 8), 60 + 7 * (row % 8), 180 if parity else 70)
                left = column * 20
                top = row * 20
                ImageDraw.Draw(image).rectangle(
                    (left, top, min(left + 20, width), min(top + 20, height)),
                    fill=color,
                )

        camera_points = (rotation @ points_world.T).T + translation
        for index, point in enumerate(camera_points):
            z_value = float(point[2])
            if z_value <= 0.05:
                continue
            u = camera.fx * float(point[0]) / z_value + camera.cx
            v = camera.fy * float(point[1]) / z_value + camera.cy
            if not (0 <= u < width and 0 <= v < height):
                continue
            radius = 4 + (index % 6)
            color = (
                230 - (index * 17) % 180,
                40 + (index * 43) % 190,
                60 + (index * 71) % 170,
            )
            draw = ImageDraw.Draw(image)
            draw.rectangle((int(u - radius), int(v - radius), int(u + radius), int(v + radius)), fill=color)

        return image

    view1 = render(camera1_rotation_world, camera1_translation_world)
    view2 = render(camera2_rotation_world, camera2_translation_world)

    scene = SyntheticScene(
        width=width,
        height=height,
        points_world=points_world,
        camera1_rotation_world=camera1_rotation_world,
        camera1_translation_world=camera1_translation_world,
        camera2_rotation_world=camera2_rotation_world,
        camera2_translation_world=camera2_translation_world,
        camera=camera,
        seed=seed,
        view1=view1,
        view2=view2,
    )
    return scene


def render_synthetic_scene_bytes(scene: SyntheticScene, view: int = 1) -> bytes:
    import io
    image = scene.view1 if view == 1 else scene.view2
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
