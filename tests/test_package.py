import tomllib
from pathlib import Path

import drone3d


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_package_can_be_imported():
    assert drone3d is not None


def test_package_exposes_valid_version_string():
    assert isinstance(drone3d.__version__, str)
    parts = drone3d.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)


def test_package_version_matches_project_metadata():
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as pyproject_file:
        project_metadata = tomllib.load(pyproject_file)["project"]

    assert drone3d.__version__ == project_metadata["version"]
