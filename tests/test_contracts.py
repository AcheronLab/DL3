import json

import pydantic
import pytest
from pydantic import ValidationError

from drone3d.contracts import ContractModel


class ExampleContract(ContractModel):
    name: str
    count: int


def test_contract_model_can_be_imported():
    assert ContractModel is not None


def test_test_model_inherits_contract_model():
    assert issubclass(ExampleContract, ContractModel)


def test_valid_input_is_validated():
    model = ExampleContract(name="example", count=3)

    assert model.name == "example"
    assert model.count == 3


def test_invalid_input_is_rejected():
    with pytest.raises(ValidationError):
        ExampleContract(name="example", count="3")


def test_unexpected_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        ExampleContract(name="example", count=3, unexpected=True)


def test_model_serializes_to_dictionary_and_json():
    model = ExampleContract(name="example", count=3)

    expected = {"name": "example", "count": 3}
    assert model.model_dump() == expected

    serialized_json = model.model_dump_json()
    assert json.loads(serialized_json) == expected


def test_pydantic_major_version_is_v2():
    major_version = int(pydantic.__version__.split(".", 1)[0])
    assert major_version == 2
