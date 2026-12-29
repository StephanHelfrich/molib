import types

import pytest

import molib
import molib.algorithms.approximations
import molib.algorithms.exact_methods
import molib.core.quality_indicators

PACKAGES = [molib, molib.core, molib.scalarizations, molib.problems, molib.algorithms,
            molib.algorithms.approximations, molib.algorithms.exact_methods, molib.core.quality_indicators]


@pytest.mark.parametrize("package", PACKAGES, ids=lambda package: package.__name__)
def test_all_lists_existing_names_of_molib(package):
    assert len(set(package.__all__)) == len(package.__all__)
    for name in package.__all__:
        member = getattr(package, name)
        origin = member.__name__ if isinstance(member, types.ModuleType) else type(member).__module__
        if isinstance(member, (type, types.FunctionType)):
            origin = member.__module__
        assert origin.split(".")[0] == "molib"


def test_star_import_exports_only_the_public_api():
    namespace = {}
    exec("from molib import *", namespace)
    assert set(namespace) - {"__builtins__"} == set(molib.__all__)
    assert {"Problem", "Image", "implements", "solve", "WeightedSum"} <= set(namespace)
    assert not {"np", "List", "TypeVar", "add_point", "TOL"} & set(namespace)
