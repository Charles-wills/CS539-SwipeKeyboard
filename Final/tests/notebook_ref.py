"""
    The reference implementation for the equivalence tests: P3/model.ipynb's definition cells executed into a
    namespace on the CPU (the notebook is read, never modified), and P3/context_lm imported under another name.
"""
import ast
import importlib.util
import json
import sys

import torch

# cells that only define things (cell 1 also seeds and prints; cell 3 reads the cached QWERTY layout). The others
# load data, train or evaluate.
DEFINITION_CELLS = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25, 26]
FUNCTIONS_FROM = {35: ("kept_rows", "export_candidate_sets")}


def load_notebook(path):
    cells = ["".join(c["source"]) for c in json.load(open(path))["cells"]]
    ns = {"__name__": "model_ipynb"}

    for i in DEFINITION_CELLS:
        exec(compile(cells[i], f"{path}#cell{i}", "exec"), ns)

        if i == 1:  # every later default argument binds the CPU, as the tests' swipe package does
            ns["DEVICE"] = torch.device("cpu")
            ns["AMP_ENABLED"] = False

    for i, names in FUNCTIONS_FROM.items():
        tree = ast.parse(cells[i])
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        exec(compile(tree, f"{path}#cell{i}", "exec"), ns)

    ns["CELLS"] = cells
    return ns


def import_p3_context_lm(directory, name="p3_context_lm"):
    if name in sys.modules:
        return sys.modules[name]

    spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                  submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True

    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous

    return module


def plain(value):
    """Tuples as lists, recursively, so a notebook dict compares equal to its TOML file."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value
