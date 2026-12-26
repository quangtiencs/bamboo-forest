"""`pytest_test`: one Bazel test per file of python/tests."""

load("@rules_python//python:defs.bzl", "py_test")

def pytest_test(name, src, deps = [], data = [], **kwargs):
    """Runs pytest on `src` (a path relative to python/) with python/pyproject.toml.

    Args:
      name: target name.
      src: the test file, e.g. "tests/test_forest.py".
      deps: Python libraries the file imports.
      data: files the tests read.
      **kwargs: passed to py_test (size, tags, shard_count, ...).
    """
    py_test(
        name = name,
        srcs = [src, Label("//bazel:pytest_main.py")],
        main = Label("//bazel:pytest_main.py"),
        args = [src],
        data = data + ["pyproject.toml", "tests/conftest.py"],
        env = {"PYTHONDONTWRITEBYTECODE": "1"},
        deps = deps,
        **kwargs
    )
