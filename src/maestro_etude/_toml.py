"""tomllib on 3.11+, tomli before that."""

try:
    import tomllib as _impl
except ModuleNotFoundError:  # Python 3.10
    import tomli as _impl  # type: ignore[no-redef]

loads = _impl.loads


def load_path(path) -> dict:
    with open(path, "rb") as f:
        return _impl.load(f)
