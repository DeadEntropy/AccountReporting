"""Config helpers: list parsing, and where the config file and the paths it names are.

Data root: when the environment variable BK_DATA_ROOT is set, every **relative** path the config names is relative to
it, including the default location of the config file itself (`config/config.ini`). One config.ini, written with
relative paths, then works on every machine and in every container: each process only says where the root is
(`F:\\` on Windows, `/finance` in a container, a DEV clone for tests). Absolute paths are used as written. Without
BK_DATA_ROOT nothing changes: relative paths are relative to the working directory, as before.
"""

import ast
import os

DATA_ROOT_ENV = "BK_DATA_ROOT"

source = r"config/config.ini"  # default location of config.ini; relative, so resolved like any other path


def parse_list(item, strip=True):
    if strip:
        return [n.strip() for n in ast.literal_eval(item)]
    return ast.literal_eval(item)


def data_root():
    """The data root from BK_DATA_ROOT, or None when it isn't set (or is empty)."""
    return os.environ.get(DATA_ROOT_ENV) or None


def resolve(path):
    """`path` as given if it is absolute or no data root is set, else joined to the data root."""
    path = os.fspath(path)
    root = data_root()
    if root is None or os.path.isabs(path):
        return path
    return os.path.join(root, path)


def config_source():
    """Where to read config.ini: `source`, resolved against the data root when one is set."""
    return resolve(source)


def get_path(config, key, root="folder_root"):
    """The path in `config[key]`, joined to the section's `root` entry (default `folder_root`) when it has one, then
    resolved against the data root (see `resolve`)."""
    if root in config:
        return resolve(os.path.join(config[root], config[key]))
    return resolve(config[key])
