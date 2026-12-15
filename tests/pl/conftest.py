"""The PL suite requires the `[pl]` extra (nltk). Skip collection of the whole
directory when it isn't installed, so `pytest tests/` works under a core
install instead of erroring at collection."""

import importlib.util

collect_ignore_glob = ["*"] if importlib.util.find_spec("nltk") is None else []
