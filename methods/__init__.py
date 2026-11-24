"""Plug-in routing methods. One file per method; see methods/README.md.

``METHODS`` maps a method name to its class (a zero-argument factory). It is built by
:func:`discover_methods`, which imports every ``methods/*.py`` file (except ``template.py``) inside a
try/except: a broken file of one teammate is reported in ``FAILED`` and a warning, and cannot
break anyone else's import.
"""
import importlib.util
import inspect
import sys
import warnings
from pathlib import Path


def discover_methods(package_dir=None):
    """Return ``(methods, failed)``: ``{name: class}`` for every RouterMethod subclass found in
    ``package_dir/*.py`` (default: this folder), and ``{filename: error text}`` for files that failed to import."""
    from router_harness import RouterMethod
    package_dir = Path(package_dir or Path(__file__).parent)
    methods, failed = {}, {}
    for path in sorted(package_dir.glob("*.py")):
        if path.name in ("__init__.py", "template.py") or path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"methods._{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module.__name__] = module      # needed so inspect.getsource works (config hash)
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module.__name__, None)
                raise
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, RouterMethod) and cls is not RouterMethod and cls.__module__ == module.__name__:
                    if cls.name in methods:
                        warnings.warn(f"methods/{path.name}: method name '{cls.name}' is already used by "
                                      f"{methods[cls.name].__module__}; the later file overwrites it. Rename one.")
                    methods[cls.name] = cls
        except Exception as err:   # a broken teammate file must not break the others
            failed[path.name] = f"{type(err).__name__}: {err}"
            warnings.warn(f"methods/{path.name} could not be imported and was skipped: {failed[path.name]}")
    return methods, failed


METHODS, FAILED = discover_methods()
# Direct imports for convenience; each is guarded for the same reason.
for _cls_name in ("UncertaintyGate", "RidgeDelta", "RandomScore"):
    _found = [c for c in METHODS.values() if c.__name__ == _cls_name]
    if _found:
        globals()[_cls_name] = _found[0]
