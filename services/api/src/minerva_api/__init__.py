import os as _os

# See minerva_engine/__init__.py: python-flint must not switch SymPy's ground types (set before any SymPy import).
_os.environ["SYMPY_GROUND_TYPES"] = "python"
