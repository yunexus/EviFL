"""Homomorphic encryption (CKKS) package of EviFL.

Importing the package makes OpenFHE use the seedable random engine (he/seeded.py): the engine must be installed
before the process generates its first key, and doing it here guarantees that every process using homomorphic
encryption is set up the same way. Outside a seeded block the engine draws system randomness like the built-in one.
"""
from he import seeded as _seeded

_seeded.install()
