"""Molecular fingerprint computation.

Provides a unified interface for computing molecular fingerprints using
both RDKit (Morgan fingerprints) and scikit-fingerprints (skfp) for a
comprehensive library of 2D and 3D fingerprint types.

Includes a disk-backed conformer cache (`_ConformerCache`) so that
expensive 3D conformer generation only needs to happen once per molecule.
"""
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from tqdm import tqdm

import skfp.fingerprints as fp

logger = logging.getLogger(__name__)

_DEFAULT_3D_FP_CHUNK_SIZE = 250


def _get_3d_fp_chunk_size() -> int:
    """Read 3D fingerprint chunk size from env var, with a safe default."""
    raw = os.environ.get("LCDL_3D_FP_CHUNK_SIZE")
    if not raw:
        return _DEFAULT_3D_FP_CHUNK_SIZE
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid LCDL_3D_FP_CHUNK_SIZE=%r; using default %d.",
            raw, _DEFAULT_3D_FP_CHUNK_SIZE,
        )
        return _DEFAULT_3D_FP_CHUNK_SIZE
    if value <= 0:
        logger.warning(
            "Non-positive LCDL_3D_FP_CHUNK_SIZE=%d; using default %d.",
            value, _DEFAULT_3D_FP_CHUNK_SIZE,
        )
        return _DEFAULT_3D_FP_CHUNK_SIZE
    return value


class _ConformerCache:
    """Disk-backed cache mapping canonical SMILES to conformer-embedded Mol bytes.

    Stores RDKit ``Mol`` objects (with 3D conformers) as compact binary
    blobs keyed by canonical SMILES.  The cache is loaded into memory on
    ``load()`` and flushed to disk on ``save()``.

    Parameters
    ----------
    path : Path
        File path for the pickle cache file.
    """

    # Sentinel value stored against canonical SMILES whose conformer
    # generation failed. Distinguishes "known failure, do not retry" from
    # "not in cache, try generating".
    _FAILURE_SENTINEL = b""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data: Dict[str, bytes] = {}
        self._dirty = False

    def load(self) -> None:
        """Load the cache from disk, if the file exists."""
        if self.path.exists():
            with open(self.path, "rb") as f:
                payload = pickle.load(f)
            self._data = payload.get("conformers", {})
            n_fail = sum(
                1 for v in self._data.values() if v == self._FAILURE_SENTINEL
            )
            logger.info(
                "Loaded conformer cache with %d entries (%d successes, "
                "%d known failures) from %s",
                len(self._data), len(self._data) - n_fail, n_fail, self.path,
            )
        else:
            self._data = {}

    def save(self) -> None:
        """Persist the cache to disk (only if new entries were added)."""
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"conformers": self._data}
        with open(self.path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._dirty = False
        logger.info(
            "Saved conformer cache with %d entries to %s",
            len(self._data), self.path,
        )

    def get(self, canonical_smiles: str) -> Optional[Chem.Mol]:
        """Look up a conformer-embedded Mol by canonical SMILES.

        The returned molecule has its ``conf_id`` integer property set
        to 0, which is required by scikit-fingerprints 3D transformers.
        Returns ``None`` for both cache misses and known failures —
        callers that need to distinguish them should use :meth:`lookup`.

        Parameters
        ----------
        canonical_smiles : str
            Canonical SMILES string.

        Returns
        -------
        Chem.Mol or None
            Mol with conformer and ``conf_id`` property, or ``None``
            if not cached or known to fail.
        """
        blob = self._data.get(canonical_smiles)
        if blob is None or blob == self._FAILURE_SENTINEL:
            return None
        mol = Chem.Mol(blob)
        # skfp 3D fingerprint transformers require conf_id property
        if mol.GetNumConformers() > 0:
            mol.SetIntProp("conf_id", 0)
        return mol

    def lookup(self, canonical_smiles: str) -> Tuple[str, Optional[Chem.Mol]]:
        """Triage a cache lookup into hit / known-failure / miss.

        Returns
        -------
        (status, mol) : tuple
            ``("hit", mol)`` for a cached success, ``("failure", None)``
            for a SMILES known to fail conformer generation, or
            ``("miss", None)`` if the SMILES is not in the cache.
        """
        blob = self._data.get(canonical_smiles)
        if blob is None:
            return "miss", None
        if blob == self._FAILURE_SENTINEL:
            return "failure", None
        mol = Chem.Mol(blob)
        if mol.GetNumConformers() > 0:
            mol.SetIntProp("conf_id", 0)
        return "hit", mol

    def put(self, canonical_smiles: str, mol: Chem.Mol) -> None:
        """Store a conformer-embedded Mol in the cache.

        Parameters
        ----------
        canonical_smiles : str
            Canonical SMILES string (cache key).
        mol : Chem.Mol
            RDKit Mol object with embedded conformer(s).
        """
        self._data[canonical_smiles] = mol.ToBinary()
        self._dirty = True

    def put_failure(self, canonical_smiles: str) -> None:
        """Record a SMILES whose conformer generation failed.

        Subsequent :meth:`lookup` calls return ``("failure", None)``,
        avoiding repeated generation attempts on every pipeline run.
        """
        self._data[canonical_smiles] = self._FAILURE_SENTINEL
        self._dirty = True

    def n_successes(self) -> int:
        return sum(
            1 for v in self._data.values() if v != self._FAILURE_SENTINEL
        )

    def n_failures(self) -> int:
        return sum(
            1 for v in self._data.values() if v == self._FAILURE_SENTINEL
        )

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, canonical_smiles: str) -> bool:
        return canonical_smiles in self._data


def compute_morgan_fingerprints(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
    as_array: bool = True,
) -> Tuple[Union[np.ndarray, list], List[int]]:
    """Compute Morgan fingerprints for a list of SMILES strings.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings to compute fingerprints for.
    radius : int
        Morgan fingerprint radius (default 2, equivalent to ECFP4).
    n_bits : int
        Number of bits in the fingerprint vector.
    as_array : bool
        If ``True``, return fingerprints as a numpy array (for
        analysis, dimensionality reduction, etc.). If ``False``,
        return RDKit ``BitVect`` objects (for Tanimoto similarity).

    Returns
    -------
    tuple of (fingerprints, valid_indices)
        Fingerprints as numpy array or list of BitVect objects,
        and the indices of SMILES that were successfully parsed.
    """
    fps = []
    valid_idx = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bitvect = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius, nBits=n_bits
            )
            if as_array:
                arr = np.zeros(n_bits, dtype=np.float32)
                DataStructs.ConvertToNumpyArray(bitvect, arr)
                fps.append(arr)
            else:
                fps.append(bitvect)
            valid_idx.append(i)

    if as_array and fps:
        return np.array(fps), valid_idx
    return fps, valid_idx


def available_fingerprint_types(
    use_3d: bool = False,
    n_jobs: int = 1,
    fp_size: int = 1024,
) -> Dict[str, Any]:
    """Return a dictionary of configured skfp fingerprint methods.

    Parameters
    ----------
    use_3d : bool
        If ``True``, include 3D fingerprint types (requires
        conformer-embedded molecules).
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    fp_size : int
        Bit depth for fingerprints that support variable size.

    Returns
    -------
    dict
        Mapping of fingerprint name to configured skfp transformer.
    """
    fp_methods = {
        "atom_pair": fp.AtomPairFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "autocorr": fp.AutocorrFingerprint(n_jobs=n_jobs),
        "ecfp": fp.ECFPFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "erg": fp.ERGFingerprint(n_jobs=n_jobs),
        "estate": fp.EStateFingerprint(n_jobs=n_jobs),
        "ghose_crippen": fp.GhoseCrippenFingerprint(n_jobs=n_jobs),
        "klekota_roth": fp.KlekotaRothFingerprint(n_jobs=n_jobs),
        "laggner": fp.LaggnerFingerprint(n_jobs=n_jobs),
        "layered": fp.LayeredFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "lingo": fp.LingoFingerprint(n_jobs=n_jobs),
        "maccs": fp.MACCSFingerprint(n_jobs=n_jobs),
        "map": fp.MAPFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "mordred": fp.MordredFingerprint(n_jobs=n_jobs),
        "mqns": fp.MQNsFingerprint(n_jobs=n_jobs),
        "pattern": fp.PatternFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "pubchem": fp.PubChemFingerprint(n_jobs=n_jobs),
        "rdkit": fp.RDKitFingerprint(n_jobs=n_jobs, fp_size=fp_size),
        "topological_torsion": fp.TopologicalTorsionFingerprint(
            n_jobs=n_jobs, fp_size=fp_size
        ),
    }

    if use_3d:
        n_jobs_3d = 1
        if n_jobs != 1:
            logger.warning(
                "Overriding n_jobs=1 for 3D fingerprints "
                "(multi-threading may produce non-deterministic results)."
            )
        fp_methods.update({
            "atom_pair_3d": fp.AtomPairFingerprint(
                n_jobs=n_jobs_3d, fp_size=fp_size, use_3D=True
            ),
            "autocorr_3d": fp.AutocorrFingerprint(
                n_jobs=n_jobs_3d, use_3D=True
            ),
            "e3fp_3d": fp.E3FPFingerprint(
                n_jobs=n_jobs_3d, fp_size=fp_size
            ),
            "getaway_3d": fp.GETAWAYFingerprint(n_jobs=n_jobs_3d),
            "mordred_3d": fp.MordredFingerprint(
                n_jobs=n_jobs_3d, use_3D=True
            ),
            "morse_3d": fp.MORSEFingerprint(n_jobs=n_jobs_3d),
            "rdf_3d": fp.RDFFingerprint(n_jobs=n_jobs_3d),
            "usr_3d": fp.USRFingerprint(n_jobs=n_jobs_3d),
            "usrcat_3d": fp.USRCATFingerprint(n_jobs=n_jobs_3d),
            "whim_3d": fp.WHIMFingerprint(n_jobs=n_jobs_3d),
        })

    return fp_methods


def _create_fingerprint_transformer(
    fp_type: str,
    n_jobs: int = 1,
    fp_size: int = 1024,
) -> Any:
    """Instantiate a single skfp fingerprint transformer by name.

    Supports both 2D and 3D fingerprint types. For 3D types
    (names ending in ``"_3d"``), ``n_jobs`` is forced to 1 to
    avoid non-deterministic results.

    Parameters
    ----------
    fp_type : str
        Fingerprint type name (e.g., ``"ecfp"``, ``"mordred_3d"``).
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    fp_size : int
        Bit depth for fingerprints that support variable size.

    Returns
    -------
    Any
        Configured skfp fingerprint transformer.

    Raises
    ------
    ValueError
        If ``fp_type`` is not a recognised fingerprint name.
    """
    constructors_2d = {
        "atom_pair": lambda nj: fp.AtomPairFingerprint(n_jobs=nj, fp_size=fp_size),
        "autocorr": lambda nj: fp.AutocorrFingerprint(n_jobs=nj),
        "ecfp": lambda nj: fp.ECFPFingerprint(n_jobs=nj, fp_size=fp_size),
        "erg": lambda nj: fp.ERGFingerprint(n_jobs=nj),
        "estate": lambda nj: fp.EStateFingerprint(n_jobs=nj),
        "ghose_crippen": lambda nj: fp.GhoseCrippenFingerprint(n_jobs=nj),
        "klekota_roth": lambda nj: fp.KlekotaRothFingerprint(n_jobs=nj),
        "laggner": lambda nj: fp.LaggnerFingerprint(n_jobs=nj),
        "layered": lambda nj: fp.LayeredFingerprint(n_jobs=nj, fp_size=fp_size),
        "lingo": lambda nj: fp.LingoFingerprint(n_jobs=nj),
        "maccs": lambda nj: fp.MACCSFingerprint(n_jobs=nj),
        "map": lambda nj: fp.MAPFingerprint(n_jobs=nj, fp_size=fp_size),
        "mordred": lambda nj: fp.MordredFingerprint(n_jobs=nj),
        "mqns": lambda nj: fp.MQNsFingerprint(n_jobs=nj),
        "pattern": lambda nj: fp.PatternFingerprint(n_jobs=nj, fp_size=fp_size),
        "pubchem": lambda nj: fp.PubChemFingerprint(n_jobs=nj),
        "rdkit": lambda nj: fp.RDKitFingerprint(n_jobs=nj, fp_size=fp_size),
        "topological_torsion": lambda nj: fp.TopologicalTorsionFingerprint(
            n_jobs=nj, fp_size=fp_size
        ),
    }
    constructors_3d = {
        "atom_pair_3d": lambda nj: fp.AtomPairFingerprint(
            n_jobs=nj, fp_size=fp_size, use_3D=True
        ),
        "autocorr_3d": lambda nj: fp.AutocorrFingerprint(n_jobs=nj, use_3D=True),
        "e3fp_3d": lambda nj: fp.E3FPFingerprint(n_jobs=nj, fp_size=fp_size),
        "getaway_3d": lambda nj: fp.GETAWAYFingerprint(n_jobs=nj),
        "mordred_3d": lambda nj: fp.MordredFingerprint(n_jobs=nj, use_3D=True),
        "morse_3d": lambda nj: fp.MORSEFingerprint(n_jobs=nj),
        "rdf_3d": lambda nj: fp.RDFFingerprint(n_jobs=nj),
        "usr_3d": lambda nj: fp.USRFingerprint(n_jobs=nj),
        "usrcat_3d": lambda nj: fp.USRCATFingerprint(n_jobs=nj),
        "whim_3d": lambda nj: fp.WHIMFingerprint(n_jobs=nj),
    }

    if fp_type in constructors_2d:
        return constructors_2d[fp_type](n_jobs)
    elif fp_type in constructors_3d:
        n_jobs_3d = 1
        if n_jobs != 1:
            logger.warning(
                "Overriding n_jobs=1 for 3D fingerprint '%s' "
                "(multi-threading may produce non-deterministic results).",
                fp_type,
            )
        return constructors_3d[fp_type](n_jobs_3d)
    else:
        all_names = sorted(list(constructors_2d.keys()) + list(constructors_3d.keys()))
        raise ValueError(
            f"Unknown fingerprint type {fp_type!r}. Available: {all_names}"
        )


def get_fingerprint_feature_names(
    fp_type: str,
    fp_size: int = 1024,
) -> List[str]:
    """Return human-readable feature names for a fingerprint type.

    Three categories of fingerprint behave differently here:

    * **Named descriptors** (e.g. ``mordred``, ``mqns``, ``autocorr``) yield
      the underlying descriptor names (``"ABC"``, ``"AATSC0c"``, ...).
    * **Named bits** (e.g. ``maccs``, ``klekota_roth``, ``pubchem``) yield
      indexed names backed by published SMARTS lists.
    * **Hashed bits** (e.g. ``ecfp``, ``atom_pair``, ``rdkit``) have no
      semantic per-bit meaning; this function returns positional names of
      the form ``"{fp_type}_bit_{i}"`` as a graceful fallback.

    Parameters
    ----------
    fp_type : str
        Fingerprint name as used by :func:`compute_fingerprints`.
    fp_size : int
        Bit-vector size for hashed fingerprints. Ignored for fixed-size
        fingerprints (Mordred, MACCS, ...).

    Returns
    -------
    list of str
        Feature names, one per output dimension of the fingerprint.
    """
    transformer = _create_fingerprint_transformer(fp_type, n_jobs=1, fp_size=fp_size)

    # Mordred (and a few others) require a `.fit()` call before
    # `get_feature_names_out()` is available. A single dummy molecule is
    # enough — the descriptor list is independent of the fitted data.
    try:
        dummy = Chem.MolFromSmiles("CCO")
        if dummy is not None:
            transformer.fit([dummy])
    except Exception:
        pass

    try:
        names = transformer.get_feature_names_out()
        return [str(n) for n in names]
    except (AttributeError, NotImplementedError):
        return [f"{fp_type}_bit_{i}" for i in range(fp_size)]


def _generate_single_conformer(mol: Any) -> Any:
    """Generate a 3D conformer for a single molecule.

    Wraps ``skfp.preprocessing.ConformerGenerator`` with per-molecule
    error isolation so that a ``RuntimeError`` (e.g. BFGS optimizer
    crash) never propagates beyond the offending molecule.

    Parameters
    ----------
    mol : Chem.Mol
        RDKit Mol object.

    Returns
    -------
    Chem.Mol
        Mol with embedded conformer, or the original Mol (without
        conformer) if generation failed.
    """
    from skfp.preprocessing import ConformerGenerator

    conf_gen = ConformerGenerator(n_jobs=1, errors="ignore")
    try:
        result = conf_gen.transform([mol])
        return result[0]
    except RuntimeError:
        return mol


def _generate_conformers(
    mols_list: List,
    n_jobs: int,
    smiles_list: Optional[List[str]] = None,
    cache: Optional[_ConformerCache] = None,
) -> List:
    """Generate 3D conformers with per-molecule error isolation.

    Uses ``joblib.Parallel`` to dispatch conformer generation across
    workers at the single-molecule level.  This ensures that a
    ``RuntimeError`` in one molecule never serializes the processing
    of remaining molecules.

    When a ``cache`` is provided together with ``smiles_list``,
    cached conformers are reused and only cache-miss molecules are
    generated.  Newly generated conformers are written back to the
    cache and saved to disk.

    Parameters
    ----------
    mols_list : list
        RDKit Mol objects.
    n_jobs : int
        Number of parallel jobs (passed to ``joblib.Parallel``).
    smiles_list : list of str, optional
        SMILES corresponding to ``mols_list`` (same length, same
        order).  Required when ``cache`` is provided so that
        canonical SMILES can be used as cache keys.
    cache : _ConformerCache, optional
        Disk-backed conformer cache.  If ``None``, all molecules
        are generated without caching.

    Returns
    -------
    list
        Mol objects with embedded conformers (or without, for
        failures).
    """
    from joblib import Parallel, delayed

    n_mols = len(mols_list)

    # --- Resolve cache hits / known-failures / misses ---
    canonical: List[str] = []
    if cache is not None and smiles_list is not None:
        canonical = [Chem.MolToSmiles(m) if m is not None else "" for m in mols_list]
        results: List[Any] = [None] * n_mols
        miss_indices: List[int] = []
        n_hits = 0
        n_known_failures = 0

        for i, smi in enumerate(canonical):
            status, cached_mol = cache.lookup(smi)
            if status == "hit":
                results[i] = cached_mol
                n_hits += 1
            elif status == "failure":
                # Known failure: leave results[i] as None, do not retry.
                n_known_failures += 1
            else:
                miss_indices.append(i)

        if n_hits or n_known_failures:
            logger.info(
                "Conformer cache: %d hits, %d known failures, %d misses "
                "(%d total).",
                n_hits, n_known_failures, len(miss_indices), n_mols,
            )

        if not miss_indices:
            return results

        mols_to_generate = [mols_list[i] for i in miss_indices]
    else:
        miss_indices = list(range(n_mols))
        mols_to_generate = list(mols_list)
        results = [None] * n_mols

    # --- Generate conformers with per-molecule parallelism ---
    logger.info(
        "Generating 3D conformers for %d molecules (n_jobs=%s)...",
        len(mols_to_generate), n_jobs,
    )
    generated = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_generate_single_conformer)(mol)
        for mol in tqdm(mols_to_generate, desc="3D Conformers")
    )

    # --- Reassemble results and update cache (successes AND failures) ---
    n_failed = 0
    for idx, gen_mol in zip(miss_indices, generated):
        results[idx] = gen_mol
        smi = canonical[idx] if canonical else ""
        if gen_mol is None or gen_mol.GetNumConformers() == 0:
            n_failed += 1
            if cache is not None and smi:
                cache.put_failure(smi)
        elif cache is not None and smi:
            cache.put(smi, gen_mol)

    if cache is not None:
        cache.save()

    if n_failed:
        logger.warning(
            "%d molecule(s) failed conformer generation and will "
            "produce NaN 3D fingerprints.",
            n_failed,
        )
    return results


def _transform_3d_with_fallback(
    name: str,
    method: Any,
    mols_3d_valid: List[Any],
    chunk_size: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Run a 3D fingerprint transform in chunks with per-molecule error isolation.

    Processes ``mols_3d_valid`` in chunks of ``chunk_size`` to bound peak
    memory (mordred 3D in particular allocates large intermediate buffers).
    For each chunk, tries the chunk-level batch transform first (fast
    path); on exception, falls back to per-molecule transforms within
    that chunk only, so a single bad molecule does not discard results
    for the rest. Failed rows are returned as NaN so the caller's
    existing NaN-padding logic handles them uniformly.
    """
    if chunk_size is None:
        chunk_size = _get_3d_fp_chunk_size()
    chunk_size = max(1, chunk_size)

    n = len(mols_3d_valid)
    t0 = time.time()
    rows: List[Optional[np.ndarray]] = [None] * n
    n_width: Optional[int] = None
    n_failed = 0
    n_chunk_fallbacks = 0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = mols_3d_valid[start:end]
        logger.debug(
            "  %s: chunk %d-%d / %d", name, start, end, n,
        )
        try:
            result = method.transform(chunk)
            if isinstance(result, list):
                result = np.array(result)
            arr = np.asarray(result)
            if arr.ndim == 1:
                arr = arr.reshape(len(chunk), -1)
            if n_width is None:
                n_width = arr.shape[1]
            for i in range(len(chunk)):
                rows[start + i] = arr[i]
            continue
        except Exception as exc:
            n_chunk_fallbacks += 1
            logger.warning(
                "  %s: chunk %d-%d batch transform failed (%s); "
                "falling back to per-molecule mode for this chunk.",
                name, start, end, exc,
            )

        for j, mol in enumerate(chunk):
            try:
                single = method.transform([mol])
                if isinstance(single, list):
                    single = np.array(single)
                row = np.asarray(single).reshape(-1)
                rows[start + j] = row
                if n_width is None:
                    n_width = row.shape[0]
            except Exception:
                n_failed += 1

    if n_width is None:
        logger.warning(
            "  %s: every molecule failed transform; skipping.", name,
        )
        return None

    stacked = np.full((n, n_width), np.nan, dtype=float)
    for i, row in enumerate(rows):
        if row is not None:
            stacked[i] = row

    elapsed = time.time() - t0
    if n_chunk_fallbacks or n_failed:
        logger.info(
            "  %s: %.1f s (chunks=%d, chunk-fallbacks=%d, per-mol-failed=%d/%d).",
            name,
            elapsed,
            (n + chunk_size - 1) // chunk_size,
            n_chunk_fallbacks,
            n_failed,
            n,
        )
    else:
        logger.info("  %s: %.1f s", name, elapsed)
    return stacked


def validate_smiles(smiles_list: List[str]) -> List[bool]:
    """Return a per-SMILES boolean mask indicating successful RDKit parsing.

    Cheap probe (no fingerprint computation) used to align targets and
    SMILES with downstream fingerprint arrays produced by
    :func:`compute_fingerprints`, which silently drop unparseable SMILES.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings to validate.

    Returns
    -------
    list of bool
        ``True`` where the SMILES parsed to a valid RDKit ``Mol``,
        ``False`` otherwise. Same length and order as ``smiles_list``.
    """
    from skfp.preprocessing import MolFromSmilesTransformer

    mols = MolFromSmilesTransformer().transform(list(smiles_list))
    return [m is not None for m in mols]


def precompute_conformers(
    smiles_list: List[str],
    cache_path: Path,
    n_jobs: int = 1,
) -> Dict[str, int]:
    """Pre-generate MMFF94 conformers for a SMILES list into a disk cache.

    Populates the same disk cache format used by
    :func:`compute_fingerprints` (via its ``conformer_cache_path``
    argument), so a single batch run on the HPC can replace per-call
    conformer generation in downstream prediction pipelines.

    Idempotent: SMILES whose canonical form is already in the cache are
    skipped, so calling this on a superset (e.g. resuming after a
    job-killed run, or adding new molecules to an existing pool) only
    generates the missing conformers.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings to generate conformers for. Unparseable SMILES
        are skipped (counted in the returned ``invalid`` field).
    cache_path : Path
        Pickle file path for the disk-backed cache. Created if it does
        not exist; merged with existing entries if it does.
    n_jobs : int
        Number of parallel workers for conformer generation.

    Returns
    -------
    dict
        Summary with keys ``total`` (input length), ``invalid``
        (unparseable SMILES), ``duplicates`` (duplicate canonical
        SMILES in the parsed input), ``cached_already`` (unique
        canonicals already in cache), ``newly_generated`` (unique
        canonicals added by this call), ``failed`` (unique canonicals
        whose conformer generation produced no embedded conformer).
    """
    from skfp.preprocessing import MolFromSmilesTransformer

    n_total = len(smiles_list)
    mols_all = MolFromSmilesTransformer().transform(list(smiles_list))
    valid_pairs = [
        (m, s) for m, s in zip(mols_all, smiles_list) if m is not None
    ]
    mols_list = [m for m, _ in valid_pairs]
    valid_smiles = [s for _, s in valid_pairs]
    n_invalid = n_total - len(mols_list)

    cache = _ConformerCache(Path(cache_path))
    cache.load()
    n_successes_before = cache.n_successes()
    n_failures_before = cache.n_failures()

    canonical = [Chem.MolToSmiles(m) for m in mols_list]
    unique_canonical = set(canonical)
    n_duplicates = len(canonical) - len(unique_canonical)
    n_hits = sum(1 for c in unique_canonical if c in cache)

    _generate_conformers(
        mols_list, n_jobs, smiles_list=valid_smiles, cache=cache,
    )

    n_added = cache.n_successes() - n_successes_before
    n_failed = cache.n_failures() - n_failures_before

    summary = {
        "total": n_total,
        "invalid": n_invalid,
        "duplicates": n_duplicates,
        "cached_already": n_hits,
        "newly_generated": n_added,
        "failed": n_failed,
    }
    logger.info("precompute_conformers summary: %s", summary)
    return summary


def compute_fingerprints(
    smiles_list: List[str],
    fp_type: Optional[str] = None,
    fp_types: Optional[List[str]] = None,
    fp_size: int = 1024,
    use_3d: bool = False,
    conformer_mols: Optional[List] = None,
    conformer_cache_path: Optional[Path] = None,
    n_jobs: int = 1,
    return_valid_mask: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], List[bool]]]:
    """Compute molecular fingerprints using scikit-fingerprints.

    Supports 18 2D fingerprint types and 10 3D types. When no
    ``fp_type`` or ``fp_types`` is specified, all available types
    are computed.

    Parameters
    ----------
    smiles_list : list of str
        SMILES strings to fingerprint.
    fp_type : str, optional
        Specific fingerprint type to compute. If ``None``, compute
        all available types. Use :func:`available_fingerprint_types`
        to see valid names. Mutually exclusive with ``fp_types``.
    fp_types : list of str, optional
        List of fingerprint type names to compute in a single pass.
        SMILES are parsed once and shared across all requested types,
        which is more efficient than calling this function once per
        type. Mutually exclusive with ``fp_type``.
    fp_size : int
        Bit depth for fingerprints that support variable size.
    use_3d : bool
        If ``True``, include 3D fingerprint types. Requires either
        ``conformer_mols`` or will generate conformers automatically.
        When using ``fp_types``, set this to ``True`` if any of the
        requested types end in ``"_3d"``.
    conformer_mols : list, optional
        Pre-computed RDKit ``Mol`` objects with embedded conformers.
        If ``None`` and ``use_3d=True``, conformers are generated
        automatically using ``skfp.preprocessing.ConformerGenerator``.
        Mutually exclusive with ``conformer_cache_path``.
    conformer_cache_path : Path, optional
        Path to a pickle file for disk-backed conformer caching.
        On first call, generated conformers are saved to this file.
        On subsequent calls, cached conformers are loaded and only
        new molecules are generated.  Mutually exclusive with
        ``conformer_mols``.
    n_jobs : int
        Number of parallel jobs for fingerprint computation.
    return_valid_mask : bool
        If ``True``, return a tuple of ``(fingerprints_dict, valid_mask)``
        where ``valid_mask`` is a list of booleans indicating which input
        SMILES were successfully parsed. The fingerprint arrays contain
        only valid molecules (length equals ``sum(valid_mask)``).

    Returns
    -------
    dict or tuple of (dict, list of bool)
        Mapping of fingerprint type name to numpy array of shape
        ``(n_molecules, n_features)``. When ``return_valid_mask`` is
        ``True``, also returns the per-SMILES validity mask.

    Raises
    ------
    ValueError
        If ``fp_type`` is not a recognised fingerprint name, if
        both ``fp_type`` and ``fp_types`` are specified, or if both
        ``conformer_mols`` and ``conformer_cache_path`` are specified.
    """
    if fp_type is not None and fp_types is not None:
        raise ValueError(
            "Cannot specify both 'fp_type' and 'fp_types'. "
            "Use 'fp_type' for a single type or 'fp_types' for multiple."
        )
    if conformer_mols is not None and conformer_cache_path is not None:
        raise ValueError(
            "Cannot specify both 'conformer_mols' and 'conformer_cache_path'. "
            "Use 'conformer_mols' for pre-computed conformers or "
            "'conformer_cache_path' for disk-backed caching."
        )

    from skfp.preprocessing import MolFromSmilesTransformer

    mol_transformer = MolFromSmilesTransformer()
    mols_list = mol_transformer.transform(list(smiles_list))

    # Filter out None molecules (failed SMILES parsing)
    valid_mask = [m is not None for m in mols_list]
    n_invalid = sum(not v for v in valid_mask)
    if n_invalid > 0:
        logger.warning(
            "%d molecules could not be parsed from SMILES and will be excluded.",
            n_invalid,
        )
        mols_list = [m for m, v in zip(mols_list, valid_mask) if v]

    if len(mols_list) == 0:
        raise ValueError("No valid molecules remain after SMILES parsing.")

    # Determine which fingerprint transformers to create.
    # - fp_types: create one transformer per requested type (batch mode)
    # - fp_type: create one transformer for the single requested type
    # - neither: create all available types
    if fp_types is not None:
        fp_methods = {}
        for t in fp_types:
            fp_methods[t] = _create_fingerprint_transformer(t, n_jobs, fp_size)
        # Auto-enable 3D if any requested type is 3D
        if any(t.endswith("_3d") for t in fp_types):
            use_3d = True
    elif fp_type is not None:
        fp_methods = {fp_type: _create_fingerprint_transformer(fp_type, n_jobs, fp_size)}
        if fp_type.endswith("_3d"):
            use_3d = True
    else:
        fp_methods = available_fingerprint_types(
            use_3d=use_3d, n_jobs=n_jobs, fp_size=fp_size
        )

    # Separate 2D and 3D methods so they can use different molecule lists
    mols_3d: Optional[List] = None
    has_conf: Optional[np.ndarray] = None

    # Build the filtered SMILES list (parallel to mols_list) for cache keying
    valid_smiles = [s for s, v in zip(smiles_list, valid_mask) if v]

    if use_3d:
        if conformer_mols is not None:
            mols_3d = list(conformer_mols)
        elif conformer_cache_path is not None:
            cache = _ConformerCache(conformer_cache_path)
            cache.load()
            mols_3d = _generate_conformers(
                list(mols_list), n_jobs,
                smiles_list=valid_smiles, cache=cache,
            )
        else:
            logger.info("Generating 3D conformers...")
            mols_3d = _generate_conformers(list(mols_list), n_jobs)

        has_conf = np.array(
            [
                (m is not None and m.GetNumConformers() > 0)
                for m in mols_3d
            ],
            dtype=bool,
        )
        n_no_conf = int((~has_conf).sum())
        if n_no_conf > 0:
            logger.warning(
                "%d molecules have no conformers after generation; "
                "3D fingerprints will be NaN for these molecules.",
                n_no_conf,
            )

    # Split methods into 2D (use mols_list) and 3D (use conformer subset)
    fp_methods_2d = {k: v for k, v in fp_methods.items() if not k.endswith("_3d")}
    fp_methods_3d = {k: v for k, v in fp_methods.items() if k.endswith("_3d")}

    fingerprints: Dict[str, np.ndarray] = {}
    n_mols = len(mols_list)

    if fp_methods_2d:
        logger.info("Computing %d 2D fingerprint type(s)...", len(fp_methods_2d))
        for name, method in tqdm(fp_methods_2d.items(), desc="2D Fingerprints"):
            t0 = time.time()
            result = method.transform(mols_list)
            elapsed = time.time() - t0
            logger.info("  %s: %.1f s", name, elapsed)
            if isinstance(result, list):
                result = np.array(result)
            fingerprints[name] = result

    if fp_methods_3d and mols_3d is not None and has_conf is not None:
        mols_3d_valid = [m for m, ok in zip(mols_3d, has_conf) if ok]
        if mols_3d_valid:
            chunk_size_3d = _get_3d_fp_chunk_size()
            logger.info(
                "Computing %d 3D fingerprint type(s) on %d/%d molecules "
                "with valid conformers (chunk_size=%d)...",
                len(fp_methods_3d), len(mols_3d_valid), n_mols, chunk_size_3d,
            )
            for name, method in tqdm(fp_methods_3d.items(), desc="3D Fingerprints"):
                try:
                    result = _transform_3d_with_fallback(
                        name, method, mols_3d_valid, chunk_size=chunk_size_3d,
                    )
                except Exception as exc:
                    logger.warning(
                        "3D fingerprint '%s' failed entirely (%s); "
                        "skipping this type.", name, exc,
                    )
                    continue
                if result is None:
                    continue
                full_result = np.full((n_mols, result.shape[1]), np.nan)
                full_result[has_conf] = result
                fingerprints[name] = full_result
        else:
            logger.warning(
                "No molecules have valid conformers; skipping all 3D fingerprints."
            )

    logger.info(
        "Fingerprint computation complete: %d type(s) for %d molecules.",
        len(fingerprints),
        n_mols,
    )
    if return_valid_mask:
        return fingerprints, valid_mask
    return fingerprints


def clean_fingerprints_and_targets(
    fingerprints: np.ndarray,
    targets: np.ndarray,
    remove_zero_targets: bool = False,
    add_presence_feature: bool = False,
    return_mask: bool = False,
) -> Union[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Filter fingerprints and targets, removing invalid entries.

    Drops rows where the fingerprint is ``None`` or entirely ``NaN``
    (e.g. a failed 3D conformer), or where the target is ``NaN`` or a
    string. Remaining ``NaN`` entries inside otherwise-populated
    fingerprints are converted to zero via :func:`np.nan_to_num`.
    Optionally removes rows whose target is zero, or appends a binary
    feature indicating target presence.

    Parameters
    ----------
    fingerprints : np.ndarray
        Fingerprint array of shape ``(n_samples, n_features)``.
    targets : np.ndarray
        Target values of shape ``(n_samples,)``.
    remove_zero_targets : bool
        If ``True``, exclude entries where the target is zero.
    add_presence_feature : bool
        If ``True`` and ``remove_zero_targets`` is ``False``, append
        a binary feature (1 if target != 0, else 0) to each
        fingerprint vector.
    return_mask : bool
        If ``True``, additionally return a boolean array of length
        ``n_samples`` where ``True`` marks rows that were kept. This
        lets callers realign per-sample auxiliary arrays (e.g. SMILES
        lists) to the filtered output.

    Returns
    -------
    tuple
        ``(filtered_fingerprints, filtered_targets)`` by default, or
        ``(filtered_fingerprints, filtered_targets, kept_mask)`` when
        ``return_mask=True``.
    """
    if len(fingerprints) != len(targets):
        raise ValueError(
            f"fingerprints length ({len(fingerprints)}) does not match "
            f"targets length ({len(targets)})"
        )

    kept_mask = np.zeros(len(fingerprints), dtype=bool)
    filtered_fps = []
    filtered_targets = []

    for i in range(len(fingerprints)):
        fingerprint = fingerprints[i]
        target = targets[i]

        if isinstance(target, str):
            continue
        if np.isnan(target):
            continue
        if fingerprint is None:
            continue

        fp_arr = np.asarray(fingerprint, dtype=float)
        if np.all(np.isnan(fp_arr)):
            continue
        fp_arr = np.nan_to_num(fp_arr)

        if remove_zero_targets and target == 0:
            continue

        if add_presence_feature and not remove_zero_targets:
            presence = 1.0 if target != 0 else 0.0
            fp_arr = np.append(fp_arr, presence)

        filtered_fps.append(fp_arr)
        filtered_targets.append(target)
        kept_mask[i] = True

    fps_arr = np.array(filtered_fps)
    tgt_arr = np.array(filtered_targets)
    if return_mask:
        return fps_arr, tgt_arr, kept_mask
    return fps_arr, tgt_arr
