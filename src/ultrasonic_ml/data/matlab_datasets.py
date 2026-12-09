"""Convert GM TopSound ReCols/TrCols MAT exports into AcousticSQlite-compatible SQLite files.

Scan grid layout (both indices start at 1)::

    *Cols{c}.mat       -> scan column c                      (horizontal, X)
    matrix[:, r - 1]   -> scan row r within that column      (vertical, Z)
    matrix shape       =  (n_time_samples, n_scan_rows)

`AcousticMat` writes one ``acoustics`` row per grid point (r, c), so the result can be opened
with `AcousticSQlite` like any acquisition database. It also exposes the same read interface as
`AcousticSQlite` (``parameters``, ``fetch_waveform``, ``fetch_column``, ...), so
`AcousticMatScanDatabase` can build the HDF5 file straight from the MAT files, without SQLite.
"""
from __future__ import annotations

import math
import re
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import scipy.io
from scipy.signal import hilbert, resample_poly, sosfiltfilt
from tqdm import tqdm

from .acoustic_datasets import AcousticScanDatabase
from .sqlite_datasets import AcousticSQlite

DataKind = Literal["reflection", "transmission"]

# file pattern, MATLAB variable name, sub-folder and acoustics waveform column for each kind
_KIND_CONFIG: dict[str, dict[str, str]] = {
    "reflection": {
        "glob": "ReCols*.mat",
        "mat_key": "ReCols",
        "folder": "Reflection",
        "column": "voltage_echo_forward",
    },
    "transmission": {
        "glob": "TrCols*.mat",
        "mat_key": "TrCols",
        "folder": "Transmission",
        "column": "voltage_transmission_forward",
    },
}

# Acquisition settings that can't be read from the MAT files. Defaults copied from
# ultrasonicTesting/runUltrasonicExperiment.py; override via AcousticMat(parameters={...}).
DEFAULT_PARAMETERS: dict[str, Any] = {
    "axis": "X",
    "distance": -3,
    "transducerFrequency": 5,           # MHz
    "pulserType": "standard",
    "measureDelay": 0,                 # us after trigger; offsets the time axis
    "voltageRange": 1,
    "autoRange": False,
    "autoRangeEcho": False,
    "waves": 1000,
    "halfCycles": 16,
    "voltageOffsetForward": 0.0,
    "voltageOffsetReverse": 0.0,
    "gainForward": 500,
    "gainReverse": 500,
    "picoModule": 1,
    "pulseModule": 0,
    "rfSwitch": 2,
    "t0PulseSwitch": 0,
    "t0ReceiveSwitch": 0,
    "t1PulseSwitch": 1,
    "t1ReceiveSwitch": 1,
    "experimentBaseName": "test_multiscan_data",
    "postAnalysis": False,
    "scanInterval": 3600,
    "numberOfScans": 10,
    "pulseInterval": 1,
    "experimentTime": 5,
    "sweepParams": {},
    "pulserPort": "/dev/ttyUSB0",
    "scannerPort": "/dev/ttyUSB1",
    "dllFile": "C://USUTSDK//USBUTSDKC//USBUT.dll",
    "multiplexerPort": "/dev/ttyUSB0",
    "transducerHolderHeight": 50,
    "scannerMaxDimensions": (220, 220, 240),
}


@dataclass
class ScanGeometry:
    """Time and space sampling of a MAT scan export.

    Attributes
    ----------
    samples_per_us : float | None
        Samples per microsecond along the time axis (rows). ``None`` stores sample indices as time.
    horizontal_step : float | None
        Step between scan columns, i.e. ``*Cols{c}.mat`` files (mm), along ``X`` (= ``primaryAxisStep``).
    vertical_step : float | None
        Step between scan rows, i.e. matrix columns (mm), along ``Z`` (= ``secondaryAxisStep``).
    min_sample_index, max_sample_index : int
        Inclusive row window ``[min_sample_index : max_sample_index + 1]`` kept from each matrix.
    n_time_steps : int | None
        Number of time samples after trimming (read from the files).
    n_scan_rows, n_scan_cols : int | None
        Scan grid shape, read from the files: rows = matrix columns, cols = number of files.
    """

    samples_per_us: float | None = 200.0
    horizontal_step: float | None = 1.0
    vertical_step: float | None = -1.0
    min_sample_index: int = 0
    max_sample_index: int = 10_000
    n_time_steps: int | None = None
    n_scan_rows: int | None = None
    n_scan_cols: int | None = None


class AcousticMat:
    """Load ReCols/TrCols MAT exports and write an AcousticSQlite-compatible database."""

    def __init__(
        self,
        root: str | Path,
        geometry: ScanGeometry | None = None,
        parameters: dict[str, Any] | None = None,
        **geometry_kwargs: Any,
    ) -> None:
        """Initialize the AcousticMat.

        Parameters
        ----------
        root : str | Path
            Folder containing ``Reflection/`` and/or ``Transmission/`` sub-folders,
            or a folder holding the ``.mat`` files directly.
        geometry : ScanGeometry | None, optional
            Sampling settings. Built from ``geometry_kwargs`` if not given.
        parameters : dict[str, Any] | None, optional
            Acquisition settings that override `DEFAULT_PARAMETERS` (e.g. ``transducerFrequency``).
        **geometry_kwargs : Any
            `ScanGeometry` fields; override the matching fields of ``geometry``.
        """
        self.root = Path(root)
        self.geometry = geometry if geometry is not None else ScanGeometry()
        for key, value in geometry_kwargs.items():
            if not hasattr(self.geometry, key):
                raise TypeError(f"Unknown ScanGeometry field '{key}'")
            setattr(self.geometry, key, value)
        self.acquisition = {**DEFAULT_PARAMETERS, **(parameters or {})}  # acquisition settings
        self.path = str(self.root)  # same attribute as AcousticSQlite
        self._cache: dict[tuple[str, int], np.ndarray] = {}  # last loaded matrix per kind

        # {kind: {scan index: path}}, only kinds with at least one file
        self.files = {kind: files for kind in _KIND_CONFIG if (files := self.find_files(kind))}
        if not self.files:
            raise FileNotFoundError(f"No ReCols*.mat or TrCols*.mat files found under {self.root}")

        # scan indices present for every kind, so reflection and transmission rows line up
        common = set.intersection(*(set(f) for f in self.files.values()))
        for kind, files in self.files.items():
            if missing := sorted(set(files) - common):
                warnings.warn(f"{kind}: scans {missing} have no matching file in the other kind and are skipped")
        self.scan_indices = sorted(common)  # = scan column indices c (1-based)
        self._read_grid_shape()

    def __len__(self) -> int:
        """Get the number of waveforms per kind (= rows of the ``acoustics`` table), like `AcousticSQlite`.

        Returns
        -------
        int
            ``n_scan_rows * n_scan_cols``.
        """
        return self.geometry.n_scan_rows * self.geometry.n_scan_cols

    def __iter__(self) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Iterate over scans as ``(scan index, {kind: trimmed matrix})``."""
        for k in self.scan_indices:
            yield k, {kind: self.load_matrix(kind, k) for kind in self.files}

    # -------------------------------------------------------------------------
    # Discovery / loading
    # -------------------------------------------------------------------------

    @staticmethod
    def scan_index(path: str | Path) -> int:
        """Parse the scan index from a filename, e.g. 17 from ``ReCols17.mat``.

        Parameters
        ----------
        path : str | Path
            The path to the MAT file.

        Returns
        -------
        int
            The scan index, or -1 if the stem does not end in digits.
        """
        match = re.search(r"(\d+)$", Path(path).stem)
        return int(match.group(1)) if match else -1

    def find_files(self, kind: DataKind) -> dict[int, Path]:
        """Find the MAT files of one kind, keyed and sorted by scan index.

        Parameters
        ----------
        kind : DataKind
            ``"reflection"`` or ``"transmission"``.

        Returns
        -------
        dict[int, Path]
            Mapping of scan index to file path.
        """
        cfg = _KIND_CONFIG[kind]
        folder = self.root / cfg["folder"]
        folder = folder if folder.is_dir() else self.root
        paths = [p for p in folder.glob(cfg["glob"]) if self.scan_index(p) >= 0]
        return {self.scan_index(p): p for p in sorted(paths, key=self.scan_index)}

    def print_mat_metadata(self, kind: DataKind | None = None, k: int | None = None) -> None:
        """Print the raw metadata of the MAT files (header, version, globals, variables).

        Parameters
        ----------
        kind : DataKind | None, optional
            Only this kind, by default all kinds found.
        k : int | None, optional
            Only this scan index, by default every file.
        """
        for kind_ in [kind] if kind else self.files:
            for idx, path in self.files[kind_].items():
                if k is not None and idx != k:
                    continue
                mat = scipy.io.loadmat(path)
                print(f"{kind_} | {path.name}")
                for key in ("__header__", "__version__", "__globals__"):
                    value = mat.get(key)
                    print(f"    {key}: {value.decode(errors='replace') if isinstance(value, bytes) else value}")
                # name, shape and MATLAB class of every stored variable
                for name, shape, mclass in scipy.io.whosmat(path):
                    print(f"    {name}: shape={shape}, class={mclass}, dtype={mat[name].dtype}")

    def load_matrix(self, kind: DataKind, k: int) -> np.ndarray:
        """Load one scan matrix and trim it to the sample window.

        Parameters
        ----------
        kind : DataKind
            ``"reflection"`` or ``"transmission"``.
        k : int
            The 1-based scan column (file number).

        Returns
        -------
        np.ndarray
            The ``(n_time_steps, n_scan_rows)`` matrix.
        """
        path = self.files[kind][k]
        mat = scipy.io.loadmat(path)
        key = _KIND_CONFIG[kind]["mat_key"]
        if key not in mat:
            raise KeyError(f"{path.name}: expected variable '{key}' in .mat file")
        lo, hi = self.geometry.min_sample_index, self.geometry.max_sample_index
        return np.ascontiguousarray(mat[key][lo : hi + 1, :])

    # -------------------------------------------------------------------------
    # Derived axes
    # -------------------------------------------------------------------------

    def time_ns(self, n_rows: int) -> np.ndarray:
        """Build the time axis in nanoseconds (the unit AcousticSQlite expects).

        Parameters
        ----------
        n_rows : int
            Number of samples after trimming.

        Returns
        -------
        np.ndarray
            ``measureDelay + sample / samples_per_us`` in ns (as in picoscope.py), or sample
            indices if ``samples_per_us`` is unset.
        """
        samples = np.arange(n_rows, dtype=float) + self.geometry.min_sample_index
        if self.geometry.samples_per_us is None:
            return samples
        return (self.acquisition["measureDelay"] + samples / self.geometry.samples_per_us) * 1e3

    def position(self, scan_row: int, scan_col: int) -> tuple[float | None, float | None]:
        """Get the ``(X, Z)`` position in mm of a grid point, with (1, 1) at the origin.

        Parameters
        ----------
        scan_row : int
            The 1-based scan row (matrix column + 1), vertical.
        scan_col : int
            The 1-based scan column (file number), horizontal.

        Returns
        -------
        tuple[float | None, float | None]
            ``(X, Z)``, with ``None`` where the step is unset.
        """
        h, v = self.geometry.horizontal_step, self.geometry.vertical_step
        x = (scan_col - 1) * h if h is not None else None
        z = (scan_row - 1) * v if v is not None else None
        return x, z

    def scan_grid(self, kind: DataKind) -> np.ndarray:
        """Load every waveform of one kind onto the scan grid.

        Parameters
        ----------
        kind : DataKind
            ``"reflection"`` or ``"transmission"``.

        Returns
        -------
        np.ndarray
            ``(n_scan_rows, n_scan_cols, n_time_steps)`` array; ``[r - 1, i]`` is scan row r of
            ``self.scan_indices[i]``.
        """
        return np.stack([self.load_matrix(kind, c).T for c in self.scan_indices], axis=1)

    def build_parameters(self, db_path: str | Path | None = None) -> dict[str, Any]:
        """Build the ``parameters`` row: defaults/overrides plus values inferred from the files.

        Parameters
        ----------
        db_path : str | Path | None, optional
            Output database; fills ``experimentFolder`` / ``experimentName`` / ``fileName``.

        Returns
        -------
        dict[str, Any]
            Parameter name to value, in the acquisition software's key order where possible.
        """
        g = self.geometry
        modes = {"reflection": "echo", "transmission": "transmission"}
        kinds = [modes[k] for k in self.files]
        db_path = Path(db_path) if db_path is not None else self.root / self.root.name
        inferred = {
            "gui": False,
            "experiment": "single scan",
            "collectionMode": kinds[0] if len(kinds) == 1 else "both",
            "measureTime": g.n_time_steps / g.samples_per_us if g.samples_per_us else None,  # us
            "samples": g.n_time_steps,                                                       # <- n_time_steps
            "dt": 1e-6 / g.samples_per_us if g.samples_per_us else None,                     # s, <- samples_per_us
            "multiplexer": True,            # gives voltage_<mode>_<direction> column names
            "collectionDirection": "forward",
            "experimentFolder": str(db_path.parent.resolve()),
            "experimentName": db_path.stem,
            "saveFormat": "sqlite",
            "primaryAxis": "X",
            "secondaryAxis": "Z",
            # primary axis = scan columns (files), secondary = scan rows; ultrasonicScan.py uses
            # n_points = ceil(range / |step|) + 1, so range = (n - 1) * |step|
            "primaryAxisRange": abs(g.horizontal_step) * (g.n_scan_cols - 1) if g.horizontal_step is not None else None,
            "primaryAxisStep": g.horizontal_step,                                            # <- horizontal_step
            "secondaryAxisRange": abs(g.vertical_step) * (g.n_scan_rows - 1) if g.vertical_step is not None else None,
            "secondaryAxisStep": g.vertical_step,                                            # <- vertical_step
            "fileName": str(db_path.with_suffix("")),
        }
        # MAT-specific provenance; geometry fields already mapped above are not repeated
        extra = {"data_source": "mat", "mat_dir": str(self.root.resolve()),
                 "min_sample_index": g.min_sample_index, "max_sample_index": g.max_sample_index}
        return {**self.acquisition, **inferred, **extra}

    # -------------------------------------------------------------------------
    # AcousticSQlite-compatible read interface (used by AcousticMatScanDatabase)
    # Row i of the virtual acoustics table = collection_index i = file position i % n_scan_cols,
    # matrix column i // n_scan_cols (X fastest, as in to_sqlite).
    # -------------------------------------------------------------------------

    def __enter__(self) -> AcousticMat:
        """Enter the context manager (nothing to open)."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit the context manager and drop cached matrices."""
        self.close()

    def close(self) -> None:
        """Drop cached matrices. Nothing else to close."""
        self._cache.clear()

    @property
    def parameters(self) -> dict[str, Any]:
        """Parameters as `AcousticSQlite.parameters` would show them after export (incl. ``dt``, ``f_s``, ``omega_scaled``).

        Returns
        -------
        dict[str, Any]
            Parameter name to value.
        """
        # plain property + manual cache (cached_property breaks under IPython %autoreload)
        if getattr(self, "_parameters", None) is not None:
            return self._parameters
        params = self.build_parameters()
        f = params.get("transducerFrequency")
        f = float(f) * 1e6 if f is not None else None
        dt = params.get("dt")
        params.update({"f_s": 1 / dt if dt else None, "omega_scaled": f * dt if f and dt else None})
        self._parameters = params
        return params

    @property
    def waveform_columns(self) -> list[str]:
        """Get the waveform column names, e.g. ``['voltage_echo_forward', 'voltage_transmission_forward']``."""
        return [_KIND_CONFIG[kind]["column"] for kind in self.files]

    def _kind(self, waveform: str) -> str:
        """Map a waveform column name to its kind."""
        for kind in self.files:
            if _KIND_CONFIG[kind]["column"] == waveform:
                return kind
        raise ValueError(f"Column '{waveform}' does not exist, options: {self.waveform_columns}")

    def fetch_time(self, row: int = 0) -> np.ndarray:
        """Fetch the time array in ns (the same for every row).

        Parameters
        ----------
        row : int, optional
            Ignored, kept for compatibility with `AcousticSQlite.fetch_time`.

        Returns
        -------
        np.ndarray
            The time array.
        """
        return self.time_ns(self.geometry.n_time_steps)

    def fetch_column(self, column: str, table: str = "acoustics") -> np.ndarray:
        """Fetch a scalar column of the virtual ``acoustics`` table, ordered by collection_index.

        Parameters
        ----------
        column : str
            One of ``collection_index``, ``scan_row``, ``scan_col``, ``X``, ``Z``, ``time_collected``,
            ``voltageOffsetForward``, ``gainForward``.
        table : str, optional
            Only ``"acoustics"`` is supported.

        Returns
        -------
        np.ndarray
            One value per row.
        """
        if table != "acoustics":
            raise ValueError(f"Only the 'acoustics' table can be fetched column-wise, not '{table}'")
        n_cols, n = self.geometry.n_scan_cols, len(self)
        i = np.arange(n)
        scan_row = i // n_cols + 1
        scan_col = np.asarray(self.scan_indices)[i % n_cols]
        h, v = self.geometry.horizontal_step, self.geometry.vertical_step
        columns = {
            "collection_index": i,
            "scan_row": scan_row,
            "scan_col": scan_col,
            "X": (scan_col - 1) * h if h is not None else np.full(n, np.nan),
            "Z": (scan_row - 1) * v if v is not None else np.full(n, np.nan),
            "time_collected": np.full(n, np.nan),
            "voltageOffsetForward": np.full(n, float(self.acquisition["voltageOffsetForward"])),
            "gainForward": np.full(n, int(self.acquisition["gainForward"])),
        }
        if column not in columns:
            raise ValueError(f"Column '{column}' does not exist in 'acoustics'")
        return columns[column]

    def fetch_block(self, waveform: str, file_position: int) -> np.ndarray:
        """Fetch every waveform of one MAT file (one scan column) at once.

        Parameters
        ----------
        waveform : str
            The waveform column, e.g. ``'voltage_echo_forward'``.
        file_position : int
            0-based position in ``scan_indices`` (= x index of the grid).

        Returns
        -------
        np.ndarray
            ``(n_time_steps, n_scan_rows)`` matrix; column z is scan row z + 1.
        """
        key = (self._kind(waveform), self.scan_indices[file_position])
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != key[0]}  # keep one file per kind
            self._cache[key] = self.load_matrix(*key)
        return self._cache[key]

    def fetch_waveform(self, waveform: str, row: int) -> np.ndarray:
        """Fetch one waveform by row (= collection_index), like `AcousticSQlite.fetch_waveform`.

        Parameters
        ----------
        waveform : str
            The waveform column, e.g. ``'voltage_echo_forward'``.
        row : int
            The row of the virtual acoustics table.

        Returns
        -------
        np.ndarray
            The waveform.
        """
        n_cols = self.geometry.n_scan_cols
        return self.fetch_block(waveform, row % n_cols)[:, row // n_cols]

    def fetch_waveform_batch(self, waveform: str, rows: Any) -> list[np.ndarray]:
        """Fetch several waveforms by row, like `AcousticSQlite.fetch_waveform_batch`.

        Parameters
        ----------
        waveform : str
            The name of the waveform column.
        rows : Iterable[int]
            The row indices (collection_index) to fetch.
        """
        return [self.fetch_waveform(waveform, int(row)) for row in rows]

    def print_schema(self) -> None:
        """Pretty-print the virtual ``acoustics`` columns and ``parameters`` keys, like `AcousticSQlite.print_schema`."""
        columns = ["collection_index", "scan_row", "scan_col", "X", "Z", "time", "time_collected", *self.waveform_columns]
        tables = {"acoustics": columns, "parameters": list(self.parameters)}
        for i, (table, cols) in enumerate(tables.items()):
            last_table = i == len(tables) - 1
            print(f"{'└── ' if last_table else '├── '}{table}")
            prefix = "    " if last_table else "│   "
            for j, col in enumerate(cols):
                print(f"{prefix}{'└── ' if j == len(cols) - 1 else '├── '}{col}")

    # -------------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------------

    def to_sqlite(self, db_path: str | Path, overwrite: bool = False, verbose: bool = True) -> Path:
        """Write all scans into an AcousticSQlite-compatible database.

        Parameters
        ----------
        db_path : str | Path
            Output SQLite file.
        overwrite : bool, optional
            Replace an existing file, by default False.
        verbose : bool, optional
            Show a progress bar, by default True.

        Returns
        -------
        Path
            The resolved database path.
        """
        # these feed samples/dt/AxisStep/AxisRange, which AcousticScanDatabase needs as numbers
        missing = [f for f in ("samples_per_us", "horizontal_step", "vertical_step") if getattr(self.geometry, f) is None]
        if missing:
            raise ValueError(f"ScanGeometry fields {missing} are None; set them before exporting")
        db_path = Path(db_path)
        if db_path.exists():
            if not overwrite:
                raise FileExistsError(f"{db_path} exists; pass overwrite=True to replace it")
            db_path.unlink()
        db_path.parent.mkdir(parents=True, exist_ok=True)

        waveform_columns = [_KIND_CONFIG[kind]["column"] for kind in self.files]
        serialize = AcousticSQlite.serialize_array
        params = self.build_parameters(db_path)

        # database.py stores the echo gain/offset per row when autoRangeEcho is on
        gain_offset = {}
        if "reflection" in self.files and params["autoRangeEcho"]:
            gain_offset = {"voltageOffsetForward": float(params["voltageOffsetForward"]),
                           "gainForward": int(params["gainForward"])}

        con = sqlite3.connect(db_path)
        try:
            self._create_acoustics_table(con, waveform_columns, gain_offset)
            columns = ["collection_index", "scan_row", "scan_col", "X", "Z", "time", "time_collected",
                       *gain_offset, *waveform_columns]
            query = f"INSERT INTO acoustics ({','.join(map(self._quote, columns))}) VALUES ({','.join('?' * len(columns))})"

            collection_index, time_blob = 0, None
            n_scan_cols = self.geometry.n_scan_cols
            for i, (c, mats) in enumerate(tqdm(self, total=len(self.scan_indices), desc="Exporting MAT scans", unit="file", disable=not verbose)):
                shapes = {kind: m.shape for kind, m in mats.items()}
                if len(set(shapes.values())) > 1:
                    raise ValueError(f"Scan column {c}: matrix shapes differ between kinds {shapes}")
                n_time, n_scan_rows = next(iter(shapes.values()))
                if time_blob is None:
                    time_blob = serialize(self.time_ns(n_time))

                # one acoustics row per scan row r (= matrix column r - 1) of scan column c.
                # collection_index follows the acquisition order, primary axis (X, scan columns) fastest:
                # index = i + (r - 1) * n_scan_cols, as AcousticScanDatabase.block_index expects
                rows = [
                    (i + (r - 1) * n_scan_cols, r, c, *self.position(r, c), time_blob, None,
                     *gain_offset.values(), *(serialize(m[:, r - 1]) for m in mats.values()))
                    for r in range(1, n_scan_rows + 1)
                ]
                con.executemany(query, rows)
                collection_index += n_scan_rows  # running count of waveforms written

            self._write_parameters(con, params)
            con.commit()
        finally:
            con.close()

        if verbose:
            print(f"SQLite DB written: {db_path.resolve()} ({collection_index} waveforms)")
        return db_path.resolve()

    def to_acoustic_sqlite(self, db_path: str | Path, **kwargs: Any) -> AcousticSQlite:
        """Export to SQLite and open the result.

        Parameters
        ----------
        db_path : str | Path
            Output SQLite file.
        **kwargs : Any
            Passed to `to_sqlite`.

        Returns
        -------
        AcousticSQlite
            The opened database.
        """
        return AcousticSQlite(self.to_sqlite(db_path, **kwargs))

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _read_grid_shape(self) -> None:
        """Fill ``n_scan_rows`` / ``n_scan_cols`` from the MAT headers (no data loaded)."""
        shapes = set()
        for kind, files in self.files.items():
            key = _KIND_CONFIG[kind]["mat_key"]
            for c in self.scan_indices:
                shapes |= {shape for name, shape, _ in scipy.io.whosmat(files[c]) if name == key}
        if len(shapes) != 1:
            raise ValueError(f"MAT matrices have inconsistent shapes: {sorted(shapes)}")
        n_samples, self.geometry.n_scan_rows = shapes.pop()
        lo, hi = self.geometry.min_sample_index, self.geometry.max_sample_index
        self.geometry.n_time_steps = len(range(n_samples)[lo : hi + 1])
        self.geometry.n_scan_cols = len(self.scan_indices)
        if self.scan_indices != list(range(1, len(self.scan_indices) + 1)):
            warnings.warn(f"Scan columns are not 1..{len(self.scan_indices)}: {self.scan_indices}")

    def _create_acoustics_table(
        self, con: sqlite3.Connection, waveform_columns: list[str], gain_offset: dict[str, Any]
    ) -> None:
        """Create the ``acoustics`` table (one row per waveform), typed like ultrasonicTesting/database.py."""
        extra = "".join(f",\n    {self._quote(c)} {'REAL' if isinstance(v, float) else 'INT'}" for c, v in gain_offset.items())
        waveforms = "".join(f",\n    {self._quote(c)} array" for c in waveform_columns)
        con.execute(f"""
            CREATE TABLE acoustics (
                collection_index INTEGER PRIMARY KEY,  -- running waveform index 0..N-1
                scan_row INTEGER NOT NULL,             -- 1-based scan row = matrix column + 1
                scan_col INTEGER NOT NULL,             -- 1-based scan column c from *Cols{{c}}.mat
                X REAL,                                -- horizontal position (mm)
                Z REAL,                                -- vertical position (mm)
                time array,
                time_collected REAL{extra}{waveforms}
            )
        """)

    def _write_parameters(self, con: sqlite3.Connection, params: dict[str, Any]) -> None:
        """Write the single-row ``parameters`` table.

        Follows ultrasonicTesting/database.py: exact ``int``/``float`` stay numeric (INT/REAL),
        everything else (bools, None, tuples, dicts) is stored as ``str(value)`` TEXT.
        """
        types = {int: "INT", float: "REAL"}
        # numpy scalars (e.g. np.float64 steps) -> Python numbers, so they aren't stored as TEXT
        params = {k: v.item() if isinstance(v, np.generic) else v for k, v in params.items()}
        values = [v if type(v) in types else str(v) for v in params.values()]
        con.execute(
            "CREATE TABLE parameters ("
            + ", ".join(f"{self._quote(k)} {types.get(type(v), 'TEXT')}" for k, v in params.items())
            + ")"
        )
        con.execute(f"INSERT INTO parameters VALUES ({','.join('?' * len(params))})", values)

    @staticmethod
    def _quote(identifier: str) -> str:
        """Quote a table or column name for SQL."""
        return '"' + identifier.replace('"', '""') + '"'


class AcousticMatScanDatabase(AcousticScanDatabase):
    """`AcousticScanDatabase` filled straight from ReCols/TrCols MAT folders, without an SQLite step.

    Each entry of ``sqlite_paths`` is a MAT folder (as given to `AcousticMat`) instead of an SQLite file; one folder
    is one scan. Everything downstream of the raw data (preprocessing, alignment, analysis, viz) is inherited unchanged.
    The raw data is written one HDF5 chunk block at a time (``x0:x1, z0:z1``), from whole MAT matrices, so each chunk
    is written once and the Hilbert transform is vectorized.
    """

    def __init__(self, parent_folder: str, h5_name: str, mat_dirs: str | Path | list | None = None,
                 mat_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        """Initialize the AcousticMatScanDatabase.

        Parameters
        ----------
        parent_folder : str
            The folder containing the HDF5 file.
        h5_name : str
            The name of the HDF5 file.
        mat_dirs : str | Path | list | None, optional
            MAT folder(s) with ``Reflection/`` and/or ``Transmission/``. Concatenated along R like SQLite files.
            None to open an existing HDF5 file only.
        mat_kwargs : dict[str, Any] | None, optional
            Passed to every `AcousticMat`, e.g. ``{'samples_per_us': 200, 'parameters': {'measureDelay': 0}}``.
        **kwargs : Any
            Passed to `AcousticScanDatabase` (e.g. ``on_mismatch``).
        """
        self.mat_kwargs = mat_kwargs or {}
        super().__init__(parent_folder=parent_folder, h5_name=h5_name, sqlite_paths=mat_dirs, **kwargs)

    # -------------------------------------------------------------------------
    # Sources: AcousticMat instead of AcousticSQlite
    # -------------------------------------------------------------------------

    def _open_source(self, f: int) -> AcousticMat:
        """Open MAT folder f as an `AcousticMat`."""
        return AcousticMat(self.sqlite_paths[f], **self.mat_kwargs)

    def _iter_sqlite(self) -> Iterator[tuple[int, AcousticMat]]:
        """Open the MAT folders one at a time (same contract as `AcousticDatabase._iter_sqlite`)."""
        if not self.sqlite_paths: raise ValueError('No mat_dirs given')
        for f in range(len(self.sqlite_paths)):
            with self._open_source(f) as src:
                yield f, src

    def print_sqlite_schema(self, file_index: int = 0) -> None:
        """Print the virtual schema of one MAT folder (see `AcousticMat.print_schema`).

        Parameters
        ----------
        file_index : int, optional
            Index of the MAT folder in `sqlite_paths`, by default 0.
        """
        with self._open_source(file_index) as src:
            src.print_schema()

    def idx_sqlite_data_generator(self) -> Iterator[tuple[tuple, np.ndarray]]:
        """Per-waveform generator, kept for compatibility; `sqlite_to_h5` uses the faster `fill_raw_from_mat`."""
        labels = self.parameters['waveform_labels']
        lookup = self._source_lookup()
        srcs = {}
        try:
            for idx in self.index_generator():
                f, row = lookup[idx[1:]]
                if f < 0: continue
                if f not in srcs: srcs[f] = self._open_source(f)
                yield idx, self._align_waveform(f, srcs[f].fetch_waveform(labels[idx[0]], int(row)))
        finally:
            for src in srcs.values(): src.close()

    # -------------------------------------------------------------------------
    # Cross-correlation reference
    # -------------------------------------------------------------------------

    def _setup_mother_waveform(self, mother_db_path, thresh=0.1, butterworth_filter=True, check=True, **kwargs):
        """Load the mother waveform for cross-correlation from a MAT folder or an SQLite file.

        A MAT folder (e.g. a blank-oil reference scan) is read with `AcousticMat`; anything else goes to
        `AcousticDatabase._setup_mother_waveform`. Uses the same crop formula as there,
        ``(2*first - peak, 2*last - peak)``, but `first`/`last` only span the envelope lobe around the
        strongest peak, so later echoes are cut off and only that pulse is kept.

        Parameters
        ----------
        mother_db_path : str | Path
            MAT folder with ``Reflection/`` and/or ``Transmission/``, or an SQLite file.
        thresh : float, optional
            Hilbert-envelope threshold for cropping, by default 0.1.
        butterworth_filter : bool, optional
            Apply the preprocessing band-pass filter (`self.sos`) first, by default True. Skipped with a message if the
            preprocessing had no filter (see `_mother_filter_sos`).
        check : bool, optional
            Plot the crop against the surrounding waveform and ask to confirm it, see `check_mother_waveform`.
            By default True.
        **kwargs
            ``row`` (collection_index of the reference waveform, default 0),
            ``mother_column`` (waveform column, default ``'voltage_transmission_forward'`` if present),
            ``mother_mat_kwargs`` (`AcousticMat` settings for the reference, default ``self.mat_kwargs``).

        Returns
        -------
        tuple
            The cropped waveform, the cropped time array (ns), and the transducer frequency (MHz).
        """
        if not Path(mother_db_path).is_dir():
            return super()._setup_mother_waveform(mother_db_path, thresh, butterworth_filter, check, **kwargs)

        row = kwargs.get('row', 0)
        with AcousticMat(mother_db_path, **kwargs.get('mother_mat_kwargs', self.mat_kwargs)) as mother:
            default = 'voltage_transmission_forward'
            column = kwargs.get('mother_column', default if default in mother.waveform_columns else mother.waveform_columns[0])
            mother_waveform = mother.fetch_waveform(column, row).astype('f8')
            mother_time_array = mother.fetch_time()
            transducerFrequency = mother.parameters['transducerFrequency']
        print(f'Mother waveform: {column}, row {row} of {mother_db_path}')

        sos = self._mother_filter_sos() if butterworth_filter else None
        if sos is not None: mother_waveform = sosfiltfilt(sos, mother_waveform)

        # crop of AcousticDatabase._setup_mother_waveform, (2*first - peak, 2*last - peak), but first/last are
        # the edges of the contiguous region above thresh around the strongest peak (not of the whole waveform)
        envelope = np.abs(hilbert(mother_waveform))
        max_ind = int(np.argmax(envelope))
        below = envelope <= envelope.max()*thresh
        before, after = np.where(below[:max_ind])[0], np.where(below[max_ind:])[0]
        first = before[-1] + 1 if before.size else 0
        last = max_ind + after[0] - 1 if after.size else len(envelope) - 1
        crop = (max(0, 2*first - max_ind), min(len(mother_waveform), 2*last - max_ind + 1))
        if check: self.check_mother_waveform(mother_time_array, mother_waveform, crop, transducerFrequency,
                                             f'{column}, row {row} of {mother_db_path}')
        return mother_waveform[crop[0]:crop[1]], mother_time_array[crop[0]:crop[1]], transducerFrequency

    # -------------------------------------------------------------------------
    # Raw data
    # -------------------------------------------------------------------------

    def sqlite_to_h5(self, check_size: bool = True) -> None:
        """Build the HDF5 file from the MAT folders: parameters, raw data (block-wise) and indexed parameters.

        Parameters
        ----------
        check_size : bool, optional
            Passed to `setup_raw_dataset`, by default True.
        """
        self.setup_parameters()
        self.setup_raw_dataset(check_size=check_size)
        self.fill_raw_from_mat()
        self.write_indexed_parameters()
        print('\tFinished')

    mat_to_h5 = sqlite_to_h5  # clearer name for MAT sources

    def _align_block(self, f: int, data: np.ndarray) -> np.ndarray:
        """Vectorized `_align_waveform`: apply the time alignment of file f along the last axis."""
        alignment = self.parameters.get('alignment')
        if not alignment: return data
        a = alignment['files'][f]
        if a['up'] != a['down']: data = resample_poly(data, a['up'], a['down'], axis=-1)
        return data[..., a['start']:a['start'] + a['n']]

    def fill_raw_from_mat(self) -> None:
        """Fill ``raw_data/waveforms`` and ``raw_data/hilbert`` one chunk block ``(x0:x1, z0:z1)`` at a time.

        For each block of ``cx`` scan columns (= MAT files, the x chunk size), the files are loaded once per channel,
        then every ``cz`` z-chunk is written as one slab with a vectorized Hilbert transform. Positions without a
        source row (e.g. cropped or incomplete grids) keep the NaN fill value.
        """
        labels = self.parameters['waveform_labels']
        lookup = self._source_lookup()                   # (*middle, 2) -> (file, row)
        squeezed = self.parameters['squeezed']
        offsets = self.parameters['offsets']
        *_, cx, cz, _ = self._chunks(self.shape, 4)       # x/z chunk size of raw_data/waveforms
        X, Z = self.shape[-3], self.shape[-2]
        n_blocks = len(self.sqlite_paths) * len(labels) * math.ceil(X / cx)

        with self.open_h5() as h5, tqdm(total=n_blocks, desc="Filling raw data and hilbert", unit="block") as bar:
            waveform_dset, hilbert_dset = self.get_check_group(h5, 'raw_data')
            for f, src in self._iter_sqlite():
                grid = lookup if squeezed else lookup[offsets[f]]  # (X, Z, 2), scans have R_i = 1
                rows = np.where(grid[..., 0] == f, grid[..., 1], -1)
                lead = () if squeezed else (offsets[f],)
                n_cols = src.geometry.n_scan_cols

                for w, label in enumerate(labels):
                    for x0 in range(0, X, cx):
                        block_rows = rows[x0:x0 + cx]                    # (cx, Z)
                        valid = block_rows >= 0
                        files = np.unique(block_rows[valid] % n_cols)    # file positions needed
                        if files.size == 0:
                            bar.update(); continue
                        # (n_files, n_scan_rows, T) for this block, as float32
                        stack = np.stack([src.fetch_block(label, int(i)).T.astype('f4') for i in files])
                        k = np.searchsorted(files, block_rows % n_cols)  # file -> slot in stack

                        for z0 in range(0, Z, cz):
                            r = block_rows[:, z0:z0 + cz]
                            v = valid[:, z0:z0 + cz]
                            data = stack[k[:, z0:z0 + cz], np.where(v, r // n_cols, 0)]  # (cx, cz, T_src)
                            data = self._align_block(f, data).astype('f4')
                            data[~v] = np.nan
                            idx = (w, *lead, slice(x0, x0 + r.shape[0]), slice(z0, z0 + r.shape[1]))
                            waveform_dset[idx] = data
                            analytic = hilbert(np.nan_to_num(data), axis=-1).astype('c8')
                            analytic[~v] = np.nan
                            hilbert_dset[idx] = analytic
                        bar.update()
