'''Pressure datasets loaded from xlsx logger exports and cached in HDF5.

The xlsx files have the headings: Time, Unit, Channel 1, Channel 2, Channel 3, Channel 4.
Only one channel is in use at a time, so a single channel is kept per file.
Times are stored as Unix time (float64 seconds since 1970-01-01 UTC), the same as the acoustic query times,
so an AcousticDatabase can match each collection to its nearest pressure reading with `nearest`.
'''

import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE" # Disable HDF5 file locking, matches acoustic_datasets

import h5py
import numpy as np
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo
from dateutil.tz import tzlocal

from ..utils import print_h5_schema


class PressureDataset:
    '''Pressure time series built from xlsx files and stored in an HDF5 file.

    HDF5 layout::

        pressure/
        |--time      float64 (N,)  Unix seconds (UTC), strictly increasing
        |--pressure  float64 (N,)
        |--attrs: unit, time_units, timezone, channels (per source file), source_files (time-ordered)
    '''

    group_name = 'pressure'
    channel_columns = ['Channel 1', 'Channel 2', 'Channel 3', 'Channel 4']
    default_channel = 'Channel 1'

    def __init__(self, parent_folder: str, h5_name: str, pressure_files: list, tol: float = 5.0, timezone: str | None = None, overwrite: bool = False):
        '''Initialize the PressureDataset. Builds the HDF5 cache from the xlsx files if it does not exist.

        Parameters
        ----------
        parent_folder : str
            The folder containing the HDF5 file.
        h5_name : str
            The name of the HDF5 file.
        pressure_files : list
            The xlsx files to load. Order does not matter, they are sorted by their first Time entry.
        tol : float, optional
            Min fluctuation (max - min, in the file's Unit) for a channel to count as in use, by default 5.0.
        timezone : str | None, optional
            IANA timezone the xlsx Time column was logged in (e.g. 'America/New_York'), used to convert
            naive datetimes to Unix time. By default None, the local timezone of this machine.
        overwrite : bool, optional
            Rebuild the HDF5 cache from the xlsx files even if it exists, by default False.
        '''
        self.parent_folder = parent_folder
        self.h5_name = f'{self.parent_folder}/{h5_name}'
        self.pressure_files = pressure_files
        self.tol = tol
        self.timezone = ZoneInfo(timezone) if timezone else tzlocal()
        self.time = np.empty(0) # cached time array, used for nearest-time lookups

        if overwrite or not self.has_group(): self.xlsx_to_h5(self.pressure_files)
        else: self.add_files(self.pressure_files) # only files not already in the HDF5 file are read
        self.load_time()

    __len__ = lambda self: len(self.time)

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------

    def open_h5(self, mode='a') -> h5py.File:
        '''Open the HDF5 file.

        Parameters
        ----------
        mode : str, optional
            The mode to open the file in, by default 'a'.

        Returns
        -------
        h5py.File
            The open h5py file.
        '''
        return h5py.File(self.h5_name, mode)

    def has_group(self) -> bool:
        '''Check if the HDF5 file exists and contains the pressure group.'''
        if not os.path.exists(self.h5_name): return False
        with self.open_h5('r') as h5: return self.group_name in h5

    def print_schema(self):
        '''Print the schema of the HDF5 file. See `utils.print_h5_schema`.'''
        print_h5_schema(self.h5_name)

    @property
    def added_files(self) -> list:
        '''The source files already written to the HDF5 file (absolute paths, in time order).'''
        if not self.has_group(): return []
        with self.open_h5('r') as h5: return [str(f) for f in h5[self.group_name].attrs['source_files']]

    def xlsx_to_h5(self, files: list):
        '''Create (or replace) the pressure group and write the xlsx files to it.

        Parameters
        ----------
        files : list
            The xlsx files. Order does not matter, they are sorted by their first Time entry.
        '''
        with self.open_h5() as h5:
            if self.group_name in h5: del h5[self.group_name]
            group = h5.create_group(self.group_name)
            group.create_dataset('time', shape=(0,), maxshape=(None,), dtype='f8', chunks=True)
            group.create_dataset('pressure', shape=(0,), maxshape=(None,), dtype='f8', chunks=True)
            group.attrs['unit'] = ''
            group.attrs['time_units'] = 'unix seconds (UTC)'
            group.attrs['timezone'] = str(self.timezone) if isinstance(self.timezone, ZoneInfo) else f'local ({datetime.now().astimezone().tzname()})'
            group.attrs['channels'] = np.array([], dtype=h5py.string_dtype())
            group.attrs['source_files'] = np.array([], dtype=h5py.string_dtype())
        self.write_files(self.order_files(self.unique_paths(files)))

    def add_files(self, files: list):
        '''Append files that are not already in the HDF5 file.
        New files that start after the stored data are appended. If any new file starts at or before
        the last stored time, the group is rebuilt from all files (stored + new) so the data stays in time order.

        Parameters
        ----------
        files : list
            The xlsx files. Already added files are skipped, so the full list can be passed every time.
        '''
        added = self.added_files
        new = [f for f in self.unique_paths(files) if f not in added]
        if not new: return
        new = self.order_files(new)

        with self.open_h5('r') as h5:
            time_dset = h5[self.group_name]['time']
            last_time = time_dset[-1] if time_dset.shape[0] else -np.inf

        if self.first_time(new[0]) <= last_time:
            print('New files start before the end of the stored data, rebuilding from all files')
            self.xlsx_to_h5(added + new)
        else: self.write_files(new)
        self.load_time()

    @staticmethod
    def unique_paths(files: list) -> list:
        '''Absolute paths with duplicates removed, keeping the first occurrence.'''
        return list(dict.fromkeys(os.path.abspath(f) for f in files))

    def write_files(self, files: list):
        '''Append time-ordered xlsx files to the pressure group, keeping one channel per file.
        Rows with negative or missing pressure, and rows that overlap a previous file or go backwards in time,
        are dropped. Rows with repeated timestamps are kept and re-timed (see `spread_repeats`).

        Parameters
        ----------
        files : list
            The xlsx files, already in time order (see `order_files`).
        '''
        channels, units = [], []

        with self.open_h5() as h5:
            group = h5[self.group_name]
            time_dset, pressure_dset = group['time'], group['pressure']
            last_time = time_dset[-1] if time_dset.shape[0] else -np.inf

            for file_path in files:
                time, pressure, channel, unit = self.read_file(file_path)
                n_rows = len(time)

                # Drop invalid readings first, so they do not take a slot when repeated timestamps are re-timed
                valid = pressure >= 0 # pressure is never negative, so negative (or NaN) readings are invalid
                time, pressure = time[valid], pressure[valid]

                # Resolve repeated timestamps, then drop rows overlapping previous data or going backwards
                time, n_retimed, n_extra = self.spread_repeats(time)
                ordered = self.monotonic_mask(time, last_time)
                time, pressure = time[ordered], pressure[ordered]
                if len(time): last_time = time[-1]

                # Append to the resizable datasets
                n = time_dset.shape[0]
                time_dset.resize((n + len(time),))
                pressure_dset.resize((n + len(time),))
                time_dset[n:] = time
                pressure_dset[n:] = pressure

                channels.append(channel)
                units.append(unit)
                print(f'{os.path.basename(file_path)}: {channel}, kept {len(time)}/{n_rows} rows. '
                      f'Dropped: {(~valid).sum()} negative/missing pressure, '
                      f'{(~ordered).sum()} covered by earlier data or out of order. '
                      f'Re-timed: {n_retimed} rows with repeated timestamps ({n_extra} needed an extra decimal place)')

            # Extend the per-file metadata, keeping the first unit seen
            if not group.attrs['unit'] and units: group.attrs['unit'] = units[0]
            mixed = set(units) - {group.attrs['unit']}
            if mixed: print(f"Warning: mixed units {mixed}, stored unit is {group.attrs['unit']}")
            group.attrs['channels'] = np.array([*group.attrs['channels'], *channels], dtype=h5py.string_dtype())
            group.attrs['source_files'] = np.array([*group.attrs['source_files'], *files], dtype=h5py.string_dtype())

    def load_time(self):
        '''Load the time array into memory. Pressure values stay on disk and are read on demand.'''
        with self.open_h5('r') as h5:
            group = h5[self.group_name]
            self.time = group['time'][:]
            self.unit = group.attrs['unit']

    def get_data(self, start: int = 0, stop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        '''Read a slice of the time and pressure arrays.

        Parameters
        ----------
        start : int, optional
            The start index, by default 0.
        stop : int | None, optional
            The stop index, by default None (end of the data).

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The time and pressure arrays.
        '''
        with self.open_h5('r') as h5:
            return self.time[start:stop], h5[self.group_name]['pressure'][start:stop]

    # -------------------------------------------------------------------------
    # Files
    # -------------------------------------------------------------------------

    def to_unix(self, time: pd.Series) -> np.ndarray:
        '''Convert a Time column to Unix time (seconds since 1970-01-01 UTC).
        Naive datetimes (no timezone in the xlsx) are interpreted in `self.timezone`.

        Parameters
        ----------
        time : pd.Series
            The Time column: datetime-like, Excel serial days, or Unix seconds.

        Returns
        -------
        np.ndarray
            The times in Unix seconds. Unparseable entries are NaN.

        Raises
        ------
        ValueError
            If the converted times fall outside a plausible Unix range (2001-2096).
        '''
        if pd.api.types.is_numeric_dtype(time):
            values = time.to_numpy(dtype=float)
            if np.nanmax(values, initial=0) < 1e6: # Excel serial days since 1899-12-30, not Unix seconds
                time = pd.Series(pd.Timestamp('1899-12-30') + pd.to_timedelta(values, unit='D'))
            else: return self.check_unix(values)

        time = pd.to_datetime(time, errors='coerce')
        if time.dt.tz is None: time = time.dt.tz_localize(self.timezone, ambiguous='NaT', nonexistent='NaT')
        return self.check_unix(((time - pd.Timestamp(0, tz='UTC')) / pd.Timedelta(seconds=1)).to_numpy(dtype=float))

    @staticmethod
    def check_unix(time: np.ndarray) -> np.ndarray:
        '''Check that times look like Unix seconds (1e9-4e9, i.e. 2001-2096). NaN entries are ignored.'''
        valid = time[~np.isnan(time)]
        if len(valid) and not ((valid > 1e9) & (valid < 4e9)).all():
            raise ValueError(f'Times do not look like Unix seconds: range {valid.min()} to {valid.max()}')
        return time

    def first_time(self, file_path: str) -> float:
        '''Read only the first Time entry of a file.

        Parameters
        ----------
        file_path : str
            The xlsx file.

        Returns
        -------
        float
            The first time in Unix seconds.
        '''
        df = pd.read_excel(file_path, engine='calamine', usecols=['Time'], nrows=1)
        return self.to_unix(df['Time'])[0]

    def order_files(self, files: list) -> list:
        '''Sort files by their first Time entry. Files with no readable first time are dropped.

        Parameters
        ----------
        files : list
            The xlsx files.

        Returns
        -------
        list
            The files in increasing time order.
        '''
        first_times = {f: self.first_time(f) for f in files}
        ordered = sorted((f for f, t in first_times.items() if not np.isnan(t)), key=lambda f: first_times[f])
        dropped = [f for f, t in first_times.items() if np.isnan(t)]
        if dropped: print(f'Dropped files with no readable first time: {dropped}')
        if ordered != [f for f in files if f in ordered]: print('Files were not in time order, sorted by first Time entry')
        return ordered

    def select_channel(self, df: pd.DataFrame) -> str:
        '''Select the channel in use: the channel that fluctuates. Unused channels have no input and sit flat.
        Fluctuation is max - min of the non-negative readings; a channel qualifies if it is above `tol`,
        and the one with the largest fluctuation is chosen. Negative readings are invalid and ignored,
        so an unused channel sitting at a negative offset never qualifies. Defaults to Channel 1 if none qualify.

        Parameters
        ----------
        df : pd.DataFrame
            The file's data, with the Channel columns.

        Returns
        -------
        str
            The selected channel column name.
        '''
        channels = [c for c in self.channel_columns if c in df.columns]
        values = df[channels].where(df[channels] >= 0) # negative -> NaN, skipped by max/min
        fluctuation = values.max() - values.min() # NaN for all-invalid channels, which fails > tol
        fluctuation = fluctuation[fluctuation > self.tol]
        return fluctuation.idxmax() if len(fluctuation) else self.default_channel

    def read_file(self, file_path: str) -> tuple[np.ndarray, np.ndarray, str, str]:
        '''Read one xlsx file and keep only the selected channel.

        Parameters
        ----------
        file_path : str
            The xlsx file.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, str, str]
            The time (Unix seconds), pressure, selected channel, and unit.
        '''
        df = pd.read_excel(file_path, engine='calamine')
        channel = self.select_channel(df)
        unit = str(df['Unit'].iloc[0]) if len(df) else ''
        time = self.to_unix(df['Time'])
        pressure = df[channel].to_numpy(dtype=float)
        return time, pressure, channel, unit

    @staticmethod
    def time_decimals(time: np.ndarray, max_decimals: int = 6) -> int:
        '''Number of decimal places the logger records time with (e.g. 3 for millisecond timestamps).

        Parameters
        ----------
        time : np.ndarray
            The times, in Unix seconds.
        max_decimals : int, optional
            The largest number of decimals checked, by default 6.

        Returns
        -------
        int
            The smallest number of decimals that represents every time exactly.
        '''
        valid = time[~np.isnan(time)]
        if not len(valid): return max_decimals
        relative = valid - np.floor(valid.min()) # small values avoid float precision loss at ~1.7e9
        for decimals in range(max_decimals + 1):
            if np.allclose(relative, np.round(relative, decimals), rtol=0, atol=10.0**-(max_decimals + 1)): return decimals
        return max_decimals

    @classmethod
    def spread_repeats(cls, time: np.ndarray, max_steps: float = 10, max_extra_decimals: int = 3) -> tuple[np.ndarray, int, int]:
        '''Re-time repeated timestamps (consecutive rows with the same time), which come from logger rounding.
        All readings are kept, including identical ones. The n rows sharing time t keep their order and are
        interpolated towards the next distinct time: the k-th row (k = 0..n-1) moves to t + k/n * (t_next - t).
        New times are rounded to the logger's precision. If rounding would make times equal, that repeat
        gets an extra decimal place (up to `max_extra_decimals`).

        Parameters
        ----------
        time : np.ndarray
            The file's times, in Unix seconds.
        max_steps : float, optional
            Max distance from t to t_next, in typical sampling intervals, so a logging gap after a repeat
            does not push its readings far away, by default 10. The last repeat in a file uses one interval.
        max_extra_decimals : int, optional
            Max extra decimal places added to keep times distinct, by default 3.

        Returns
        -------
        tuple[np.ndarray, int, int]
            The re-timed times, the number of rows re-timed, and the number that needed extra decimal places.
        '''
        if len(time) < 2: return time, 0, 0

        # Group consecutive rows sharing a time, and find each row's rank and group size
        start = np.r_[True, time[1:] != time[:-1]]
        group_start = np.flatnonzero(start)
        group = np.cumsum(start) - 1
        rank = np.arange(len(time)) - group_start[group] # 0 for the first row of each group
        size = np.diff(np.r_[group_start, len(time)])[group]
        repeated = size > 1
        if not repeated.any(): return time, 0, 0

        # Next distinct time, capped at max_steps intervals; the last group steps one interval
        unique_time = time[group_start]
        step = np.nanmedian(np.diff(unique_time))
        next_time = np.r_[unique_time[1:], np.nan][group]
        next_time = np.fmin(np.where(np.isnan(next_time), time + step, next_time), time + max_steps * step)
        retimed = np.where(repeated, time + rank / size * (next_time - time), time)

        # Round to the logger's precision, adding a decimal place to any repeat whose rounded times collide
        origin = np.floor(np.nanmin(time)) # round small relative values to avoid float precision loss
        base = cls.time_decimals(time)
        decimals = np.full(len(time), base)
        for _ in range(max_extra_decimals + 1):
            scale = 10.0 ** decimals
            rounded = np.where(repeated, np.round((retimed - origin) * scale) / scale + origin, time)
            collide = np.flatnonzero(np.diff(rounded) <= 0) + 1
            if not len(collide): break
            bad_groups = np.unique(np.r_[group[collide], group[collide - 1]]) # either side may be the repeat
            bump = repeated & np.isin(group, bad_groups) & (decimals < base + max_extra_decimals)
            if not bump.any(): break
            decimals[bump] += 1
        return rounded, int(repeated.sum()), int((repeated & (decimals > base)).sum())

    @staticmethod
    def monotonic_mask(time: np.ndarray, last_time: float = -np.inf) -> np.ndarray:
        '''Mask of rows that are strictly later than every previous row (including previous files).

        Parameters
        ----------
        time : np.ndarray
            The file's times.
        last_time : float, optional
            The last kept time from previous files, by default -inf.

        Returns
        -------
        np.ndarray
            Boolean mask of rows to keep. NaN times are dropped.
        '''
        time = np.nan_to_num(time, nan=-np.inf) # NaN never passes the > check
        previous_max = np.maximum.accumulate(np.concatenate(([last_time], time[:-1])))
        return time > previous_max

    # -------------------------------------------------------------------------
    # Matching
    # -------------------------------------------------------------------------

    def nearest_index(self, query_times: np.ndarray) -> np.ndarray:
        '''Index of the nearest pressure reading for each query time.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds (e.g. acoustic `time_collected`).

        Returns
        -------
        np.ndarray
            The index into the pressure data for each query time.
        '''
        query_times = np.asarray(query_times, dtype=float)
        if len(self.time) == 1: return np.zeros(query_times.shape, dtype=int)
        right = np.clip(np.searchsorted(self.time, query_times), 1, len(self.time) - 1)
        left = right - 1
        # Pick the closer neighbour, ties go to the earlier reading
        return np.where(query_times - self.time[left] <= self.time[right] - query_times, left, right)

    def nearest(self, query_times: np.ndarray, max_dt: float | None = None) -> dict:
        '''Pull the nearest pressure readings for a list of query times.
        Only the span of the HDF5 pressure dataset covering the matches is read from disk.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds (e.g. acoustic `time_collected`).
        max_dt : float | None, optional
            Max allowed ``|time difference|`` in seconds. Matches beyond it get NaN pressure, by default None.

        Returns
        -------
        dict
            'index' : index into the pressure data
            'time' : matched pressure time
            'pressure' : matched pressure value (NaN if beyond max_dt)
            'dt' : matched time - query time, in seconds
        '''
        query_times = np.asarray(query_times, dtype=float)
        index = self.nearest_index(query_times)
        with self.open_h5('r') as h5:
            lo, hi = index.min(), index.max() + 1
            pressure = h5[self.group_name]['pressure'][lo:hi][index - lo]
        dt = self.time[index] - query_times
        if max_dt is not None: pressure = np.where(np.abs(dt) <= max_dt, pressure, np.nan)
        return {'index': index, 'time': self.time[index], 'pressure': pressure, 'dt': dt}

    def window_mean(self, query_times: np.ndarray, window: float, min_samples: int = 1) -> dict:
        '''Mean pressure over the window [t - window, t] before each query time.
        Use this rather than `nearest` when pressure fluctuates within one acquisition: acoustic `time_collected`
        is stamped right after the acquisition, so the window covers the acquisition itself.
        Only the span of the HDF5 pressure dataset covering the windows is read from disk.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds, any shape (e.g. acoustic `time_collected` of shape (R, X, Z)).
        window : float
            The window length in seconds, e.g. the acquisition time of one collection.
        min_samples : int, optional
            Min pressure readings in a window, fewer gives NaN, by default 1.

        Returns
        -------
        dict
            'pressure' : mean pressure in the window (NaN if fewer than min_samples, or NaN query time)
            'std' : pressure standard deviation in the window
            'n' : number of pressure readings in the window
            'dt' : time of the last reading in the window - query time, in seconds (<= 0, NaN if empty)
        '''
        query_times = np.asarray(query_times, dtype=float)
        lo = np.searchsorted(self.time, query_times - window, side='left')
        hi = np.searchsorted(self.time, query_times, side='right') # NaN queries sort to the end, so lo == hi
        n = hi - lo
        valid = n >= max(min_samples, 1)

        mean, std, dt = (np.full(query_times.shape, np.nan) for _ in range(3))
        if valid.any():
            start, stop = lo[valid].min(), hi[valid].max()
            with self.open_h5('r') as h5: pressure = h5[self.group_name]['pressure'][start:stop]
            # Window sums from cumulative sums, so every window costs O(1). Centred first to keep the variance precise
            ref = pressure.mean()
            c1 = np.concatenate(([0.0], np.cumsum(pressure - ref)))
            c2 = np.concatenate(([0.0], np.cumsum((pressure - ref)**2)))
            l, h, m = lo[valid] - start, hi[valid] - start, n[valid]
            centred = (c1[h] - c1[l]) / m
            mean[valid] = centred + ref
            std[valid] = np.sqrt(np.maximum((c2[h] - c2[l]) / m - centred**2, 0))
            dt[valid] = self.time[hi[valid] - 1] - query_times[valid]
        return {'pressure': mean, 'std': std, 'n': n, 'dt': dt}
