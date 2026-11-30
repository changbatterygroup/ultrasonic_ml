import math
from collections import OrderedDict

import h5py
import numpy as np

import param
import panel as pn
import holoviews as hv
from holoviews import streams

from bokeh.models import CustomJSTickFormatter


# Image transforms for complex datasets, selectable from the 'component' dropdown
COMPONENTS = {'abs': np.abs, 'angle': np.angle, 'real': np.real}

# Display order for datasets in the dropdown; anything else found in the group is appended
DATASET_ORDER = ['waveforms', 'hilbert', 'x_corr', 'fft_data', 'cwt', 'tof', 'amplitude']


class LRUCache:
    '''Least-recently-used cache for numpy arrays, bounded by total bytes rather than entry count.

    Byte bounding lets one cache hold many small 1D traces or a few large CWT blocks without tuning per dataset.
    '''

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._data = OrderedDict()
        self.nbytes = 0

    def get(self, key, loader):
        '''Return the cached value for key, calling loader() and storing the result on a miss.'''
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]

        value = np.asarray(loader())
        self._data[key] = value
        self.nbytes += value.nbytes
        while self.nbytes > self.max_bytes and len(self._data) > 1: # always keep the newest entry
            _, old = self._data.popitem(last=False)
            self.nbytes -= old.nbytes
        return value

    def clear(self):
        self._data.clear()
        self.nbytes = 0


class AcousticViewer(param.Parameterized):
    '''Base viewer: owns the read-only HDF5 handle, the physical axes of every dataset in from_group,
    and the byte-bounded caches used by subclasses to fetch traces and slices.

    Every dataset in from_group is assumed to be shaped (n_waveforms, n_x, n_z, ...).
    '''
    dataset = param.Selector(default=None, objects=[])

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, db, from_group='preprocessed_data', crop=None,
                 trace_cache_mb=512, slice_cache_mb=256, **params):
        '''
        Parameters
        ----------
        db : AcousticDatabase
            Database whose h5 file is viewed.
        from_group : str
            HDF5 group whose datasets are offered in the dropdown.
        crop : list[int], optional
            [start, stop] sample indices kept on frequency axes (fft_data).
        trace_cache_mb, slice_cache_mb : int
            Memory budgets for cached per-position traces and per-sample spatial slices.
        '''
        super().__init__(**params)
        self.db = db
        self.from_group = from_group
        self.crop = crop
        self.labels = list(db.parameters['waveform_labels'])
        self.palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        self.h5 = None
        self._is_open = False
        self._traces = LRUCache(trace_cache_mb * 2**20) # key: (name, x, z)  -> all channels at one position
        self._slices = LRUCache(slice_cache_mb * 2**20) # key: (name, *idx) -> all channels at one sample
        self._maps = {}                                 # name -> fully loaded 3D map (tof, amplitude)
        self.open()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # -------------------------------------------------------------------------
    # Database management
    # -------------------------------------------------------------------------

    def open(self):
        if self._is_open: return

        self.h5 = h5py.File(self.db.h5_name, 'r')
        self._open_datasets()
        self._is_open = True

    def close(self):
        if not self._is_open: return
        self._close_datasets()
        self.clear_cache()
        if self.h5 is not None: self.h5.close()
        self.h5 = None
        self._is_open = False
        print("AcousticViewer closed and cache cleared.")

    def clear_cache(self):
        self._traces.clear()
        self._slices.clear()
        self._maps.clear()

    def _open_datasets(self):
        '''Collect every (n_waveforms, n_x, n_z, ...) dataset in from_group along with its sample axes.'''
        group = self.h5[self.from_group]
        self.shape = self._find_scan_shape(group)
        self.x_axis, self.z_axis = self._spatial_axes()

        group_time = next((d.attrs['time_array'] for d in group.values()
                           if isinstance(d, h5py.Dataset) and 'time_array' in d.attrs), None)
        self.info = {}
        for name, dset in group.items():
            if not isinstance(dset, h5py.Dataset) or dset.shape[:3] != self.shape: continue
            self.info[name] = self._describe(name, dset, group_time)

        names = [n for n in DATASET_ORDER if n in self.info] + sorted(n for n in self.info if n not in DATASET_ORDER)
        if not names: raise ValueError(f"No (waveform, x, z, ...) datasets found in '{self.from_group}'")
        self.param.dataset.objects = names
        self.dataset = names[0]

    def _close_datasets(self):
        for info in self.info.values(): info['dset'] = None

    @staticmethod
    def _find_scan_shape(group) -> tuple:
        '''Return the leading (n_waveforms, n_x, n_z) dimensions, taken from the highest-rank dataset in the group.'''
        dsets = [d for d in group.values() if isinstance(d, h5py.Dataset) and d.ndim >= 3]
        if not dsets: raise ValueError(f"Group '{group.name}' has no scan datasets")
        return max(dsets, key=lambda d: d.ndim).shape[:3]

    def _spatial_axes(self) -> tuple:
        '''Physical X and Z coordinates (mm) for each grid index.

        Uses the unique values of indexed_parameters/X and Z, so it does not depend on how those arrays were reshaped.
        Direction comes from collection_index 0, which is always grid index (0, 0).
        Falls back to integer indices if the parameters are missing or do not match the grid.
        '''
        nx, nz = self.shape[1:3]
        try:
            ip = self.h5['indexed_parameters']
            X, Z, C = ip['X'][()], ip['Z'][()], ip['collection_index'][()]
            origin = np.argmin(C)
            axes = []
            for values, n in ((X, nx), (Z, nz)):
                axis = np.unique(values).astype(float)
                if len(axis) != n: raise ValueError
                if n > 1 and values.flat[origin] == axis[-1]: axis = axis[::-1]
                axes.append(axis)
            return tuple(axes)
        except (KeyError, ValueError):
            return np.arange(nx, dtype=float), np.arange(nz, dtype=float)

    def _describe(self, name, dset, group_time) -> dict:
        '''Build the metadata dict for one dataset: kind, sample axis (display units), crop slice, CWT frequencies.'''
        kind = {3: 'map', 4: 'trace', 5: 'cwt'}.get(dset.ndim)
        info = dict(dset=dset, kind=kind, complex=np.iscomplexobj(np.empty(0, dset.dtype)),
                    axis=None, axis_label=None, sl=slice(None))
        if kind in (None, 'map'): return info

        n = dset.shape[-1]
        attrs = dset.attrs
        if 'freq_array' in attrs:
            c0, c1 = self.crop if self.crop is not None else (0, n)
            c1 = min(c1, n)
            info.update(axis=attrs['freq_array'][c0:c1] / 1e6, axis_label='Frequency (MHz)', sl=slice(c0, c1),
                        freq_hz=attrs['freq_array'][c0:c1])
        elif 'lags' in attrs:
            dt = np.diff(attrs['time_array'][:2])[0] if 'time_array' in attrs else 1.0
            info.update(axis=attrs['lags'] * dt / 1e3, axis_label='Time lag (us)')
        elif 'time_array' in attrs:
            info.update(axis=attrs['time_array'] / 1e3, axis_label='Time (us)')
        elif group_time is not None and len(group_time) == n:
            info.update(axis=group_time / 1e3, axis_label='Time (us)')
        else:
            info.update(axis=np.arange(n, dtype=float), axis_label='Sample')

        if kind == 'cwt':
            freqs = attrs['freqs_of_interest'] if 'freqs_of_interest' in attrs else np.arange(dset.shape[3])
            info['cwt_freqs'] = np.asarray(freqs) / 1e6

        stop = info['sl'].stop if info['sl'].stop is not None else n
        if len(info['axis']) != stop - (info['sl'].start or 0): # attribute does not match the data length
            info.update(axis=np.arange(n, dtype=float), axis_label='Sample', sl=slice(None))
        return info

    # -------------------------------------------------------------------------
    # Data Fetchers (all cached; every read returns all channels at once)
    # -------------------------------------------------------------------------

    def get_trace(self, name: str, x: int, z: int) -> np.ndarray:
        '''(n_waveforms, n_samples) trace at grid (x, z); for CWT (n_waveforms, n_scales, n_samples).'''
        info = self.info[name]
        x, z = int(x), int(z)
        if info['kind'] == 'cwt': return self._traces.get((name, x, z), lambda: info['dset'][:, x, z, :, info['sl']])
        return self._traces.get((name, x, z), lambda: info['dset'][:, x, z, info['sl']])

    def get_spatial_slice(self, name: str, s: int = 0, k: int = 0) -> np.ndarray:
        '''(n_waveforms, n_x, n_z) image at sample s (and CWT scale k); whole map for 3D datasets.'''
        info = self.info[name]
        if info['kind'] == 'map':
            if name not in self._maps: self._maps[name] = info['dset'][()]
            return self._maps[name]

        s = (info['sl'].start or 0) + int(s) # crop-relative index -> dataset index
        if info['kind'] == 'cwt': return self._slices.get((name, int(k), s), lambda: info['dset'][:, :, :, int(k), s])
        return self._slices.get((name, s), lambda: info['dset'][:, :, :, s])

    # -------------------------------------------------------------------------
    # Coordinate helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def nearest(axis: np.ndarray, value: float) -> int:
        '''Index of the axis entry closest to value (axis may be descending).'''
        return int(np.argmin(np.abs(np.asarray(axis) - value)))

    @staticmethod
    def _bounds(axis: np.ndarray) -> tuple:
        '''(min, max) edges of pixels centred on a regularly spaced axis.'''
        step = abs(axis[1] - axis[0]) if len(axis) > 1 else 1.0
        return axis.min() - step / 2, axis.max() + step / 2

    def _orient(self, grid: np.ndarray) -> np.ndarray:
        '''Turn an (n_x, n_z) grid into an hv.Image array: rows = z from top (max) to bottom, columns = x ascending.'''
        img = grid.T
        if len(self.z_axis) > 1 and self.z_axis[0] < self.z_axis[-1]: img = img[::-1]
        if len(self.x_axis) > 1 and self.x_axis[0] > self.x_axis[-1]: img = img[:, ::-1]
        return img

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def create_dashboard(self): raise NotImplementedError

    @classmethod
    def launch(cls, port=5006, show=None, websocket_origin='*', **kwargs):
        '''Serve the dashboard on a Bokeh server until Enter is pressed.

        Clicks are handled in Python, so the browser must hold a live websocket to this server. On a remote
        machine (SSH / VS Code Remote), forward `port` to your computer (VS Code: Ports tab -> Forward a Port)
        and open http://localhost:<port> locally.

        Parameters
        ----------
        port : int
            Fixed port to serve on (0 = random). A fixed port is easier to forward.
        show : bool, optional
            Open a browser on this machine. Defaults to True only when a display is available.
        websocket_origin : str | list[str]
            Allowed browser origins. '*' accepts a forwarded port whose local number differs from `port`.
        kwargs
            Passed to the viewer constructor.
        '''
        import os
        if show is None: show = bool(os.environ.get('DISPLAY')) and not os.environ.get('SSH_CONNECTION')
        with cls(**kwargs) as visualizer:
            server = pn.serve( visualizer.create_dashboard(), port=port, address='localhost', show=show,
                               websocket_origin=websocket_origin, threaded=True, verbose=False )
            print(f"Viewer running at http://localhost:{port}  (remote: forward port {port}, then open that URL locally)")
            try: input("Use the viewer, then press Enter here to close it...")
            finally: server.stop()


class AcousticScanViewer(AcousticViewer):
    '''Interactive scan viewer for any dataset in from_group.

    Layout per dataset kind:
        trace (waveforms, hilbert, x_corr, fft_data): spatial images (one per channel) on top, line plots below
        map   (tof, amplitude):                        spatial images only
        cwt:                                           spatial images in the left column, scalograms in the right

    Click an image to choose (x, z); click a line plot or scalogram to choose the sample (and CWT scale).
    Built layouts are cached per dataset, so switching back in the dropdown is instant.
    '''
    component = param.Selector(default='abs', objects=list(COMPONENTS))
    x_idx = param.Integer(default=0)
    z_idx = param.Integer(default=0)
    s_idx = param.Integer(default=0) # index into the current dataset's sample axis (after crop)
    k_idx = param.Integer(default=0) # CWT scale index

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, db, from_group='preprocessed_data', aspect_ratio=10, crop=None, max_scalogram_cols=2000, **params):
        '''
        Parameters
        ----------
        aspect_ratio : int
            Pixels per grid point for the spatial images; line plots use the same width.
        max_scalogram_cols : int
            Scalograms are max-pooled along time to at most this many columns before display.
        '''
        super().__init__(db, from_group=from_group, crop=crop, **params)
        self.aspect_ratio = aspect_ratio
        self.max_scalogram_cols = max_scalogram_cols
        self.width = self.shape[1] * aspect_ratio            # data-area (frame) size shared by every plot, so images and
        # line plots line up; colorbars and legends are drawn outside the frame
        self.height = max(self.shape[2] * aspect_ratio, 200)

        self._views = {}   # dataset name -> built panel layout
        self._taps = []    # keep stream references alive
        self.x_idx, self.z_idx = self.shape[1] // 2, self.shape[2] // 2
        self.s_idx = self._n_samples() // 2
        self.param.watch(self._on_dataset, 'dataset')

    def _on_dataset(self, event):
        '''Keep the sample/scale indices in range for the newly selected dataset.'''
        self.s_idx = min(self.s_idx, max(self._n_samples() - 1, 0))
        if self.info[self.dataset]['kind'] == 'cwt':
            self.k_idx = min(self.k_idx, len(self.info[self.dataset]['cwt_freqs']) - 1)

    def _n_samples(self, name=None) -> int:
        axis = self.info[name or self.dataset]['axis']
        return 0 if axis is None else len(axis)

    def clear_cache(self):
        super().clear_cache()
        if hasattr(self, '_views'): self._views.clear()
        if hasattr(self, '_taps'): self._taps.clear()

    # -------------------------------------------------------------------------
    # Click handlers (physical coordinates -> indices)
    # -------------------------------------------------------------------------

    def _tap(self, handler):
        '''Tap stream that calls handler(x, y) on click. Pass it in a DynamicMap's `streams` list (not `source=`);
        a source-linked Tap on an overlay of DynamicMaps never gets attached to the Bokeh plot.'''
        tap = streams.Tap(x=None, y=None)
        tap.add_subscriber(handler)
        self._taps.append(tap)
        return tap

    def _set_xz(self, x, y):
        if x is None or y is None: return
        self.param.update(x_idx=self.nearest(self.x_axis, x), z_idx=self.nearest(self.z_axis, y))

    def _setter_s(self, name):
        axis = self.info[name]['axis']
        def set_s(x, y):
            if x is not None: self.s_idx = self.nearest(axis, x)
        return set_s

    def _setter_sk(self, name):
        axis, n_k = self.info[name]['axis'], len(self.info[name]['cwt_freqs'])
        def set_sk(x, y):
            if x is None or y is None: return
            self.param.update(s_idx=self.nearest(axis, x), k_idx=int(np.clip(round(y), 0, n_k - 1)))
        return set_sk

    # -------------------------------------------------------------------------
    # 2D Spatial Images
    # -------------------------------------------------------------------------

    def _crosshair(self, on_tap):
        '''Dashed crosshair at the selected (x, z); separate DynamicMap so moving it never re-renders the image.
        Also carries the plot's Tap stream, so a click only re-renders this cheap layer.'''
        def render(x_idx, z_idx, x=None, y=None):
            x, z = self.x_axis[x_idx], self.z_axis[z_idx]
            style = dict(color='white', line_dash='dashed', line_width=1.5)
            return hv.VLine(x).opts(**style) * hv.HLine(z).opts(**style)
        return hv.DynamicMap(render, streams=[streams.Params(self, ['x_idx', 'z_idx']), self._tap(on_tap)])

    def build_spatial_image(self, name: str, w: int):
        '''Spatial image of channel w for dataset name, with crosshair; click to select (x, z).'''
        info = self.info[name]
        x0, x1 = self._bounds(self.x_axis)
        z0, z1 = self._bounds(self.z_axis)
        kdims = [hv.Dimension('x', label='X (mm)'), hv.Dimension('z', label='Z (mm)')]

        def render(s_idx=0, k_idx=0, component='abs'):
            if info['axis'] is not None: s_idx = min(s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
            grid = self.get_spatial_slice(name, s_idx, k_idx)[w]
            if info['complex']: grid = COMPONENTS[component](grid)
            title = f"{self.labels[w]} {name}"
            if info['kind'] == 'cwt': title += f" | {info['cwt_freqs'][k_idx]:.2f} MHz"
            if info['kind'] != 'map': title += f" | {info['axis_label']} = {info['axis'][s_idx]:.3f}"
            return hv.Image(self._orient(grid), bounds=(x0, z0, x1, z1), kdims=kdims, vdims=[name]).opts(
                title=title, cmap='twilight' if info['complex'] and component == 'angle' else 'Viridis',
                colorbar=True, frame_width=self.width, frame_height=self.height, tools=['tap', 'hover'], framewise=True,
            )

        watched = {'trace': ['s_idx'], 'cwt': ['s_idx', 'k_idx'], 'map': []}[info['kind']]
        if info['complex']: watched = watched + ['component']
        image = hv.DynamicMap(render, streams=[streams.Params(self, watched)] if watched else []) # lazy: styled only once a backend is loaded
        plot = image * self._crosshair(self._set_xz)
        return plot

    # -------------------------------------------------------------------------
    # 1D Line Plots
    # -------------------------------------------------------------------------

    def _line_specs(self, name: str) -> list:
        '''Line plots drawn below the images for a trace dataset.

        Each spec: ylabel, curves = [(suffix, transform, line_dash)], robust (percentile y-limits).
        '''
        info = self.info[name]
        if 'freq_hz' in info:
            freq = info['freq_hz']
            return [dict(ylabel='Magnitude (a.u.)', curves=[('', np.abs, 'solid')]),
                    dict(ylabel='Phase (rad)', curves=[('', np.angle, 'solid')]),
                    dict(ylabel='Group delay (us)', robust=True,
                         curves=[('', lambda a: 1e6 * self.db._group_delay(np.angle(a), freq), 'solid')])]
        if info['complex']:
            return [dict(ylabel='Amplitude', curves=[(' real', np.real, 'solid'), (' |h|', np.abs, 'dashed')]),
                    dict(ylabel='Inst. phase (rad)', curves=[('', np.angle, 'solid')])]
        return [dict(ylabel='Amplitude', curves=[('', np.asarray, 'solid')])]

    def build_line_plot(self, name: str, spec: dict):
        '''All channels overlaid at the selected (x, z), with a marker at the selected sample; click to select it.'''
        info = self.info[name]
        axis = info['axis']
        kdim = hv.Dimension('sample', label=info['axis_label'])
        vdim = hv.Dimension(spec['ylabel'].split(' (')[0].replace(' ', '_').replace('.', ''), label=spec['ylabel'])

        def render(x_idx, z_idx):
            traces = self.get_trace(name, x_idx, z_idx)
            ys = [[fn(trace) for _, fn, _ in spec['curves']] for trace in traces]
            vd = vdim
            if spec.get('robust'): # per-frame y range; a Dimension range survives overlaying, unlike an ylim opt
                vd = vdim.clone(range=self._robust_ylim(np.concatenate([y[np.isfinite(y)] for row in ys for y in row])))
            curves = []
            for w, trace in enumerate(traces):
                color = self.palette[w % len(self.palette)]
                for (suffix, _, dash), y in zip(spec['curves'], ys[w]):
                    curves.append(hv.Curve((axis, y), kdims=[kdim], vdims=[vd], label=f"{self.labels[w]}{suffix}")
                                  .opts(color=color, line_dash=dash, alpha=0.8, framewise=True))
            return hv.Overlay(curves)

        curves = hv.DynamicMap(render, streams=[streams.Params(self, ['x_idx', 'z_idx'])])
        marker = hv.DynamicMap(lambda s_idx, x=None, y=None: hv.VLine(axis[min(s_idx, len(axis) - 1)]).opts(color='red', line_width=2),
                               streams=[streams.Params(self, ['s_idx']), self._tap(self._setter_s(name))])
        # plot-level options must go on the combined overlay; options on the inner Overlay are dropped when combining
        return (curves * marker).opts(title=f"{name}: {spec['ylabel']} at the selected (X, Z)", legend_position='right',
                                      frame_width=self.width, frame_height=self.height, framewise=True)

    @staticmethod
    def _robust_ylim(values: np.ndarray):
        '''1-99 percentile limits so a few outliers (e.g. group delay spikes) do not flatten the plot.'''
        if not values.size: return (None, None)
        lo, hi = np.nanpercentile(values, [1, 99])
        pad = max((hi - lo) * 0.05, 1e-12)
        return (lo - pad, hi + pad)

    # -------------------------------------------------------------------------
    # CWT Scalograms
    # -------------------------------------------------------------------------

    def _pooled_scalogram(self, name: str, x: int, z: int):
        '''|CWT| at (x, z), max-pooled along time for display. Cached instead of the raw complex block (~100x smaller).'''
        n = self._n_samples(name)
        block = max(1, math.ceil(n / self.max_scalogram_cols))
        starts = np.arange(0, n, block)
        pooled = self._traces.get((name, 'pooled', int(x), int(z)),
                                  lambda: np.maximum.reduceat(np.abs(self.get_trace_uncached(name, x, z)), starts, axis=-1))
        return pooled, block

    def get_trace_uncached(self, name, x, z):
        '''Raw read that bypasses the cache, for large blocks only needed once (CWT before pooling).'''
        info = self.info[name]
        return info['dset'][:, int(x), int(z), :, info['sl']]

    def build_scalogram(self, name: str, w: int):
        '''|CWT| of channel w at the selected (x, z): time on X, frequency on Y. Click to select (time, scale).'''
        info = self.info[name]
        axis, freqs = info['axis'], info['cwt_freqs']
        dt = axis[1] - axis[0] if len(axis) > 1 else 1.0
        freq_formatter = CustomJSTickFormatter(
            args={'freqs': [float(f) for f in freqs]},
            code="""
                const i = Math.round(tick);
                return i >= 0 && i < freqs.length ? `${freqs[i].toFixed(2)}` : "";
                """ )
        kdims = [hv.Dimension('t', label=info['axis_label']), hv.Dimension('scale', label='Frequency (MHz)')]

        def render(x_idx, z_idx):
            pooled, block = self._pooled_scalogram(name, x_idx, z_idx)
            img = pooled[w][::-1] # rows top -> bottom = last scale index -> first
            t0 = axis[0] - dt / 2
            return hv.Image(img, bounds=(t0, -0.5, t0 + img.shape[1] * block * dt, len(freqs) - 0.5),
                            kdims=kdims, vdims=['|cwt|']).opts(
                title=f"{self.labels[w]} scalogram at (X, Z) = ({self.x_axis[x_idx]:g}, {self.z_axis[z_idx]:g}) mm",
                cmap='Viridis', colorbar=True, frame_width=self.width, frame_height=self.height, yformatter=freq_formatter,
                tools=['tap', 'hover'], framewise=True,
            )

        def cursor(s_idx, k_idx, x=None, y=None):
            style = dict(color='white', line_dash='dashed', line_width=1.5)
            return hv.VLine(axis[min(s_idx, len(axis) - 1)]).opts(**style) * hv.HLine(k_idx).opts(**style)

        image = hv.DynamicMap(render, streams=[streams.Params(self, ['x_idx', 'z_idx'])])
        plot = image * hv.DynamicMap(cursor, streams=[streams.Params(self, ['s_idx', 'k_idx']), self._tap(self._setter_sk(name))])
        return plot

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def build_view(self, name: str):
        '''Assemble the layout for one dataset: images on top / lines below, images only for 2D maps, or images left / scalograms right for CWT.'''
        kind = self.info[name]['kind']
        images = pn.Column(*[self.build_spatial_image(name, w) for w in range(self.shape[0])])
        if kind == 'cwt':
            return pn.Row(images, pn.Column(*[self.build_scalogram(name, w) for w in range(self.shape[0])]))
        if kind == 'map':
            return images  # 2D maps: images only
        return pn.Column(images, pn.Column(*[self.build_line_plot(name, spec) for spec in self._line_specs(name)]))

    @param.depends('dataset')
    def view(self):
        '''Current dataset's layout; built on first selection and reused afterwards.'''
        if self.dataset not in self._views: self._views[self.dataset] = self.build_view(self.dataset)
        return self._views[self.dataset]

    @param.depends('dataset', 'x_idx', 'z_idx', 's_idx', 'k_idx')
    def readout(self):
        info = self.info[self.dataset]
        text = f"**X, Z** = {self.x_axis[self.x_idx]:g}, {self.z_axis[self.z_idx]:g} mm"
        if info['axis'] is not None: text += f" &nbsp;|&nbsp; **{info['axis_label']}** = {info['axis'][self.s_idx]:.3f}"
        if info['kind'] == 'cwt': text += f" &nbsp;|&nbsp; **CWT freq** = {info['cwt_freqs'][self.k_idx]:.2f} MHz"
        return pn.pane.Markdown(text)

    def create_dashboard(self):
        """Assembles dynamically computed items into an integrated control dashboard."""
        dataset_widget = pn.widgets.Select.from_param(self.param.dataset, name='Dataset')
        component_widget = pn.widgets.Select.from_param(self.param.component, name='Image component')
        component_widget.visible = self.info[self.dataset]['complex']
        self.param.watch(lambda e: setattr(component_widget, 'visible', self.info[e.new]['complex']), 'dataset')

        return pn.Column(
            pn.pane.Markdown(f"## 📊 Scanned waveform visualization: `{self.from_group}` ({self.shape[0]} channels)"),
            pn.pane.Markdown("*Click an image to move the crosshair. Click a line plot or scalogram to select the sample.*"),
            pn.Row(dataset_widget, component_widget),
            self.readout,
            self.view,
        )
