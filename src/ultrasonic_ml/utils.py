"""General utilities: profiling, tensor conversion, nested-dict inspection, video to GIF conversion and JSON encoding."""
import numpy as np
import time
from functools import wraps
import sys
import json

import h5py

from moviepy import VideoFileClip
from moviepy.video.fx import Resize, MultiplySpeed


# Profiling decorator
def profile(func):
    '''Decorator to measure the execution time of a function.
    
    Parameters
    ----------
    func : function
        The function to be profiled.
        
    Returns
    -------
    function
        A wrapper function that measures the execution time of the original function and prints it.
        
    Examples
    --------
    ::

        @profile
        def my_function():
            # Function implementation

        >>> my_function()
        my_function took 0.1234 seconds
    '''
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        """Call `func`, print its execution time, and return its result."""
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper

def tensor_to_numpy(tensor):
    '''Convert a PyTorch tensor to a NumPy array and move to cpu. For visualization and plotting.'''
    return tensor.detach().cpu().numpy()

def display_dict_tree(data, indent=0):
    """Display the tree structure of the pickle file with indentation for nested items.

    Parameters
    ----------
    data : dict
        The (nested) dictionary to display.
    indent : int, optional
        The current nesting level, by default 0. Each level is printed with a "--" prefix.
    """
    tab = "--" * indent
    for key, value in data.items():
        if isinstance(value, dict):
            print(f"{tab}{key}:")
            display_dict_tree(value, indent=indent+1)
        else:
            print(f"{tab}{key}")
            
def get_deep_size(obj):
    """Recursively calculates the true memory footprint of a nested object. 
    
    Parameters
    ----------
    obj : object
        The object for which to calculate the memory footprint.
        
    Returns
    -------
    int
        The total memory footprint of the object and its nested elements.
    """
    size = sys.getsizeof(obj)
    memory_footprint = size
    if isinstance(obj, dict):
        size += sum(get_deep_size(k) + get_deep_size(v) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)): #hashable
        size += sum(get_deep_size(i) for i in obj)
    return size, memory_footprint

def convert_mov_to_gif(input_path, output_path, target_fps=12, scale_factor=0.5):
    """
    Converts a .mov to a silent, fast GIF using correct MoviePy v2.0+ class names.
    
    Parameters:
    -----------
    input_path : str
        Path to the input .mov file.
    output_path : str
        Path to save the output .gif file.
    target_fps : int, optional
        Frames per second for the output GIF. Default is 12.
    scale_factor : float, optional
        Factor to scale down the resolution of the GIF. Default is 0.5 (50% of original size).
        
    Returns:
    --------
    None
    
    Examples
    --------
    ::

        >>> convert_mov_to_gif("input.mov", "./UT_scan_viewer.gif", target_fps=12, scale_factor=0.5)

    """
    print(f"Loading {input_path}...")
    
    # Strip audio directly upon loading the clip
    clip = VideoFileClip(input_path, audio=False)
    
    # 1. Speed up the video by 2x (samples every other frame)
    print("Doubling the playback speed...")
    fast_clip = clip.with_effects([MultiplySpeed(2.0)])
    
    # 2. Decrease quality/file size by downscaling resolution
    if scale_factor != 1.0:
        print(f"Rescaling video resolution by {scale_factor}x...")
        # In v2, Resize takes a scale_factor keyword argument or a new size tuple
        fast_clip = fast_clip.with_effects([Resize(new_size=scale_factor)])
        
    print(f"Writing fast, silent GIF to {output_path} at {target_fps} FPS...")
    
    # 3. Write out the GIF
    fast_clip.write_gif(output_path, fps=target_fps)  # type: ignore[attr-defined]
    
    # Close resources
    fast_clip.close()
    clip.close()
    print("Conversion complete!")

def print_h5_schema(h5, tab: str = '') -> None:
    '''Recursively print the schema of any HDF5 file or group.
    Recurses by its own (module-level) name, so it works from any script once imported.

    Parameters
    ----------
    h5 : str | os.PathLike | h5py.Group
        Path to an HDF5 file (opened read-only, header and print options applied) or an open h5py File/Group.
    tab : str, optional
        The tab spacing for the schema print, by default ''.

    Examples
    --------
    ::

        >>> print_h5_schema('scan.h5')
    '''
    if not isinstance(h5, h5py.Group): # a path: open it, print the header, then recurse into the open file
        with h5py.File(h5, 'r') as f, np.printoptions(precision=2, threshold=10, edgeitems=1):
            print(f)
            print_h5_schema(f)
        return

    for name, obj in h5.items():
        if isinstance(obj, h5py.Dataset):
            size_mb = obj.id.get_storage_size() / 2**20
            print(f"{tab}|--{obj} [{size_mb:.2f} MB]")
            for k, v in obj.attrs.items():
                print(f"{tab}|  |--'{k}': {v}" + (f"  <{v.dtype}, shape={v.shape}>" if hasattr(v, 'dtype') else ''))
        else:
            print(f"{tab}|")
            print(f"{tab}|--{obj}")
        if isinstance(obj, h5py.Group):
            print_h5_schema(obj, tab + '|  ')

class NumpyEncoder(json.JSONEncoder):
    '''A helper tool to handle numpy types when converting to JSON.'''
    def default(self, obj):
        """Convert numpy arrays to lists, otherwise defer to the default JSON encoder.

        Parameters
        ----------
        obj : Any
            The object to encode.

        Returns
        -------
        Any
            A JSON serializable version of `obj`.
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
