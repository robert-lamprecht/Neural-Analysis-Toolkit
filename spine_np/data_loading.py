from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, Any

from .Helpers.data_loader import readMeta, makeMemMapRaw, ChannelCountsNI, GainCorrectNI, Int2Volts
from .EMG_processing import find_ttl_onsets


def loadNIStream(binFullPath, start=None, end=None, chanList=[0, 1]):
    meta = readMeta(binFullPath)
    rawData = makeMemMapRaw(binFullPath, meta)

    sRate = float(meta['niSampRate'])

    totalSamples = rawData.shape[1]
    totalDuration = totalSamples / sRate

    if start is None:
        start = 0
    if end is None:
        end = totalDuration

    firstSamp = int(sRate * start)
    lastSamp = min(int(sRate * end), totalSamples - 1)

    selectData = rawData[chanList, firstSamp:lastSamp + 1]
    convData = 1e3 * GainCorrectNI(selectData, chanList, meta)

    tDat = np.arange(firstSamp, lastSamp + 1, dtype='uint64')
    return tDat, convData, sRate


def load_units_by_shank_and_depth(data_dir, type):
    """Load units sorted by shank (1-4) then by depth within each shank.

    Args:
        data_dir (Path): Path to the spike sorting output directory.
        type (str): 'good', 'mua', 'good_and_mua', or 'all'.

    Returns:
        pd.DataFrame: Filtered and sorted units.
    """
    data_dir = Path(data_dir)
    cluster_info = pd.read_csv(data_dir / 'cluster_info.tsv', sep='\t')

    if type == 'good_and_mua':
        good = cluster_info[cluster_info['group'] == 'good'].copy()
        mua = cluster_info[cluster_info['group'] == 'mua'].copy()
        return pd.concat([good, mua]).sort_values(['sh', 'depth'])
    elif type == 'good':
        return cluster_info[cluster_info['group'] == 'good'].sort_values(['sh', 'depth'])
    elif type == 'mua':
        return cluster_info[cluster_info['group'] == 'mua'].sort_values(['sh', 'depth'])
    elif type == 'all':
        return cluster_info.sort_values(['sh', 'depth'])
    else:
        raise ValueError(f"Invalid type: {type}. Must be 'good', 'mua', 'good_and_mua', or 'all'.")


def load_spikes(data_dir, type='good_and_mua'):
    """Load spike data organised by shank and depth.

    Args:
        data_dir (Path): Path to the spike sorting output directory.
        type (str): Unit type filter. Defaults to 'good_and_mua'.

    Returns:
        tuple: (shanks_data dict, units_sorted DataFrame)
    """
    data_dir = Path(data_dir)

    spike_times = np.load(data_dir / 'spike_times.npy').flatten()
    spike_clusters = np.load(data_dir / 'spike_clusters.npy').flatten()

    units_sorted = load_units_by_shank_and_depth(data_dir, type)

    shanks_data = {}
    # Iterate over the shanks actually present so single-shank recordings
    # (all units on sh=0) load as well as the 4-shank patchy probe.
    for shank in sorted(units_sorted['sh'].unique()):
        shank_units = units_sorted[units_sorted['sh'] == shank]
        shank_data = {}
        for _, unit in shank_units.iterrows():
            cluster_id = unit['cluster_id']
            unit_spikes = spike_times[spike_clusters == cluster_id]
            shank_data[cluster_id] = {
                'spike_times': unit_spikes,
                'depth': unit['depth'],
                'shank': shank,
                'n_spikes': len(unit_spikes),
            }
        shanks_data[shank] = shank_data

    return shanks_data, units_sorted


def verify_units(shanks_data: Dict[int, Dict[int, Dict[str, Any]]], units_info: pd.DataFrame):
    print("--- Loaded Unit Summary (Sorted by Shank and Depth) ---")
    for shank in sorted(units_info['sh'].unique()):
        shank_units = units_info[units_info['sh'] == shank]
        if len(shank_units) == 0:
            continue
        shank_dict = shanks_data.get(shank, {})   # tolerate shank/data mismatch
        total_spikes = sum(
            shank_dict[uid]['n_spikes']
            for uid in shank_units['cluster_id']
            if uid in shank_dict
        )
        print(f"\nShank {shank}: {len(shank_units)} units, {total_spikes:,} total spikes")
        print("-" * 30)
        for _, unit in shank_units.iterrows():
            cluster_id = unit['cluster_id']
            try:
                n_spikes = shank_dict[cluster_id]['n_spikes']
            except KeyError:
                n_spikes = 0
                print(f"  Warning: Cluster {cluster_id} on Shank {shank} missing from shanks_data.")
            print(f"  Unit {cluster_id:4d} | Depth {unit['depth']:7.1f} um | Spikes {n_spikes:8,d}")
    print("\n------------------------------------------------------")
    print(f"Verification complete. Total shanks found: {len(units_info['sh'].unique())}")



def load_spikes_with_amps(data_dir, type='all'):
    """
    Load spike data, now including amplitudes for each spike.
    """
    data_dir = Path(data_dir)
    
    # Load all spike data files at once
    spike_times = np.load(data_dir / 'spike_times.npy').flatten()
    spike_clusters = np.load(data_dir / 'spike_clusters.npy').flatten()
    spike_amplitudes = np.load(data_dir / 'amplitudes.npy').flatten() # Added this line
    
    units_sorted = load_units_by_shank_and_depth(data_dir, type)

    shanks_data = {}
    # Iterate over the shanks actually present so single-shank recordings
    # (all units on sh=0) load as well as the 4-shank patchy probe.
    for shank in sorted(units_sorted['sh'].unique()):
        shank_units = units_sorted[units_sorted['sh'] == shank]

        shank_data = {}
        for _, unit in shank_units.iterrows():
            cluster_id = unit['cluster_id']
            depth = unit['depth']
            
            # Get spikes AND amplitudes for this unit
            unit_mask = (spike_clusters == cluster_id)
            unit_spikes = spike_times[unit_mask]
            unit_amps = spike_amplitudes[unit_mask] # Added this line
            
            shank_data[cluster_id] = {
                'spike_times': unit_spikes,
                'amplitudes': unit_amps, # Added this field
                'depth': depth,
                'shank': shank,
                'n_spikes': len(unit_spikes)
            }
        
        shanks_data[shank] = shank_data
    
    return shanks_data, units_sorted


def create_df_from_loaded_data(shanks_data: Dict, sRate: float = 30000.0) -> pd.DataFrame:
    """Convert the shanks_data dictionary into a flat DataFrame for plotting and analysis.

    Args:
        shanks_data: Nested dict returned by load_spikes_with_amps.
        sRate: Sampling rate in Hz. Defaults to 30000.0.

    Returns:
        DataFrame with columns: time_sample, time_sec, amplitude, depth_um, cluster_id, shank.
    """
    all_spikes_list = []
    for shank_id, units_in_shank in shanks_data.items():
        for cluster_id, unit_data in units_in_shank.items():
            unit_df = pd.DataFrame({
                'time_sample': unit_data['spike_times'],
                'amplitude':   unit_data['amplitudes'],
                'depth_um':    unit_data['depth'],
                'cluster_id':  cluster_id,
                'shank':       shank_id,
            })
            all_spikes_list.append(unit_df)

    if not all_spikes_list:
        return pd.DataFrame()

    final_df = pd.concat(all_spikes_list, ignore_index=True)
    final_df['time_sec'] = final_df['time_sample'] / sRate
    return final_df


def load_ni_ttl_onsets(
    parent_dir,
    recording_name,
    boundaries,
    threshold=2500.0,
    ni_channel=1,
    ap_srate=30000.0,
):
    """Detect TTL stimulus onsets from the NI analog stream.

    Finds the ``.nidq.bin`` file under *parent_dir*, loads the requested
    analog channel via :func:`loadNIStream` (which returns **mV**), detects
    rising edges using :func:`~spine_np.EMG_processing.find_ttl_onsets`,
    and returns onset times as AP sample indices in the Kilosort timeline.

    Parameters
    ----------
    parent_dir : str or Path
        Folder containing the gate subdirectory with the ``.nidq.bin``.
    recording_name : str
        Base recording name, e.g. ``'MCER_009'``.
    boundaries : dict
        Output of :func:`~spine_np.conditions.parse_gate_boundaries`.
    threshold : float
        Rising-edge threshold in **mV**.  Default ``2500.0``.
    ni_channel : int
        Channel index for :func:`loadNIStream`.  Default ``1`` (XA1).
    ap_srate : float
        AP stream sampling rate (Hz).  Default ``30000.0``.

    Returns
    -------
    np.ndarray
        Stim onset times as AP sample indices (int64).
    """
    parent_dir = Path(parent_dir)

    bin_files = sorted(parent_dir.glob('*_g*/*.nidq.bin'))
    if not bin_files:
        raise FileNotFoundError(f"No .nidq.bin found under {parent_dir}")
    if len(bin_files) > 1:
        print(f"Warning: found {len(bin_files)} .nidq.bin files, using {bin_files[0].name}")
    bin_path = bin_files[0]

    _, convData, ni_rate = loadNIStream(bin_path, chanList=[ni_channel])
    sig = convData[0]   # mV

    onset_times_s    = find_ttl_onsets(sig, ni_rate, threshold=threshold)
    onset_samples_ni = (onset_times_s * ni_rate).astype(np.int64)

    # Map into AP timeline (NI file starts at same time as AP gate 0)
    gate_start_ap = boundaries[0]['start_sec'] * ap_srate
    onsets_ap = (onset_samples_ni * (ap_srate / ni_rate) + gate_start_ap).astype(np.int64)

    print(f"Detected {len(onsets_ap)} TTL onsets in {bin_path.name}")
    return onsets_ap

