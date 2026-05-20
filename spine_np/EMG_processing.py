import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import filtfilt, butter, iirnotch


def find_ttl_onsets(sync_channel_data: np.ndarray, sampling_rate: float, threshold: float = 2.5) -> np.ndarray:
    """Detect rising-edge TTL onsets by threshold crossing.

    Args:
        sync_channel_data: 1-D or 2-D array (uses column 1 if 2-D).
        sampling_rate: Sampling rate in Hz.
        threshold: Voltage threshold for rising-edge detection.

    Returns:
        Array of onset times in seconds.
    """
    sync_data = sync_channel_data[:, 1] if sync_channel_data.ndim > 1 else sync_channel_data
    crossings = (sync_data[1:] >= threshold) & (sync_data[:-1] < threshold)
    onset_indices = np.where(crossings)[0] + 1
    return onset_indices / sampling_rate


def get_or_calculate_event_stamps(
    convData: np.ndarray,
    sRate: float,
    bin_file_path: Path,
    threshold: float = 2.5,
) -> pd.DataFrame:
    """Load TTL event stamps from cache or calculate and save them.

    The cache file (event_stamps.csv) is stored alongside the .bin file.

    Args:
        convData: Converted data array (channels x samples).
        sRate: Sampling rate in Hz.
        bin_file_path: Path to the original .nidq.bin file.
        threshold: Voltage threshold for TTL detection.

    Returns:
        DataFrame with column 'TTL_Onset_Time_s'.
    """
    event_file_path = bin_file_path.parent / 'event_stamps.csv'

    if event_file_path.exists():
        print(f"Loading pre-calculated event stamps from: {event_file_path.name}")
        try:
            return pd.read_csv(event_file_path)
        except Exception as e:
            print(f"Error loading CSV, re-calculating: {e}")

    print("Event stamps file not found. Calculating TTL onsets...")
    sync_channel_data = convData[1, :]  # Channel 2 (index 1) carries the SYNC wave
    onset_times_s = find_ttl_onsets(sync_channel_data, sRate, threshold)

    event_stamps_df = pd.DataFrame({
        'TTL_Onset_Time_s': onset_times_s,
        'Source_File': bin_file_path.name,
        'Sampling_Rate_Hz': sRate,
    })

    try:
        event_stamps_df.to_csv(event_file_path, index=False)
        print(f"Saved {len(onset_times_s)} event stamps to {event_file_path.name}")
    except Exception as e:
        print(f"Warning: Could not save event stamps file. Error: {e}")

    return event_stamps_df


def high_pass_filter(data: np.ndarray, fs: float, cutoff_freq: float, order: int = 4) -> np.ndarray:
    nyquist = 0.5 * fs
    b, a = butter(order, cutoff_freq / nyquist, btype='highpass', analog=False)
    return filtfilt(b, a, data)


def low_pass_filter(data: np.ndarray, fs: float, cutoff_freq: float, order: int = 4) -> np.ndarray:
    nyquist = 0.5 * fs
    b, a = butter(order, cutoff_freq / nyquist, btype='lowpass', analog=False)
    return filtfilt(b, a, data)


def band_pass_filter(data: np.ndarray, fs: float, lowcut: float, highcut: float, order: int = 4) -> np.ndarray:
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    return filtfilt(b, a, data)


def notch_filter(data: np.ndarray, fs: float, cutoff_freq: float, bandwidth: float) -> np.ndarray:
    Q = cutoff_freq / bandwidth
    b, a = iirnotch(cutoff_freq, Q, fs)
    return filtfilt(b, a, data)
