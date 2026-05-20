# SpineNpAnalysis

Analysis of spinal cord electrophysiology data (EMG and Neuropixels).

## Setup

```bash
conda env create -f environment.yml
conda activate spine_np_env
```

## Structure

```
src/
  data_loading.py      # NI stream loading, spike sorting I/O
  EMG_processing.py    # TTL detection, EMG filtering
  Helpers/
    data_loader.py     # SpikeGLX meta/binary file utilities
    GLX_utils.py       # Plotting and filtering helpers for GLX data
notebooks/             # Analysis notebooks
```
