# -*- coding: utf-8 -*-
"""
SpikeGLX utility functions for reading meta and binary files.

Helper functions for reading and manipulating SpikeGLX meta and binary files.
The most important entry point is readMeta() in data_loader.py.
"""
from scipy import signal
import numpy as np
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from scipy.signal import filtfilt, butter, iirnotch
from joblib import Parallel, delayed
import json
import os
from datetime import datetime
import tqdm

from .data_loader import readMeta, SampRate, makeMemMapRaw, GainCorrectNI


def plot_psd_subplot(rawData, chanList, fs, y_lim=None):
    """Plot power spectral density in a square subplot grid for every 10th channel."""
    selected = [c for c in chanList if c % 10 == 0]
    grid_size = int(np.ceil(np.sqrt(len(selected))))

    fig = make_subplots(
        rows=grid_size,
        cols=grid_size,
        subplot_titles=[f"Channel {c}" for c in selected],
    )

    print(rawData.shape)
    for plot_idx, chan in enumerate(selected):
        print(chan)
        f, Pxx = signal.welch(rawData[chan, :], fs=fs, nfft=10000, nperseg=10000, noverlap=1000)
        row = plot_idx // grid_size + 1
        col = plot_idx % grid_size + 1
        fig.add_trace(go.Scatter(x=f, y=Pxx, mode='lines', name=f"Channel {chan}"), row=row, col=col)

    fig.update_layout(height=800, width=800, title_text="Power Spectral Density", showlegend=False)
    fig.update_xaxes(type="log", title_text="Frequency (Hz)")
    fig.update_yaxes(type="log", title_text="Power")
    fig.show()


def high_pass_filter(data, fs, cutoff_freq, order=4):
    nyquist = 0.5 * fs
    b, a = butter(order, cutoff_freq / nyquist, btype='highpass', analog=False)
    return filtfilt(b, a, data)


def low_pass_filter(data, fs, cutoff_freq, order=4):
    nyquist = 0.5 * fs
    b, a = butter(order, cutoff_freq / nyquist, btype='lowpass', analog=False)
    return filtfilt(b, a, data)


def band_pass_filter(data, fs, lowcut, highcut, order=4):
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    return filtfilt(b, a, data)


def notch_filter(data, fs, cutoff_freq, bandwidth):
    Q = cutoff_freq / bandwidth
    b, a = iirnotch(cutoff_freq, Q, fs)
    return filtfilt(b, a, data)
