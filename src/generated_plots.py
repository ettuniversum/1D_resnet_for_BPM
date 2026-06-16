import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import os

def bandpass_filter(data, lowcut=0.5, highcut=4.0, fs=100, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data)

def main():
    raw_file = os.path.join("data", "raw", "gamer1-ppg-2000-01-01.csv")
    output_dir = os.path.join("data", "plots")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"Raw data file not found at {raw_file}")

    print("Reading raw PPG data...")
    # Read first 10 seconds of raw signal (1000 samples at 100 Hz)
    df = pd.read_csv(raw_file, nrows=1000)
    raw_signal = df["Red_Signal"].ffill().bfill().values
    time_seconds = np.arange(len(raw_signal)) / 100.0

    # 1. Plot Raw PPG Signal
    plt.figure(figsize=(10, 4))
    plt.plot(time_seconds, raw_signal, color="#E05B5B", linewidth=1.5, label="Raw Red Light PPG")
    plt.title("Raw PPG Signal (10 seconds, 100 Hz)", fontsize=12, fontweight='bold')
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("ADC Value", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    raw_plot_path = os.path.join(output_dir, "plot_1_raw_ppg.png")
    plt.savefig(raw_plot_path, dpi=150)
    plt.close()
    print(f"Saved raw plot to {raw_plot_path}")

    # 2. Plot Filtered PPG Signal with Peaks
    filtered_signal = bandpass_filter(raw_signal, fs=100)
    peaks, _ = find_peaks(filtered_signal, distance=25, prominence=np.std(filtered_signal)*0.2)
    diffs = np.diff(peaks)
    mean_ibi = np.mean(diffs) / 100.0
    bpm = 60.0 / mean_ibi

    plt.figure(figsize=(10, 4))
    plt.plot(time_seconds, filtered_signal, color="#1F77B4", linewidth=1.5, label="Bandpass Filtered (0.5 - 4.0 Hz)")
    plt.scatter(time_seconds[peaks], filtered_signal[peaks], color="#D62728", s=50, zorder=5, label=f"Detected Beats (BPM: {bpm:.1f})")
    plt.title("Filtered PPG Signal with Detected Peaks & Estimated BPM", fontsize=12, fontweight='bold')
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Filtered Amplitude", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    filtered_plot_path = os.path.join(output_dir, "plot_2_filtered_peaks.png")
    plt.savefig(filtered_plot_path, dpi=150)
    plt.close()
    print(f"Saved filtered plot to {filtered_plot_path}")

    # 3. Plot Preprocessed PPG Signal
    plt.figure(figsize=(10, 4))
    plt.plot(time_seconds, filtered_signal, color="#1F77B4", linewidth=1.5, label="Filtered PPG (100 Hz)")
    plt.title("Preprocessed PPG Signal for Model Input", fontsize=12, fontweight='bold')
    plt.xlabel("Time (seconds)", fontsize=10)
    plt.ylabel("Amplitude", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    preprocessed_plot_path = os.path.join(output_dir, "plot_3_downsampled.png") # keeps same filename for walkthrough compat
    plt.savefig(preprocessed_plot_path, dpi=150)
    plt.close()
    print(f"Saved preprocessed plot to {preprocessed_plot_path}")

    # 4. Plot Normalized Training Sample
    std_val = np.std(filtered_signal)
    norm_signal = (filtered_signal - np.mean(filtered_signal)) / std_val

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(len(norm_signal)), norm_signal, color="#9467BD", linewidth=1.5, label="Normalized Input Window")
    plt.title("Final Model Input Sample (Z-score Normalized, 1000 entries)", fontsize=12, fontweight='bold')
    plt.xlabel("Sample Index (0-999)", fontsize=10)
    plt.ylabel("Normalized Value (Z-score)", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    norm_plot_path = os.path.join(output_dir, "plot_4_normalized_input.png")
    plt.savefig(norm_plot_path, dpi=150)
    plt.close()
    print(f"Saved normalized plot to {norm_plot_path}")

if __name__ == "__main__":
    main()
