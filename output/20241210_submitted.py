import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import os

# ========== 音訊檔案讀取函數 ==========
def load_audio_files(input_file, output_file):
    sr_input, input_signal = wav.read(input_file)
    sr_output, output_signal = wav.read(output_file)
    assert sr_input == sr_output, "Sampling rates do not match!"
    
    # 調整信號長度相同
    min_length = min(len(input_signal), len(output_signal))
    input_signal = input_signal[:min_length]
    output_signal = output_signal[:min_length]
    
    return sr_input, input_signal, output_signal


# ========== 步驟 1: 估算 FRF H(f) ==========
def estimate_frf(input_signal, output_signal, sr):
    input_fft = np.fft.fft(input_signal)
    output_fft = np.fft.fft(output_signal)
    H = output_fft / (input_fft + 1e-10)  # 避免除以零
    freq = np.fft.fftfreq(len(H), 1 / sr)
    return freq, H


# ========== 步驟 2: 平滑 H(f) ==========
def smooth_frf(freq, H, window_size=50):
    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'same') / w

    H_real_smooth = moving_average(H.real, window_size)
    H_imag_smooth = moving_average(H.imag, window_size)
    H_smooth = H_real_smooth + 1j * H_imag_smooth
    return H_smooth


# ========== 步驟 3: 設計補償濾波器 W(f) ==========
def low_frequency_boost(freq, boost_center=50, boost_width=100, boost_gain=1.0):
    """設計低頻增強曲線 (高斯形狀)。"""
    return boost_gain * np.exp(-((freq - boost_center)**2) / (2 * (boost_width**2)))

def design_compensation_filter_segmented(freq, H, M):
    low_freq_threshold =1  # 低頻閾值 (Hz)，根據需要調整
    mid_freq_threshold = 800
    high_freq_threshold =4000  # 高頻閾值 (Hz)
    W = np.zeros_like(H, dtype=complex)

    # 低頻增強
    low_band = np.abs(freq) < low_freq_threshold
    W[low_band] = M[low_band] / (H[low_band] + 1e-10)
    W[low_band] = 1.1
    # W[low_band] = low_frequency_boost(
    #     np.abs(freq[low_band]), boost_center=50, boost_width=100, boost_gain=5.0
    # ) * M[low_band] / (H[low_band] + 1e-10)

    mid_band = (np.abs(freq) >= low_freq_threshold) & (np.abs(freq) <= mid_freq_threshold)
    W[mid_band] = 1.4
    
    # 中頻保持平坦
    mid_band2 = (np.abs(freq) >= mid_freq_threshold) & (np.abs(freq) <= high_freq_threshold)
    W[mid_band2] = 1.5

    # 高頻衰減
    high_band = np.abs(freq) > high_freq_threshold
    W[high_band] = 0.8
    #W[high_band] = 0.5 * M[high_band] / (H[high_band] + 1e-10)

    return W


# ========== 步驟 4: 套用補償濾波器 ==========
def apply_compensation_filter(input_signal, sr, W, freq):
    input_fft = np.fft.fft(input_signal)
    if len(W) > len(input_fft):
        W = W[:len(input_fft)]
    elif len(W) < len(input_fft):
        W = np.pad(W, (0, len(input_fft) - len(W)), mode='constant')

    compensated_fft = input_fft * W
    compensated_signal = np.fft.ifft(compensated_fft).real
    return compensated_signal

# ========== 繪製 FRF ==========
def plot_frf(freq, H, W, M):
    plt.figure(figsize=(12, 8))
    eps = 1e-10
    mag_H = 20 * np.log10(np.abs(H) + eps)
    mag_W = 20 * np.log10(np.abs(W) + eps)
    mag_M = 20 * np.log10(np.abs(M) + eps)

    plt.subplot(2, 1, 1)
    plt.semilogx(freq[:len(freq) // 2], mag_H[:len(freq) // 2], label="Original H(f)")
    plt.semilogx(freq[:len(freq) // 2], mag_W[:len(freq) // 2], label="Compensation Filter W(f)")
    plt.semilogx(freq[:len(freq) // 2], mag_M[:len(freq) // 2], label="Smoothed M(f)")
    plt.title("Frequency Response (Magnitude)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.legend()
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.semilogx(freq[:len(freq) // 2], np.angle(H[:len(freq) // 2]), label="Original H(f)")
    plt.semilogx(freq[:len(freq) // 2], np.angle(W[:len(freq) // 2]), label="Compensation Filter W(f)")
    plt.semilogx(freq[:len(freq) // 2], np.angle(M[:len(freq) // 2]), label="Smoothed M(f)")
    plt.title("Frequency Response (Phase)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (Radians)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ========== 主程式 ==========
input_white_noise = "input_white_noise.wav"
output_white_noise = "output_white_noise.wav"
output_music = "output_music.wav"
desired_frf_file = "desired FRF.npy"

# 讀取音訊檔案和估算 FRF
sr, input_signal, output_signal = load_audio_files(input_white_noise, output_white_noise)
freq, H = estimate_frf(input_signal, output_signal, sr)

# 平滑 H(f) 以得到 M(f)
H_smooth = smooth_frf(freq, H, window_size=1200)
M = np.abs(H_smooth)

# 設計補償濾波器 W(f)
W = design_compensation_filter_segmented(freq, H, M)

# 繪製 FRFs
#plot_frf(freq, H, W, M)

# 套用補償濾波器
sr_music, music_signal = wav.read(output_music)
compensated_signal = apply_compensation_filter(music_signal, sr_music, W, freq)

# 儲存補償後的信號
np.save("npy/20241210_submitted.npy", compensated_signal)
wav.write("output/20241210_submitted.wav", sr_music, compensated_signal.astype(np.int16))
