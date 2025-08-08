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

# def design_compensation_filter_segmented(freq, H, M):
#     """
#     設計補償濾波器 W(f)，允許調整 low, mid 和 high 頻段的 dB 增益。
    
#     Args:
#         freq (np.array): 頻率陣列。
#         H (np.array): 原始系統的頻率響應。
#         M (np.array): 平滑後的頻率響應。
#         low_gain_db (float): 低頻段的目標增益 (dB)。
#         mid_gain_db (float): 中頻段的目標增益 (dB)。
#         high_gain_db (float): 高頻段的目標增益 (dB)。
    
#     Returns:
#         np.array: 設計好的補償濾波器 W(f)。
#     """
#     # 頻段閾值
#     low_freq_threshold = 30      
#     mid_freq_threshold = 200     
#     high_freq_threshold = 2000

#     low_gain_db = -85
#     mid_gain_db = -60
#     mid2_gain_db = -45
#     high_gain_db = -35
    
#     # 初始化 W(f)
#     W = np.ones_like(H, dtype=complex)  # 初始為 1（平坦）

#     # 轉換 dB 增益到線性增益
#     low_gain_linear = 10 ** (low_gain_db / 20)   
#     mid_gain_linear = 10 ** (mid_gain_db / 20)   
#     mid2_gain_linear = 10 ** (mid2_gain_db / 20)
#     high_gain_linear = 10 ** (high_gain_db / 20) 

#     # 低頻增益調整
#     low_band = np.abs(freq) < low_freq_threshold
#     W[low_band] = low_gain_linear

#     # 中頻增益調整
#     mid_band = (np.abs(freq) >= low_freq_threshold) & (np.abs(freq) <= mid_freq_threshold)
#     log_freq = np.log10(np.abs(freq[mid_band]))  # 對頻率取對數
    
#     # 線性內插計算中頻增益
#     mid_gain_start_db = -85
#     mid_gain_end_db = -35
#     mid_gain_db = mid_gain_start_db + (log_freq - np.log10(low_freq_threshold)) / \
#                   (np.log10(mid_freq_threshold) - np.log10(low_freq_threshold)) * \
#                   (mid_gain_end_db - mid_gain_start_db)
#     W[mid_band] = mid_gain_linear
#     #W[mid_band] = M[mid_band] / (H[mid_band] + 1e-10)

#     mid_band2 = (np.abs(freq) >= mid_freq_threshold) & (np.abs(freq) <= high_freq_threshold)
#     W[mid_band2] = mid2_gain_linear
    
#     # 高頻增益調整
#     high_band = np.abs(freq) > high_freq_threshold
#     W[high_band] = high_gain_linear

#     # 高頻平滑處理，減少突變
#     #W = W * np.exp(-((freq / high_freq_threshold)**2))

#     return W

def design_compensation_filter_segmented(freq, H, M):
    """
    設計補償濾波器 W(f)，允許調整 low, mid 和 high 頻段的 dB 增益。
    
    Args:
        freq (np.array): 頻率陣列。
        H (np.array): 原始系統的頻率響應。
        M (np.array): 平滑後的頻率響應。

    Returns:
        np.array: 設計好的補償濾波器 W(f)。
    """
    # 頻段閾值
    lowest_freq_threshold = 0
    low_freq_threshold = 30  
    mid_freq_threshold = 200     
    high_freq_threshold = 1000  

    # dB 增益設定
    lowest_gain_db = -75
    low_gain_db = -70
    mid_gain_db = -20
    mid2_gain_db = -25
    high_gain_db = -25

    # 初始化 W(f)
    W = np.ones_like(H, dtype=complex)  # 初始為 1（平坦）

    # 轉換 dB 增益到線性增益
    lowest_gain_linear = 10 ** (lowest_gain_db / 20)
    low_gain_linear = 10 ** (low_gain_db / 20)
    mid_gain_linear = 10 ** (mid_gain_db / 20)
    mid2_gain_linear = 10 ** (mid2_gain_db / 20)
    high_gain_linear = 10 ** (high_gain_db / 20)

    # 最低頻到低頻段的線性內插
    lowest_band = (np.abs(freq) < lowest_freq_threshold)
    low_band = (np.abs(freq) >= lowest_freq_threshold) & (np.abs(freq) <= low_freq_threshold)

    if np.any(low_band):
        freq_low = np.abs(freq[low_band])
        W[low_band] = np.interp(freq_low, [lowest_freq_threshold, low_freq_threshold], [lowest_gain_linear, low_gain_linear])

    # 低頻到中頻段的線性內插
    mid_band = (np.abs(freq) > low_freq_threshold) & (np.abs(freq) <= mid_freq_threshold)
    if np.any(mid_band):
        freq_mid = np.abs(freq[mid_band])
        W[mid_band] = np.interp(freq_mid, [low_freq_threshold, mid_freq_threshold], [low_gain_linear, mid_gain_linear])

    # 中頻到中高頻段的線性內插
    mid_band2 = (np.abs(freq) > mid_freq_threshold) & (np.abs(freq) <= high_freq_threshold)
    if np.any(mid_band2):
        freq_mid2 = np.abs(freq[mid_band2])
        W[mid_band2] = np.interp(freq_mid2, [mid_freq_threshold, high_freq_threshold], [mid_gain_linear, mid2_gain_linear])

    # 高頻段的增益設定
    high_band = np.abs(freq) > high_freq_threshold
    if np.any(high_band):
        freq_high = np.abs(freq[high_band])
        W[high_band] = np.interp(freq_high, [high_freq_threshold, np.max(freq)], [mid2_gain_linear, high_gain_linear])

    return W




# ========== 步驟 4: 套用補償濾波器 ==========
def apply_compensation_filter(input_signal, sr, W, freq, gain_compensation_db=0):
    """
    套用補償濾波器並進行音量補償。
    
    Args:
        input_signal (np.array): 輸入音訊信號。
        sr (int): 取樣率。
        W (np.array): 補償濾波器頻率響應。
        freq (np.array): 頻率陣列。
        gain_compensation_db (float): 額外的增益補償值 (dB)。
        
    Returns:
        np.array: 濾波後且經過音量補償的音訊信號。
    """
    # 套用濾波器
    input_fft = np.fft.fft(input_signal)
    if len(W) > len(input_fft):
        W = W[:len(input_fft)]
    elif len(W) < len(input_fft):
        W = np.pad(W, (0, len(input_fft) - len(W)), mode='constant')

    compensated_fft = input_fft * W
    compensated_signal = np.fft.ifft(compensated_fft).real

    # ========== 音量增益補償 ==========
    # 計算線性增益 (根據 dB)
    gain_linear = 10 ** (gain_compensation_db / 20.0)
    compensated_signal *= gain_linear

    # ========== 音量正規化 ==========
    # 將信號幅度正規化到 16-bit PCM 範圍
    max_val = np.max(np.abs(compensated_signal))
    if max_val > 0:
        compensated_signal = compensated_signal / max_val * 32767  # 16-bit 最大幅度
    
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
H_smooth = smooth_frf(freq, H, window_size= 1200)
M = np.abs(H_smooth)

# 設計補償濾波器 W(f)
W = design_compensation_filter_segmented(freq, H, M)

# 繪製 FRFs
plot_frf(freq, H, W, M)

# 套用補償濾波器
sr_music, music_signal = wav.read(output_music)
compensated_signal = apply_compensation_filter(music_signal, sr_music, W, freq, gain_compensation_db=100)

# 儲存補償後的信號
np.save("npy/20241219_submitted.npy", compensated_signal)
wav.write("output/20241219_submitted.wav", sr_music, compensated_signal.astype(np.int16))
