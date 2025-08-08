import numpy as np
import scipy.io.wavfile as wav

# 讀取 WAV 檔案
def read_wav(file_path):
    sample_rate, data = wav.read(file_path)
    # 如果是多通道音訊，取單通道
    if len(data.shape) > 1:
        data = data[:, 0]
    return sample_rate, data

# 計算頻率響應幅度
def compute_frequency_response(signal, sample_rate):
    # 計算 FFT
    spectrum = np.fft.fft(signal) / len(signal)
    # 計算頻率軸
    freq = np.fft.fftfreq(len(signal), 1 / sample_rate)
    # 取幅值 (Magnitude)
    magnitude = np.abs(spectrum)
    return freq, magnitude

# 計算均方誤差 (MSE) 並限制頻率範圍
def calculate_mse(freq, mag1, mag2, frequency_limit=16000):
    # 限制頻率範圍
    freq_idx = np.abs(freq) <= frequency_limit
    mag1_filtered = mag1[freq_idx]
    mag2_filtered = mag2[freq_idx]

    # 計算 MSE
    mse = np.mean((mag1_filtered - mag2_filtered) ** 2)
    return mse

# 主程式
def main(wav_file_1, wav_file_2):
    # 讀取 WAV 檔案
    sample_rate_1, wav_data_1 = read_wav(wav_file_1)
    sample_rate_2, wav_data_2 = read_wav(wav_file_2)


    # 確保兩個檔案的採樣率一致
    if sample_rate_1 != sample_rate_2:
        raise ValueError("The two WAV files must have the same sample rate.")

    # 計算頻率響應幅度
    freq, mag1 = compute_frequency_response(wav_data_1, sample_rate_1)
    _, mag2 = compute_frequency_response(wav_data_2, sample_rate_2)

    # 計算頻率響應的 MSE（限制到 16 kHz）
    mse = calculate_mse(freq, mag1, mag2)
    print(f"Mean Squared Error (MSE) of Frequency Response Magnitudes: {mse}")

# 輸入兩個 WAV 檔案路徑
wav_file_1_path = "output/output_music_compensated_110033225.wav"
wav_file_2_path = "C:\\Users\\Cynthia\\Downloads\\output_music_compensated_110033225.wav"
#wav_file_2_path = "output/20241221_submitted.wav"

# 執行主程式
main(wav_file_1_path, wav_file_2_path)
