import numpy as np
import scipy.io.wavfile as wav

# 讀取 WAV 檔案
def read_wav(file_path):
    sample_rate, data = wav.read(file_path)
    # 如果是多通道音訊，取單通道
    if len(data.shape) > 1:
        data = data[:, 0]
    return sample_rate, data

# 計算均方誤差 (MSE) 並限制頻率範圍至 16 kHz
def calculate_mse(measured_magnitude, desired_magnitude, freq, frequency_limit=16000):
    # 保留正頻部分
    pos_freq_idx = freq > 0
    freq = freq[pos_freq_idx]
    measured_magnitude = measured_magnitude[pos_freq_idx]
    desired_magnitude = desired_magnitude[pos_freq_idx]

    # 限制範圍內的測量和目標頻率響應
    freq_idx = freq <= frequency_limit
    measured_magnitude_filtered = measured_magnitude[freq_idx]
    desired_magnitude_filtered = desired_magnitude[freq_idx]

    # 計算純 MSE
    mse = np.mean((measured_magnitude_filtered - desired_magnitude_filtered) ** 2)
    return mse

# 主程式
def main(wav_file, desired_frf_file):
    # 讀取 WAV 檔案
    sample_rate, wav_data = read_wav(wav_file)

    # 讀取理想頻率響應 (FRF)
    desired_magnitude = np.abs(np.load(desired_frf_file))  # 假設是頻域數據

    # 確保 FFT 長度一致
    n_fft = min(len(wav_data), len(desired_magnitude))
    measured_magnitude = np.abs(np.fft.fft(wav_data, n=n_fft))
    desired_magnitude = desired_magnitude[:n_fft]  # 裁剪到相同長度

    # 計算頻率軸
    freq = np.fft.fftfreq(n_fft, 1 / sample_rate)

    # 計算 MSE，限制頻率範圍到 16 kHz
    mse = calculate_mse(measured_magnitude, desired_magnitude, freq, frequency_limit=16000)
    print(f"Mean Squared Error (MSE): {mse}")

# 輸入 WAV 檔案與理想 FRF 檔案路徑
wav_file_path = "output/20241217_submitted.wav"
desired_frf_path = "npy/desired FRF.npy"

# 執行主程式
main(wav_file_path, desired_frf_path)
