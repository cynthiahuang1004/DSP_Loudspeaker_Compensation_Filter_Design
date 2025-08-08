import numpy as np

# 計算均方誤差 (MSE)
def calculate_mse(file1, file2, frequency_limit=None, sample_rate=44100):
    # 讀取兩個文件
    data1 = np.load(file1)
    data2 = np.load(file2)

    # 確保 FFT 長度一致
    n_fft = min(len(data1), len(data2))
    data1 = data1[:n_fft]
    data2 = data2[:n_fft]

    # 計算 FFT 並取 magnitude
    magnitude1 = np.abs(np.fft.fft(data1, n=n_fft))
    magnitude2 = np.abs(np.fft.fft(data2, n=n_fft))

    # 計算頻率軸
    freq = np.fft.fftfreq(n_fft, 1 / sample_rate)

    # 限制頻率範圍
    if frequency_limit is not None:
        freq_idx = np.abs(freq) <= frequency_limit
        magnitude1 = magnitude1[freq_idx]
        magnitude2 = magnitude2[freq_idx]

    # 計算 MSE
    mse = np.mean((magnitude1 - magnitude2) ** 2)
    return mse

# 主程式
def main(file1, file2, frequency_limit=16000, sample_rate=44100):
    mse = calculate_mse(file1, file2, frequency_limit, sample_rate)
    print(f"Mean Squared Error (MSE): {mse}")

# 輸入兩個 .npy 文件路徑
file1_path = "npy/desired FRF.npy"
file2_path = "npy/20241209_submitted.npy"

# 計算並輸出結果
main(file1_path, file2_path)
#  42630752894.92172
#  18710470653.943886