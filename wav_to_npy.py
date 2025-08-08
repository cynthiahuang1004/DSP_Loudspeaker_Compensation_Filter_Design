import numpy as np
import scipy.io.wavfile as wav

# 函數：將 WAV 音頻轉換為 .npy 格式
def wav_to_npy(wav_file, npy_file):
    # 讀取 WAV 文件
    sr, signal = wav.read(wav_file)
    
    # 儲存為 NumPy 文件 (.npy)
    np.save(npy_file, signal)
    print(f"已將 {wav_file} 轉換為 {npy_file}")

# 主程式
def main():
    path = "input_white_noise"
    wav_file = path + ".wav"  # 你的 WAV 文件路徑
    npy_file = "npy/" + path + ".npy"  # 輸出的 NPY 文件路徑
    wav_to_npy(wav_file, npy_file)

if __name__ == "__main__":
    main()
