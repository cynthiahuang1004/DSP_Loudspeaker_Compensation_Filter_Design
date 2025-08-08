import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt

# 讀取音訊檔案
path = "output_music.wav"
#path = "output_white_noise.wav"
#path = "input_white_noise.wav"
#path = "output/compensated_music.wav"
#path = "output/output_music_compensated_110033225_2.wav"
#path = "output/desired_compensated_music.wav"
#path = "output/20241219_submitted.wav"
input_signal, sr = sf.read(path)

# 計算短時傅立葉變換 (STFT)
def compute_stft(signal, sr, n_fft=2048, hop_length=512):
    """計算短時傅立葉變換 (STFT) 的幅度與相位頻譜"""
    stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)  # 幅度
    phase = np.angle(stft)  # 相位
    return stft, magnitude, phase

# 計算 STFT 頻譜
stft, magnitude, phase = compute_stft(input_signal, sr)

# 計算頻率
freqs = np.linspace(0, sr / 2, magnitude.shape[0])

# 繪製頻譜（幅度 vs 頻率）
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.semilogx(freqs, np.mean(magnitude, axis=1))  # 繪製平均頻譜（幅度）
plt.title("Frequency Response of Input Audio (Magnitude)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)

# 繪製相位頻譜
plt.subplot(2, 1, 2)
plt.semilogx(freqs, np.mean(phase, axis=1))  # 繪製平均頻譜（相位）
plt.title("Frequency Response of Input Audio (Phase)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (radians)")
plt.grid(True)

plt.tight_layout()
plt.show()

# 顯示頻率響應的最大值對應的頻率範圍（找到一個大致的 cutoff）
max_freq_idx = np.argmax(np.mean(magnitude, axis=1))
print(f"Peak frequency occurs at {freqs[max_freq_idx]:.2f} Hz.")

# 儲存幅度和相位頻譜為 .npy 文件
# np.save("frequency_response_magnitude.npy", magnitude)
# np.save("frequency_response_phase.npy", phase)
#print("幅度頻率響應和相位已儲存為 'frequency_response_magnitude.npy' 和 'frequency_response_phase.npy'.")
