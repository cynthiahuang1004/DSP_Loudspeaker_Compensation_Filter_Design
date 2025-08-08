import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from scipy.signal import stft, istft, get_window 
from scipy.ndimage import gaussian_filter1d


# ========== Step 1: Estimate the Frequency Response Function (FRF) H(f) ==========

def estimate_frf(input_file, output_file):
    """
    Estimate the Frequency Response Function (FRF) H(f) from input and output signals.

    Args:
        input_file (str): Path to the input signal file (e.g., white noise).
        output_file (str): Path to the output signal file.

    Returns:
        freq (np.array): Frequency array (Hz).
        H (np.array): Frequency Response Function (complex).
        sr (int): Sample rate of the signals.
    """
    # Read the input and output signals
    sr_input, input_signal = wav.read(input_file)
    sr_output, output_signal = wav.read(output_file)

    # Ensure both signals have the same sampling rate
    assert sr_input == sr_output, "Sampling rates do not match!"

    # Trim the signals to the same length (if necessary)
    min_length = min(len(input_signal), len(output_signal))
    input_signal = input_signal[:min_length]
    output_signal = output_signal[:min_length]

    # Compute the FFT of both input and output signals
    input_fft = np.fft.fft(input_signal)
    output_fft = np.fft.fft(output_signal)
    
    # Estimate the FRF as the ratio of the output and input FFTs
    H = output_fft / (input_fft + 1e-10)  # Avoid division by zero
    freq = np.fft.fftfreq(len(H), 1/sr_input)  # Frequency vector

    return freq, H, sr_input


# ========== Step 2: Smooth H(f) using Moving Average ==========

def smooth_frf(freq, H, window_size=50):
    """
    Smooth the Frequency Response Function H(f) using a moving average.

    Args:
        freq (np.array): Frequency array (Hz).
        H (np.array): Frequency Response Function (complex).
        window_size (int): Size of the moving average window.

    Returns:
        H_smooth (np.array): Smoothed Frequency Response Function (complex).
    """
    # Function to compute moving average
    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'same') / w

    # Apply moving average to the real and imaginary parts of H(f)
    H_real_smooth = moving_average(H.real, window_size)
    H_imag_smooth = moving_average(H.imag, window_size)

    # Combine real and imaginary parts to form the smoothed FRF
    H_smooth = H_real_smooth + 1j * H_imag_smooth
    return H_smooth


# ========== Step 3: Design the Compensation Filter W(f) ==========

def design_compensation_filter_segmented(freq, H, M):
    """
    Design a compensation filter W(f) based on frequency response H(f) and the desired magnitude M(f).

    Args:
        freq (np.array): Frequency array (Hz).
        H (np.array): Frequency Response Function (complex).
        M (np.array): Desired magnitude function (smoothed).

    Returns:
        W (np.array): Compensation filter (complex).
    """
    # Define frequency band thresholds
    low_freq_threshold = 1  # Hz
    high_freq_threshold = 50000  # Hz
    W = np.zeros_like(H, dtype=complex)  # Initialize compensation filter

    # Low-frequency enhancement: Apply compensation based on M(f)
    low_band = np.abs(freq) < low_freq_threshold
    W[low_band] = M[low_band] / (H[low_band] + 1e-10)

    # Mid-frequency: Preserve the original response
    mid_band = (np.abs(freq) >= low_freq_threshold) & (np.abs(freq) <= high_freq_threshold)
    W[mid_band] = 1.13  # Flat gain in the mid frequencies

    # High-frequency damping: Reduce high frequencies
    high_band = np.abs(freq) > high_freq_threshold
    W[high_band] = 1000  # High-frequency attenuation

    return W


# ========== Step 4: Apply Compensation Filter ==========

def apply_compensation_filter(input_signal, sr, W, freq):
    """
    Apply the compensation filter W(f) to the input signal in the frequency domain.

    Args:
        input_signal (np.array): Input signal to be compensated.
        sr (int): Sampling rate of the signal.
        W (np.array): Compensation filter (complex).
        freq (np.array): Frequency array (Hz).

    Returns:
        compensated_signal (np.array): Compensated signal in the time domain.
    """
    # Compute the FFT of the input signal
    input_fft = np.fft.fft(input_signal)

    # Pad or trim W(f) to match the length of the input FFT
    if len(W) > len(input_fft):
        W = W[:len(input_fft)]
    elif len(W) < len(input_fft):
        W = np.pad(W, (0, len(input_fft) - len(W)), mode='constant')

    # Apply the compensation filter in the frequency domain
    compensated_fft = input_fft * W

    # Compute the inverse FFT to obtain the compensated signal
    compensated_signal = np.fft.ifft(compensated_fft).real
    return compensated_signal


# ========== Plot FRFs (Magnitude and Phase) ==========

def plot_frf(freq, H, W, M):
    """
    Plot the Frequency Response Functions (FRFs): Original, Compensation Filter, and Smoothed.

    Args:
        freq (np.array): Frequency array (Hz).
        H (np.array): Original FRF (complex).
        W (np.array): Compensation filter (complex).
        M (np.array): Smoothed magnitude function.
    """
    plt.figure(figsize=(12, 8))
    eps = 1e-10  # Small constant to avoid logarithm of zero

    # Plot magnitude of FRFs (in dB)
    mag_H = 20 * np.log10(np.abs(H) + eps)
    mag_W = 20 * np.log10(np.abs(W) + eps)
    mag_M = 20 * np.log10(np.abs(M) + eps)

    plt.subplot(2, 1, 1)
    plt.semilogx(freq[:len(freq)//2], mag_H[:len(freq)//2], label="Original H(f)")
    plt.semilogx(freq[:len(freq)//2], mag_W[:len(freq)//2], label="Compensation Filter W(f)")
    plt.semilogx(freq[:len(freq)//2], mag_M[:len(freq)//2], label="Smoothed M(f)")
    plt.title("Frequency Response (Magnitude)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.legend()
    plt.grid()

    # Plot phase of FRFs
    plt.subplot(2, 1, 2)
    plt.semilogx(freq[:len(freq)//2], np.angle(H[:len(freq)//2]), label="Original H(f)")
    plt.semilogx(freq[:len(freq)//2], np.angle(W[:len(freq)//2]), label="Compensation Filter W(f)")
    plt.semilogx(freq[:len(freq)//2], np.angle(M[:len(freq)//2]), label="Smoothed M(f)")
    plt.title("Frequency Response (Phase)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase (Radians)")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()


# Main Execution
input_white_noise = "input_white_noise.wav"
output_white_noise = "output_white_noise.wav"
output_music = "output_music.wav"
desired_frf_file = "npy/desired FRF.npy"  # Corrected file name

# Step 1: Read the input and output signals along with their sampling rate
sr_input, input_signal = wav.read(input_white_noise)
sr_output, output_signal = wav.read(output_white_noise)

# Ensure both signals have the same sampling rate
assert sr_input == sr_output, "Sampling rates do not match!"

# Trim the signals to the same length (if needed)
min_length = min(len(input_signal), len(output_signal))
input_signal = input_signal[:min_length]
output_signal = output_signal[:min_length]

# Step 1: Estimate FRF H(f) with the correct arguments
freq, H, sr = estimate_frf(input_white_noise, output_white_noise)

# Step 2: Smooth H(f) to create M(f) using Moving Average
H_smooth = smooth_frf(freq, H, window_size=3000)
M = np.abs(H_smooth)  # Take magnitude of smoothed H(f) as M(f)

# Step 3: Design compensation filter W(f)
W = design_compensation_filter_segmented(freq, H, M)

# Plot FRFs
plot_frf(freq, H, W, M)

# Load the desired FRF from file (assumed to be in .npy format)
desired_frf = np.load(desired_frf_file)

# Step 4: Apply compensation filter
sr_music, music_signal = wav.read(output_music)
compensated_signal = apply_compensation_filter(music_signal, sr_music, W, freq)

# Save the compensated signal as WAV file
wav.write("output/M(f)_1.wav", sr_music, compensated_signal.astype(np.int16))


# Save the compensated signal as .npy file
np.save("npy/M(f)_1.npy", compensated_signal)
