import numpy as np
from numpy.fft import fft, ifft
import alsaaudio
from threading import Thread
from time import sleep

class Stream:
    def __init__(self, rate, buffersize, callback=None):
        self._started = False
        self.rate = rate
        self.buffersize = buffersize
        try:
            self.stream = alsaaudio.PCM(
                type=alsaaudio.PCM_CAPTURE,
                mode=alsaaudio.PCM_NORMAL,
                device="default",
                rate=rate,
                channels=1,
                format=alsaaudio.PCM_FORMAT_S16_LE,
                periodsize=buffersize
            )
            self.callback = callback
        except alsaaudio.ALSAAudioError as e:
            self.stream = -1

    def start(self):
        if self._started or self.stream == -1:
            return
        self._started = True
        def record():
            poll_delay = self.buffersize / (self.rate * 1.1)
            print(poll_delay)
            while self._started:
                length, data = self.stream.read()
                if self.callback and callable(self.callback):
                    self.callback(length, data)
                    sleep(poll_delay)
            else: quit()
        
        thread = Thread(target=record, daemon=True)
        thread.start()

    def get_stream(self):
        # poll_rate = self.buffersize / (self.rate * 1.1)
        return self.stream
    
    def stop(self):
        self._started = False


def detect_pitch(
    signal,
    fs,
    fmin=65,     # low E on guitar ≈ 82 Hz, but I allow a bit lower down to C2
    fmax=1200.0,   # well above high frets
    energy_threshold=0.01
):
    """
    Detect pitch using FFT-based autocorrelation.

    Returns:
        frequency (float) or None if no reliable pitch found
    """

    N = len(signal)

    signal = signal - np.mean(signal)

    window = np.hanning(N)
    signal *= window

    rms = np.sqrt(np.mean(signal**2))
    if rms < energy_threshold:
        return None

    padded = np.zeros(2 * N)
    padded[:N] = signal

    spectrum = fft(padded)
    autocorr = ifft(spectrum * np.conj(spectrum)).real

    autocorr /= np.max(autocorr)

    autocorr[0] = 0

    min_lag = int(fs / fmax)
    max_lag = int(fs / fmin)

    if max_lag >= len(autocorr):
        max_lag = len(autocorr) - 1

    segment = autocorr[min_lag:max_lag]

    peak_index = np.argmax(segment)
    peak_value = segment[peak_index]
    
    segment[peak_index] = 0
    second_peak = np.argmax(segment)

    if peak_value < 0.3:
        return None

    lag = peak_index + min_lag
    lag2 = second_peak + min_lag

    frequency = fs / lag
    frequency2 = fs/lag2 # Not used. Later on, I hope to extend this to detect chords.
    
    return frequency
    
    
class MedianSmoothener:
	def __init__(self, bufsize=5):
		self.buffer = []
		self.bufsize = bufsize
		
	def smooth(self, freq):
		if len(self.buffer) == self.bufsize:
			smoothened = np.median(self.buffer)
			self.buffer.clear()
		else:
			smoothened = None
			self.buffer.append(freq if freq is not None else 0)
		
		return smoothened
		
		
def freq_to_note(f):
    if f <= 0:
        return None

    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F',
                  'F#', 'G', 'G#', 'A', 'A#', 'B']

    n = round(12 * np.log2(f / 440))
    midi = 69 + n

    note = note_names[midi % 12]
    octave = (midi // 12) - 1

    return f"{note}{octave}"

	
smoothener = MedianSmoothener(1)

def get_note_from_data(data):
	samples = np.frombuffer(data, dtype=np.int16)

    # Normalize to [-1, 1]
	samples = samples / 32768.0
	print("len(samples):", len(samples))
	freq = detect_pitch(samples, 44100, energy_threshold=0.01)
	if freq:
		#print("F: ", freq)
		freq = smoothener.smooth(freq)
		if freq:
			actual_note = freq_to_note(freq)
			return actual_note