import numpy as np
import alsaaudio
import threading
import time
from collections import deque

class YinPitchDetector:
    """
    YIN pitch detection algorithm implementation
    Based on: "YIN, a fundamental frequency estimator for speech and music"
    by Alain de Cheveigné and Hideki Kawahara
    """
    
    def __init__(self, sample_rate=44100, buffer_size=2048, threshold=0.99):
        """
        Initialize YIN pitch detector
        
        Parameters:
        -----------
        sample_rate : int
            Audio sample rate in Hz
        buffer_size : int
            Size of the audio buffer for processing
        threshold : float
            Threshold for pitch detection (0.0 - 1.0, lower is stricter)
        """
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        self.threshold = threshold
    
    def detect_pitch(self, audio_buffer):
        """
        Detect pitch from audio buffer using YIN algorithm
        
        Parameters:
        -----------
        audio_buffer : numpy.ndarray
            Audio samples (float32, normalized to -1.0 to 1.0)
        
        Returns:
        --------
        tuple: (pitch, probability)
            Detected pitch in Hz and confidence (0.0 - 1.0)
        """
        # Ensure buffer is the right size
        if len(audio_buffer) < self.buffer_size:
            audio_buffer = np.pad(audio_buffer, (0, self.buffer_size - len(audio_buffer)))
        elif len(audio_buffer) > self.buffer_size:
            audio_buffer = audio_buffer[:self.buffer_size]
        
        # Step 1: Calculate difference function
        diff = self._difference_function(audio_buffer)
        
        # Step 2: Cumulative mean normalized difference
        cmnd = self._cumulative_mean_normalized_difference(diff)
        
        # Step 3: Absolute threshold
        tau = self._absolute_threshold(cmnd)
        
        if tau == -1:
            return -1.0, 0.0  # No pitch detected
        
        # Step 4: Parabolic interpolation
        if tau > 0 and tau < len(cmnd) - 1:
            better_tau = self._parabolic_interpolation(cmnd, tau)
        else:
            better_tau = tau
        
        # Calculate pitch and probability
        pitch = self.sample_rate / better_tau if better_tau > 0 else -1.0
        probability = 1.0 - cmnd[tau] if tau >= 0 and tau < len(cmnd) else 0.0
        
        return pitch, probability
    
    def _difference_function(self, audio_buffer):
        """Calculate the difference function (Step 1 of YIN)"""
        N = len(audio_buffer)
        diff = np.zeros(N // 2)
        
        for tau in range(1, N // 2):
            for j in range(N // 2):
                delta = audio_buffer[j] - audio_buffer[j + tau]
                diff[tau] += delta * delta
        
        return diff
    
    def _cumulative_mean_normalized_difference(self, diff):
        """Calculate cumulative mean normalized difference (Step 2 of YIN)"""
        N = len(diff)
        cmnd = np.ones(N)
        
        cumulative_sum = 0.0
        for tau in range(1, N):
            cumulative_sum += diff[tau]
            if cumulative_sum != 0:
                cmnd[tau] = diff[tau] / (cumulative_sum / tau)
            else:
                cmnd[tau] = 1.0
        
        return cmnd
    
    def _absolute_threshold(self, cmnd):
        """Find the first minimum below threshold (Step 3 of YIN)"""
        tau = -1
        
        for t in range(1, len(cmnd)):
            if cmnd[t] < self.threshold:
                # Found a value below threshold
                # Now find the minimum in this dip
                while t + 1 < len(cmnd) and cmnd[t + 1] < cmnd[t]:
                    t += 1
                tau = t
                break
        
        return tau
    
    def _parabolic_interpolation(self, cmnd, tau):
        """Parabolic interpolation for better frequency precision (Step 4 of YIN)"""
        if tau < 1 or tau >= len(cmnd) - 1:
            return tau
        
        x0, x2 = cmnd[tau - 1], cmnd[tau + 1]
        x1 = cmnd[tau]
        
        # Parabolic interpolation formula
        better_tau = tau + (x2 - x0) / (2 * (2 * x1 - x2 - x0))
        
        return better_tau


class AutocorrelationPitchDetector:
    """Simple autocorrelation-based pitch detector"""
    
    def __init__(self, sample_rate=44100, buffer_size=2048):
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
    
    def detect_pitch(self, audio_buffer):
        """
        Detect pitch using autocorrelation
        
        Returns:
        --------
        tuple: (pitch, confidence)
        """
        if len(audio_buffer) < self.buffer_size:
            audio_buffer = np.pad(audio_buffer, (0, self.buffer_size - len(audio_buffer)))
        elif len(audio_buffer) > self.buffer_size:
            audio_buffer = audio_buffer[:self.buffer_size]
        
        # Normalize
        audio_buffer = audio_buffer - np.mean(audio_buffer)
        
        # Compute autocorrelation
        corr = np.correlate(audio_buffer, audio_buffer, mode='full')
        corr = corr[len(corr)//2:]
        
        # Find the first peak after the zero lag
        d = np.diff(corr)
        start = np.where(d > 0)[0]
        
        if len(start) == 0:
            return -1.0, 0.0
        
        start = start[0]
        peak = np.argmax(corr[start:]) + start
        
        if peak == 0:
            return -1.0, 0.0
        
        # Calculate pitch
        pitch = self.sample_rate / peak
        
        # Confidence based on correlation coefficient
        confidence = corr[peak] / corr[0] if corr[0] != 0 else 0.0
        
        return pitch, confidence


class RealtimePitchDetector:
    """Real-time pitch detector using ALSA audio"""
    
    def __init__(self, sample_rate=44100, buffer_size=2048, 
                 channels=1, device='default', algorithm='yin'):
        """
        Initialize real-time pitch detector
        
        Parameters:
        -----------
        sample_rate : int
            Audio sample rate
        buffer_size : int
            Buffer size for processing
        channels : int
            Number of audio channels (1 for mono)
        device : str
            ALSA device name (e.g., 'default', 'hw:0,0')
        algorithm : str
            Pitch detection algorithm: 'yin' or 'autocorr'
        """
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        self.channels = channels
        self.device = device
        
        # Choose algorithm
        if algorithm.lower() == 'yin':
            self.detector = YinPitchDetector(sample_rate, buffer_size)
        elif algorithm.lower() == 'autocorr':
            self.detector = AutocorrelationPitchDetector(sample_rate, buffer_size)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        self.is_recording = False
        self.record_thread = None
        self.results_queue = deque(maxlen=1000)
        self.inp = None
    
    def start_recording(self):
        """Start recording from microphone"""
        if self.is_recording:
            raise RuntimeError("Already recording")
        
        try:
            # Initialize ALSA input
            self.inp = alsaaudio.PCM(
                alsaaudio.PCM_CAPTURE,
                alsaaudio.PCM_NORMAL,
                device=self.device,
                channels=self.channels,
                rate=self.sample_rate,
                format=alsaaudio.PCM_FORMAT_S16_LE,
                periodsize=self.buffer_size
            )
            
            self.is_recording = True
            self.record_thread = threading.Thread(target=self._recording_loop)
            self.record_thread.daemon = True
            self.record_thread.start()
            
            print(f"Started recording from {self.device}")
            
        except alsaaudio.ALSAAudioError as e:
            raise RuntimeError(f"Failed to open audio device: {e}")
    
    def stop_recording(self):
        """Stop recording"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        if self.record_thread:
            self.record_thread.join(timeout=2.0)
        
        if self.inp:
            self.inp.close()
            self.inp = None
        
        print("Stopped recording")
    
    def _recording_loop(self):
        """Internal recording loop"""
        while self.is_recording:
            try:
                # Read audio data
                length, data = self.inp.read()
                
                if length > 0:
                    # Convert bytes to numpy array
                    audio_data = np.frombuffer(data, dtype=np.int16)
                    
                    # Normalize to float32 [-1.0, 1.0]
                    audio_data = audio_data.astype(np.float32) / 32768.0
                    
                    # Detect pitch
                    pitch, probability = self.detector.detect_pitch(audio_data)
                    
                    # Store result
                    self.results_queue.append((pitch, probability, time.time()))
                
            except Exception as e:
                if self.is_recording:
                    print(f"Error in recording loop: {e}")
                break
    
    def get_latest_pitch(self):
        """Get the most recent pitch detection"""
        if len(self.results_queue) == 0:
            return -1.0, 0.0
        
        pitch, prob, _ = self.results_queue[-1]
        return pitch, prob
    
    def get_recent_pitches(self, count=10):
        """Get recent pitch detections"""
        results = list(self.results_queue)[-count:]
        pitches = [r[0] for r in results]
        probs = [r[1] for r in results]
        return pitches, probs
    
    def clear_results(self):
        """Clear stored results"""
        self.results_queue.clear()
    
    @staticmethod
    def list_devices():
        """List available ALSA devices"""
        try:
            cards = alsaaudio.cards()
            devices = []
            
            for card in cards:
                devices.append(f"Card: {card}")
                
                # Try to get PCM devices for this card
                try:
                    pcms = alsaaudio.pcms(alsaaudio.PCM_CAPTURE)
                    for pcm in pcms:
                        if card.lower() in pcm.lower():
                            devices.append(f"  - {pcm}")
                except:
                    pass
            
            # Add common devices
            devices.insert(0, "default")
            devices.insert(1, "pulse")
            
            return devices
        except Exception as e:
            print(f"Error listing devices: {e}")
            return ["default"]

		
class PitchModeSmoother:
    def __init__(self, size=5, ref_freq=440.0):
        self.size = size
        self.ref = ref_freq
        self.buf = []

    def _freq_to_cents(self, f):
        return 1200 * np.log2(f / self.ref)

    def _cents_to_freq(self, c):
        return self.ref * (2 ** (c / 1200))

    def smooth(self, freq):
        if freq is None or freq <= 0:
            return None

        cents = self._freq_to_cents(freq)
        self.buf.append(cents)
        # print(self.buf)

        if len(self.buf) < self.size:
            return None

        # Quantise to nearest cent
        q = np.round(self.buf)

        # Compute mode
        vals, counts = np.unique(q, return_counts=True)
        mode_cents = vals[np.argmax(counts)]

        self.buf.clear()
        return self._cents_to_freq(mode_cents)

		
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


#AUBIO_BUF = 4096
#AUBIO_HOP = AUBIO_BUF // 2
#
#pitch_o = aubio.pitch(
#    "schmitt",
#    AUBIO_BUF,
#    AUBIO_HOP,
#    44100
#)
#pitch_o.set_unit("Hz")
#pitch_o.set_silence(-30)
#

#def get_note_from_data(data):
#    samples = np.frombuffer(data, dtype=np.int16)
#
#    # Normalize to [-1, 1]
#    samples = samples.astype(np.float32) / 32768.0
#
#    if len(samples) < AUBIO_HOP:
#        return None
#
#    freq = pitch_o(samples)[0]
#    if freq is None:
#        return None
#    if freq <= 0:
#        return None
#
#    freq = smoother.smooth(freq)
#    if freq:
#        return freq_to_note(freq)


