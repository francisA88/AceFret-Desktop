from random import choice
import pathlib 

from kivymd.app import MDApp
from kivy.config import Config
Config.set("graphics", "resizable", 0)

from kivy.clock import Clock
from kivy.uix.widget import Widget
from kivy.uix.label import Label
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.uix.button import Button

from kivy.core.window import Window
from kivy.utils import get_color_from_hex as rgb
from kivy.properties import StringProperty, NumericProperty, BooleanProperty, ColorProperty
from kivy.lang import Builder

from kivymd.utils.set_bars_colors import set_bars_colors

from screeninfo import get_monitors

from analysis2 import *

# Kivy Window settings
Window.size = (400, 650)
Window.minimum_width = 400
Window.minimum_height = 650
Window.borderless = True
Window.title = "Ace Fret - Learn Guitar Fretboard fast by ear"
monitor1 = get_monitors()[0]
Window.right = monitor1.width - Window.width + 100
Window.top = monitor1.height/2 - Window.height/2
# End Kivy Window settings

class MainScreen(Screen):
	name = "main"

class FlashCard(Widget):
	note_text = StringProperty("")
	sub_text = StringProperty("")

class CButton(Button):
	bgcolor = ColorProperty([1, 1, 1, 1])


SAMPLE_RATE = 44100
BUFSIZE = 4096 // 2

PITCH_PROB = 0.5
note_names_ = ['C', 'C#', 'D', 'D#', 'E', 'F',
                  'F#', 'G', 'G#', 'A', 'A#', 'B']

note_names = []
for note in note_names_:
	for i in range(2, 6):
		# Although the lowest note in standard EADGBE tuning is E2, let's include D#2 for extra allowance
		if note in ["A", "A#", "B", "C", "C#", "D"] and i==2: continue
		note_names.append(f"{note}{i}")
          
Builder.load_file(str(pathlib.Path(__file__).resolve().parent / "kv" / "acefret.kv"))                    
class AceFretApp(MDApp):
	title = "Ace Fret"
	icon = "images/icon2.png"
	got_correct_pitch = BooleanProperty(False)
	total_note_count = NumericProperty(40)
	note_count = NumericProperty(0)
	notes_answered_correctly = NumericProperty(0)
	has_started_session = BooleanProperty(False)
	time_left = NumericProperty(0)
	session_is_paused = BooleanProperty(True)
	session_is_completed = BooleanProperty(True)
	cpm = NumericProperty(5)       # Cards per minute
	current_note = StringProperty("")
	played_note = StringProperty("")
	failed_notes = []
	has_incremented = False
	calculated_percentage_accuracy = NumericProperty(0)
	strict_mode = BooleanProperty(False)
	
	def build(self):
		self.root = MainScreen()
		set_bars_colors(rgb("#552277"), rgb("#220066aa"))
		self.smoother = PitchModeSmoother(3)
		return self.root
		
	def on_start(self):
		self.detector = RealtimePitchDetector(sample_rate=SAMPLE_RATE, buffer_size=BUFSIZE, algorithm="autocorr")
			
	def start_session(self):
		self.reset()
#		if self.stream.stream != -1:
#			self.stream.start()
		try:
			self.detector.start_recording()

		except RuntimeError:
			import plyer
			return plyer.notification.notify(title="Audio Error", message="Audio capturing failed")
		self.has_started_session = True
		self.session_is_paused = False
		
		def get_random_note(dt):
			if self.session_is_paused: return True
			# A session might have ended or never begun
			if not self.has_started_session: return False
			if self.note_count >= self.total_note_count:
				self.stop_session()
				# self.has_started_session = False
				return False
			self.has_incremented = False
			self.got_correct_pitch = False
			self.calculate_percentage_accuracy()
			self.note_count += 1
			self.played_note = ""
			self.current_note = choice(note_names)
		
		get_random_note(0)
		Clock.schedule_interval(get_random_note, 60/self.cpm)

		self.listener = Clock.schedule_interval(self.get_note, 1/20)
		
	def stop_session(self):
		if self.has_started_session:
			self.detector.stop_recording()
			self.listener.cancel()
		self.has_started_session = False
		# self.reset()
		
	def pause_session(self):
		if self.has_started_session:
			self.session_is_paused = True
	
	def resume_session(self):
		if self.has_started_session:
			self.session_is_paused = False
			
	def get_note(self, dt):
		# if length <= 0: return
		# note = get_note_from_data(data)
		if not self.has_started_session: return
		if self.session_is_paused: return
		pitch, prob = self.detector.get_latest_pitch()
		if prob > PITCH_PROB:
			pitch = self.smoother.smooth(pitch)
			if not pitch: return
			note = freq_to_note(pitch)
			if note and not self.got_correct_pitch:
				self.played_note = note
				current_note = self.current_note
				if not self.strict_mode:
					note = note[:-1]
					current_note = self.current_note[:-1]
				if note == current_note:
					self.got_correct_pitch = True
					if not self.has_incremented:
						self.notes_answered_correctly +=1
						self.has_incremented = True
			
	def reset(self):
		self.notes_answered_correctly = 0
		self.got_correct_pitch = False
		self.note_count = 0
		self.current_note = ""
		self.played_note = ""
		#sleep(.0005)
	
	def calculate_percentage_accuracy(self):
		self.calculated_percentage_accuracy = (self.notes_answered_correctly / self.total_note_count) * 100


if __name__ == "__main__":
    AceFretApp().run()
