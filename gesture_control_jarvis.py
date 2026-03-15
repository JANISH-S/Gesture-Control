import pyttsx3

# Initialize the speech engine
jarvis = pyttsx3.init()

# List available voices
voices = jarvis.getProperty('voices')
print("Available Voices:")
for index, voice in enumerate(voices):
    print(f"{index}: {voice.name} | {voice.languages} | {voice.gender if hasattr(voice, 'gender') else 'Unknown'}")

# User can change these two settings:
VOICE_INDEX = 1         # 👈 Change this index (0, 1, 2...) to pick a different voice
SPEAKING_RATE = 160     # 👈 Change this to adjust how fast JARVIS speaks (120–180 sounds good)

# Apply user settings
jarvis.setProperty('voice', voices[VOICE_INDEX].id)
jarvis.setProperty('rate', SPEAKING_RATE)

def speak(text):
    print(f"[JARVIS] {text}")
    jarvis.say(text)
    jarvis.runAndWait()

# Example
speak("Hello! I'm your friendly assistant. Ready when you are!")
