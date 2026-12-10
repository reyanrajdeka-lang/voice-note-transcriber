import whisper, librosa, soundfile as sf, noisereduce as nr

# Convert first: ffmpeg -y -i voice.m4a -ar 16000 -ac 1 voice.wav
y, sr = librosa.load("voice.wav", sr=16000)
y_clean = nr.reduce_noise(y=y, sr=sr)
sf.write("clean.wav", y_clean, sr)

model = whisper.load_model("tiny")
result = model.transcribe("clean.wav")
print("TRANSCRIPT:", result["text"])
