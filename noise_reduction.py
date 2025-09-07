import pymongo
import gridfs
import io
import numpy as np
import noisereduce as nr
import librosa
import soundfile as sf

client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["transcript"]

# Gridfs for Originsl audio files --> stored in meta and chunks of audio
fs_orig = gridfs.GridFS(db, collection="audios")

fs_processed = gridfs.GridFS(db, collection="processed_audio")

for file in fs_orig.find():
    # Check if the file has already been processed
    if fs_processed.find_one({"filename": file.filename}):
        print(f"File {file.filename} already processed. Skipping.")
        continue

    print(f"Processing file: {file.filename}")

    audio_bytes = file.read()
    audio_buffer = io.BytesIO(audio_bytes)

    try:
        # Load audio data and its sampling rate using soundfile
        audio_data, sr = sf.read(audio_buffer)
    except Exception as e:
        print(f"Error reading {file.filename}: {e}")
        continue

    # If the audio has multiple channels, convert it to mono
    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)

    # Apply noise reduction
    reduced_noise = nr.reduce_noise(y=audio_data, sr=sr)

    reduced_noise = np.nan_to_num(reduced_noise, nan=0.0, posinf=0.0, neginf=0.0)

    normalized_audio = librosa.util.normalize(reduced_noise)

    out_buffer = io.BytesIO()
    sf.write(out_buffer, normalized_audio, sr, format='WAV')
    out_buffer.seek(0)

    # Store the processed audio file in the processed_audio GridFS bucket
    processed_id = fs_processed.put(out_buffer.getvalue(), filename=file.filename)
    print(f"Stored processed file with id: {processed_id}")
