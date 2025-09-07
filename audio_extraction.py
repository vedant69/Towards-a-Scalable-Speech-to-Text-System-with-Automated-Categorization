import os
import datetime
import pymongo
import gridfs
from bson import ObjectId  # Import ObjectId for GridFS storage
from pydub import AudioSegment

# MongoDB Connection
mongo_uri = "mongodb://localhost:27017"
client = pymongo.MongoClient(mongo_uri)
db = client["transcript"]

# GridFS instances
video_fs = gridfs.GridFS(db, collection="fs")       # Video Storage
audio_fs = gridfs.GridFS(db, collection="audios")   # Audio Storage

audio_metadata_collection = db["audio_metadata"]  # metadata collection for extracted audio

# Fetching videoid and filename from Database
def fetch_video_ids():
    videos = db["fs.files"].find({}, {"_id": 1, "filename": 1})
    return [{"_id": str(video["_id"]), "filename": video["filename"]} for video in videos]

# Extract audio using FFmpeg (via pydub)
def extract_audio(video_path, video_id):
    try:
        audio_path = f"{video_id}.wav"
        audio = AudioSegment.from_file(video_path)  # converting Video --> audio
        audio.export(audio_path, format="wav")
        file_size = os.path.getsize(audio_path)
        print(f"✅ Audio extracted: {audio_path} (Size: {file_size} bytes)")
        return audio_path, file_size
    except Exception as e:
        print(f"⚠ Error extracting audio: {e}")
        return None, None

def store_audio_in_mongodb(video_id, audio_path, file_size):
    try:
        with open(audio_path, "rb") as f:
            audio_file_id = audio_fs.put(f, filename=f"{video_id}.wav")

        # Converting ID to string
        video_string_id = str(video_id)
        audio_string_id = str(audio_file_id)

        audio_document = {
            "video_id": video_string_id,      # storing video_id as string
            "audio_file_id": audio_string_id, # storing audio_file_id as string
            "date": datetime.datetime.now(),
            "file_type": "wav",
            "file_size": file_size
        }
        audio_metadata_collection.insert_one(audio_document)
        print(f"Audio stored in MongoDB for video {video_id} (Size: {file_size} bytes)")
    except Exception as e:
        print(f"⚠ Error storing audio in MongoDB: {e}")

def process_all_videos():
    videos = fetch_video_ids()
    if not videos:
        print("⚠ No videos found in MongoDB.")
        return

    for video in videos:
        video_id = video["_id"]
        filename = video["filename"]

# check for audio entry already present or not
        existing_audio = audio_metadata_collection.find_one({"video_id": video_id})
        if existing_audio:
            print(f"Audio for video ID {video_id} already exists. Skipping...")
            continue

        print(f"✅ Processing Video: {filename} (ID: {video_id})")

        # Convert string Id --> objectId
        video_object_id = ObjectId(video_id)

        try:
            video_data = video_fs.get(video_object_id).read()
        except gridfs.errors.NoFile:
            print(f"⚠ Video with ID {video_id} not found in GridFS! Skipping...")
            continue

        # Save video temporarily
        video_path = f"temp_{video_id}.mp4"
        with open(video_path, "wb") as f:
            f.write(video_data)

        # Extract audio
        audio_path, file_size = extract_audio(video_path, video_id)
        if audio_path:
            # Store extracted audio in MongoDB
            store_audio_in_mongodb(video_id, audio_path, file_size)
            print(f"✅ Processing complete for video {filename}\n")
        else:
            print(f"⚠ Failed to extract audio for video {filename}")

        # Clean up temporary files
        if os.path.exists(video_path):
            os.remove(video_path)
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)

if __name__ == "__main__":
    process_all_videos()
