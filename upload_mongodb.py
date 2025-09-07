import os
import pymongo
import gridfs

mongo_uri = "mongodb://localhost:27017"
client = pymongo.MongoClient(mongo_uri)
db = client["transcript"]

video_fs = gridfs.GridFS(db, collection="fs")

def upload_videos_from_folder(folder_path):

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if not os.path.isfile(file_path):
            continue
        if not filename.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".flv")):
            continue

        print(f"Processing file: {filename}")


        existing_file = db["fs.files"].find_one({"filename": filename})
        if existing_file:
            print(f"Skipping '{filename}' — already exists in GridFS.\n")
            continue

        # Upload the file to GridFS
        try:
            with open(file_path, "rb") as f:
                file_data = f.read()

            metadata = {
                "video_id": filename.split(".")[0],
                "serial_number": None
            }

            file_id = video_fs.put(
                file_data,
                filename=filename,
                **metadata
            )

            print(f"Uploaded '{filename}' to GridFS. _id: {file_id}\n")
        except Exception as e:
            print(f"Error uploading '{filename}': {e}\n")

if __name__ == "__main__":
    LOCAL_VIDEO_FOLDER = r"D:\Master thesis\transcript\transcript2\downloaded_videos"
    upload_videos_from_folder(LOCAL_VIDEO_FOLDER)
