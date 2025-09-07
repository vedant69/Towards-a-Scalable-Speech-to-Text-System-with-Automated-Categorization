import os
import subprocess

def convert_webm_to_mp4(input_file, output_folder):

    base_name = os.path.basename(input_file)
    file_root, _ = os.path.splitext(base_name)
    output_file = f"{file_root}.mp4"
    output_path = os.path.join(output_folder, output_file)

    try:
        subprocess.run(["ffmpeg", "-i", input_file, "-y", output_path], check=True)
        print(f"Converted: {input_file} -> {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error converting {input_file}: {e}")

def batch_convert_webm(input_folder, output_folder):

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(".webm"):
            full_input_path = os.path.join(input_folder, filename)
            convert_webm_to_mp4(full_input_path, output_folder)

if __name__ == "__main__":
    input_folder = r"D:\educational_training_video\Webm"
    output_folder = r"D:\educational_training_video"

    batch_convert_webm(input_folder, output_folder)
