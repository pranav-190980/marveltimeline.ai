from pathlib import Path

from yt_dlp import YoutubeDL

from config.videos import VIDEOS


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Audio storage directory
AUDIO_DIR = BASE_DIR / "data" / "raw_audio"


def download_audio():

    # Create directory if it doesn't exist
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    ydl_options = {
        "format": "bestaudio/best",

        "outtmpl": str(AUDIO_DIR / "%(id)s.%(ext)s"),

        "noplaylist": True,

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    successful_downloads = []
    failed_downloads = []

    for video in VIDEOS:

        video_id = video["video_id"]
        video_url = video["url"]

        print(f"\nDownloading video: {video_id}")

        try:

            with YoutubeDL(ydl_options) as ydl:
                ydl.download([video_url])

            audio_file = AUDIO_DIR / f"{video_id}.mp3"

            if audio_file.exists() and audio_file.stat().st_size > 0:

                successful_downloads.append(audio_file)
                print(f"SUCCESS: {audio_file.name}")

            else:

                failed_downloads.append(video_id)
                print(f"FAILED: Audio file not found for {video_id}")

        except Exception as error:

            failed_downloads.append(video_id)
            print(f"ERROR downloading {video_id}: {error}")

    print("\n========== DOWNLOAD SUMMARY ==========")

    print(f"Successful downloads: {len(successful_downloads)}")
    print(f"Failed downloads: {len(failed_downloads)}")

    for file in successful_downloads:
        print(f"Downloaded: {file.name}")

    if failed_downloads:
        print("Failed video IDs:", failed_downloads)


if __name__ == "__main__":
    download_audio()