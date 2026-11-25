import argparse
from pathlib import Path
from urllib.request import urlretrieve


URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="models/face_landmarker.task")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urlretrieve(URL, output)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
