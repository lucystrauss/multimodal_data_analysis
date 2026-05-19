'''This script converts a dataset of multichannel .wav files into a dataset containing sub-folders of .wav files, where each .wav file in the sub-folder is a channel.'''

import os
import soundfile as sf
from pathlib import Path

# -------- CONFIG --------
INPUT_DIR = Path("./dataset")
OUTPUT_DIR = Path("./new_dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------

def split_multichannel_wav(input_path: Path, output_base: Path):
    audio, sr = sf.read(input_path)
    
    if audio.ndim == 1:
        raise ValueError(f"{input_path.name} is already mono")

    num_channels = audio.shape[1]

    # Create subfolder named after original file (no extension)
    song_folder = output_base / input_path.stem
    song_folder.mkdir(exist_ok=True)

    for ch in range(num_channels):
        channel_audio = audio[:, ch]
        out_path = song_folder / f"ch_{ch}.wav"
        sf.write(out_path, channel_audio, sr)

    print(f"{input_path.name}: split into {num_channels} channels")


def main():
    wav_files = sorted(INPUT_DIR.glob("*.wav"))

    if not wav_files:
        raise RuntimeError("No .wav files found in input directory")

    for wav_path in wav_files:
        split_multichannel_wav(wav_path, OUTPUT_DIR)


if __name__ == "__main__":
    main()