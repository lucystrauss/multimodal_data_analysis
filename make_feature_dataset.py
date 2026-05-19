'''

cd /home/lucy/Documents/repos/multimodal_data_analysis

conda activate data_exploration

python make_feature_dataset.py --folder-config ./dataset --output-dir ./output

'''


# TODO: save only one h5py file per original sample.

import torch
import torchaudio
import json
import os
import h5py
import essentia
import essentia.standard as es
import numpy as np
# import h5py
# from prefigure.prefigure import get_all_args
from tools import load_sample, extract_features, save_features_h5py, save_frames_h5py

# args = get_all_args()
# seed = args.seed

# with open(args.folder_config) as f:
#         folder_config = json.load(f)

# with open(args.output_config) as f:
#         output_dir = json.load(f)
# os.makedirs(output_dir, exist_ok=True)

dataset_folder = "./new_dataset"

output_dir = "./output"
os.makedirs(output_dir, exist_ok=True)


extractor = es.MusicExtractor(
    lowlevelStats=['mean', 'stdev'],
    rhythmStats=[],
    tonalStats=[]
)


excluded = (
    "rhythm.bpm_histogram",
    "tonal.chords_histogram",
    "rhythm.beats_position",
    "rhythm.beats_loudness",
    "lowlevel.loudness_ebu128.momentary",
    "lowlevel.loudness_ebu128.short_term"

)


for sample_name in sorted(os.listdir(dataset_folder)):
    sample_path = os.path.join(dataset_folder, sample_name)

    if not os.path.isdir(sample_path):
        continue  # skip non-folder entries

    print(f"Processing sample: {sample_name}")

    for channel_file in sorted(os.listdir(sample_path)):
        if not channel_file.lower().endswith(".wav"):
            continue

        channel_path = os.path.join(sample_path, channel_file)
        channel_id = os.path.splitext(channel_file)[0]

        print(f"  Processing channel: {channel_id}")

        features, feature_frames = extractor(channel_path)

        # print("  features keys:", list(features.keys())[:5])
        # print(sorted(features.descriptorNames()))

        for name in feature_frames.descriptorNames():
            arr = np.asarray(feature_frames[name])
            print(name, arr.shape)


        save_frames_h5py(
            feature_frames,
            sample_name=sample_name,
            channel_id=channel_id,
            output_dir=output_dir,
            excluded=excluded
        )

        # save_features_h5py(
        #     features,
        #     sample_name=sample_name,
        #     channel_id=channel_id,
        #     output_dir=output_dir
        # )

        print(f"Saved data for {sample_name} – {channel_id}")

    print(len(os.listdir(output_dir)), 'files created')




        # for feature_name in feature_frames.descriptorNames():
        #     feature_frame = np.asarray(feature_frames[feature_name])

        #     if feature_frame.ndim == 1:
        #         print("feature frame shape before", np.shape(feature_frame))
        #         feature_frame = feature_frame[:, None]
        #         print("feature frame shape after", np.shape(feature_frame))

        #     filename = f"channel_{channel_idx}_{feature_name.replace('.', '_')}.h5"
        #     path = os.path.join(output_dir, filename)

        #     with h5py.File(path, "a") as f:
        #         if "data" not in f:
        #             maxshape = (None, feature_frame.shape[1])
        #             dset = f.create_dataset("data",
        #                                     data=feature_frame,
        #                                     maxshape=(None, feature_frame.shape[1]),
        #                                     chunks=True,
        #                                     compression="gzip")
        #         else:
        #             dset = f["data"]

        #             if dset.shape[1] != feature_frame.shape[1]:
        #                 raise ValueError(
        #                     f"Feature dimension mismatch for {feature_name}"
        #                 )
                    

        #             old_rows = dset.shape[0]
        #             dset.resize(old_rows + feature_name.shape[0], axis=0)
        #             dset[old_rows:old_rows + feature_name.shape[0], :] = feature_name


