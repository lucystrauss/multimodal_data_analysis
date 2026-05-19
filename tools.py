'''
Feature extraction using Essentia library:
https://essentia.upf.edu/essentia_python_examples.html
'''


import torch
import torchaudio

import numpy as np
import os
import h5py


import essentia
import essentia.standard as es

from collections import defaultdict



def load_sample(input_file): # input_file should be the name of the .wav file you want to load
    #input_file = "audio.wav"
    loaded_sample, orig_sr = torchaudio.load(input_file)
    print(f'Audio loaded with sample rate: {orig_sr}')
    print(f'Audio shape: {loaded_sample.shape}')

    # Calculate total duration
    total_samples = loaded_sample.shape[-1]
    total_duration = total_samples / orig_sr
    print(f'Total audio duration: {total_duration:.2f} seconds')


    return loaded_sample, orig_sr



extractor = es.MusicExtractor(
    lowlevelStats=['mean', 'stdev'],
    rhythmStats=['mean', 'stdev'],
    tonalStats=['mean', 'stdev']
)


def extract_features(audio_emg_array):

    # channels = audio_emg_array

    # for channel in channels:
    #     # Compute all features, aggregate only 'mean' and 'stdev' statistics for all low-level, rhythm and tonal frame features



    features, features_frames = extractor(audio_emg_array)#es.MusicExtractor(lowlevelStats=['mean', 'stdev'],
                                                # rhythmStats=['mean', 'stdev'],
                                                # tonalStats=['mean', 'stdev'])(audio_emg_array)

        # See all feature names in the pool in a sorted order
    #print(sorted(features.descriptorNames()))

    return features, features_frames




def save_frames_h5py(
    feature_frames,
    sample_name,
    channel_id,
    output_dir,
    excluded=None,
):
    os.makedirs(output_dir, exist_ok=True)
    excluded = excluded or set()

    feature_mats = []
    feature_order = []

    # --- NEW: frame count diagnostics ---
    frame_count_map = defaultdict(list)

    empty_skip_count = 0
    lowlevel_skip = 0

    for feature_name in feature_frames.descriptorNames():
        feature_frame = np.asarray(feature_frames[feature_name])

        if not feature_name.startswith("lowlevel."):
            lowlevel_skip += 1
            continue

        if feature_name in excluded:
            continue

        if feature_frame.ndim == 0 or feature_frame.size == 0:
            empty_skip_count += 1
            continue

        if feature_frame.ndim == 1:
            feature_frame = feature_frame[:, None]

        T = feature_frame.shape[0]

        # --- record frame count ---
        frame_count_map[T].append(feature_name)

        feature_mats.append(feature_frame)
        feature_order.append(feature_name)

    # --- REPORTING ---
    if len(frame_count_map) > 1:
        print(f"\n[FRAME MISMATCH] {sample_name} / {channel_id}")
        for T, names in sorted(frame_count_map.items()):
            print(f"  {T:6d} frames: {len(names)} features")
            for n in names:
                print(f"    - {n}")
    else:
        T = next(iter(frame_count_map))
        print(f"[OK] {sample_name} / {channel_id}: all features have {T} frames")

    if not feature_mats:
        print(f"[WARN] No valid features for {sample_name} / {channel_id}")
        return



    # --- stack into one tensor (T, F) ---
    X = np.concatenate(feature_mats, axis=1).astype(np.float32)





    # --- write to song-level HDF5 ---
    song_path = os.path.join(output_dir, f"{sample_name}.h5")

    with h5py.File(song_path, "a") as f:
        f.attrs.setdefault("sample_name", sample_name)

        ch_grp = f.require_group(channel_id)

        # overwrite if re-running
        if "X" in ch_grp:
            del ch_grp["X"]

        ch_grp.create_dataset(
            "X",
            data=X,
            compression="gzip",
            compression_opts=4,
        )


        feature_dims = [m.shape[1] for m in feature_mats]

        ch_grp.attrs["feature_dims"] = feature_dims
        ch_grp.attrs["feature_order"] = feature_order
        ch_grp.attrs["n_frames"] = X.shape[0]
        ch_grp.attrs["feature_dim"] = X.shape[1]

    print(f"Saved stacked features for {sample_name} / {channel_id}")
    print("  frames:", X.shape[0], "features:", X.shape[1])
    print("  lowlevel_skip:", lowlevel_skip)
    print("  empty_skip_count:", empty_skip_count)





# def save_frames_h5py(feature_frames, sample_name, channel_id, output_dir, excluded):
#     os.makedirs(output_dir, exist_ok=True)

#     empty_skip_count = 0
#     zero_skip_count = 0
#     vector_skip_count = 0
#     histog_skip_count = 0
#     lowlevel_skip = 0


#     for feature_name in feature_frames.descriptorNames():
#         #print('--- feature frame---', feature_name)
#         feature_frame = np.asarray(feature_frames[feature_name])


#         if not feature_name.startswith("lowlevel."):
#                 print('skipping not lowlevel', feature_name)
#                 lowlevel_skip += 1
#                 continue



#         if feature_frame.ndim == 0 or feature_frame.size == 0:
#             #print('skipping empty')
#             empty_skip_count += 1
#             continue


#         if feature_frame.ndim == 1:
#             feature_frame = feature_frame[:, None]




#         filename = f"frames_{sample_name}_{channel_id}_{feature_name.replace('.', '_')}.h5"
#         path = os.path.join(output_dir, filename)

#         with h5py.File(path, "a") as f:
#             if "data" not in f:
#                 maxshape = (None, feature_frame.shape[1])
#                 dset = f.create_dataset(
#                     "data",
#                     data=feature_frame,
#                     maxshape=maxshape,
#                     chunks=True,
#                     compression="gzip",
#                 )
#             else:
#                 dset = f["data"]

#                 if dset.shape[1] != feature_frame.shape[1]:
#                     raise ValueError(
#                         f"Feature dimension mismatch for {feature_name}: "
#                         f"{dset.shape[1]} vs {feature_frame.shape[1]}"
#                     )

#                 old_rows = dset.shape[0]
#                 new_rows = feature_frame.shape[0]
#                 dset.resize(old_rows + new_rows, axis=0)
#                 dset[old_rows:old_rows + new_rows, :] = feature_frame

#     print(f"saved frame features for {sample_name} / {channel_id}")
#     print('vector_skip_count', vector_skip_count)
#     print('histog_skip_count', histog_skip_count)
#     print('empty_skip_count', empty_skip_count)
#     print('zero_skip_count', zero_skip_count)
#     print('lowlevel_skip', lowlevel_skip)




def save_features_h5py(features, sample_name, channel_id, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for feature_name in features.descriptorNames():
        #print('--- feature value---', feature_name)
        feature_value = np.asarray(features[feature_name])


        # Skip empty / scalar metadata
        if feature_value.ndim == 0 or feature_value.size == 0:
            continue

        # Frame-aligned scalar: (frames,)
        if feature_value.ndim == 1:
            # Heuristic: real frame features have many frames
            if feature_value.shape[0] < 10:
                continue  # histogram / non-temporal
            feature_value = feature_value[:, None]  # → (frames, 1)

        # Frame-aligned vector: (frames, dims)
        elif feature_value.ndim == 2:
            pass

        else:
            continue  # unknown / unsupported


        # if feature_value.size == 0 or feature_value.ndim == 0:
        #     continue

        # if feature_frame.ndim == 1:
        #     feature_frame = feature_frame[:, None]

        # if feature_value.ndim == 1:
        #     feature_value = feature_value[None, :]

        filename = f"features_{sample_name}_{channel_id}_{feature_name.replace('.', '_')}.h5"
        path = os.path.join(output_dir, filename)

        with h5py.File(path, "a") as f:
            if "data" not in f:
                maxshape = (None, feature_value.shape[1])
                dset = f.create_dataset(
                    "data",
                    data=feature_value,
                    maxshape=maxshape,
                    chunks=True,
                    compression="gzip",
                )
            else:
                dset = f["data"]

                if dset.shape[1] != feature_value.shape[1]:
                    raise ValueError(
                        f"Feature dimension mismatch for {feature_name}: "
                        f"{dset.shape[1]} vs {feature_value.shape[1]}"
                    )

                old_rows = dset.shape[0]
                dset.resize(old_rows + 1, axis=0)
                dset[old_rows:old_rows + 1, :] = feature_value

    print(f"saved aggregated features for {sample_name} / {channel_id}")
