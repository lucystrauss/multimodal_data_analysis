import h5py
import numpy as np
import os

output_dir = "./output"


for file in sorted(os.listdir(output_dir)):
    if not file.endswith(".h5"):
        continue

    sample_path = os.path.join(output_dir, file)

    with h5py.File(sample_path, "r") as f:
        print("\nFILE:", file)

        for channel_id in sorted(f.keys()):
            grp = f[channel_id]

            if "X" not in grp:
                continue

            X = grp["X"][:]   # load tensor
            feature_order = grp.attrs["feature_order"]
            feature_dims = grp.attrs["feature_dims"]

            print(f"  channel: {channel_id}")
            print(f"    X shape: {X.shape}")
            print(f"    features ({len(feature_order)}):")

            col = 0
            for i, (name, dim) in enumerate(zip(feature_order, feature_dims)):
                feat_tensor = X[:, col:col + dim]

                print(
                    f"      [{i:02d}] {name:45s} "
                    f"→ slice X[:, {col}:{col + dim}] "
                    f"shape = {feat_tensor.shape}"
                )

                col += dim



## PRINT ONE FEATURE:
# with h5py.File(sample_path, "r") as f:
#     grp = f["ch_0"]
#     X = grp["X"][:]
#     order = grp.attrs["feature_order"]
#     dims = grp.attrs["feature_dims"]

#     col = 0
#     for name, dim in zip(order, dims):
#         if name == "lowlevel.spectral_rms":
#             feature_tensor = X[:, col:col + dim]
#             break
#         col += dim

#     print("lowlevel.spectral_rms")
#     print("shape:", feature_tensor.shape)
#     print(feature_tensor)
