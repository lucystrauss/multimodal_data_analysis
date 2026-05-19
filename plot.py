import os
import h5py
import numpy as np
import matplotlib.pyplot as plt


output_dir = "./output"


# --- pick first song ---
files = sorted(f for f in os.listdir(output_dir) if f.endswith(".h5"))
assert files, "No HDF5 files found"

song_path = os.path.join(output_dir, files[0])
print("Plotting (normalized):", files[0])

with h5py.File(song_path, "r") as f:
    channels = sorted(f.keys())

    # metadata from first channel
    ref = f[channels[0]]
    feature_order = list(ref.attrs["feature_order"])
    feature_dims = list(ref.attrs["feature_dims"])

    col_offset = 0
    for name, dim in zip(feature_order, feature_dims):
        if dim != 1:
            col_offset += dim
            continue

        # --- one figure per feature ---
        plt.figure(figsize=(20, 4))

        for ch in channels:
            X = f[ch]["X"][:]
            y = X[:, col_offset]

            # ✅ per-channel min-max normalization
            y_min = y.min()
            y_max = y.max()

            if y_max > y_min:
                y_norm = (y - y_min) / (y_max - y_min)
            else:
                # flat feature (constant value)
                y_norm = np.zeros_like(y)

            plt.plot(
                y_norm,
                label=ch,
                linewidth=1.3,
                alpha=0.9
            )

        plt.title(name)
        plt.xlabel("Frame index")
        plt.ylabel("Normalized value (0–1)")
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        # plt.show()
        plt.savefig(f"{name}.png", dpi=150)
        plt.close()

        col_offset += dim
