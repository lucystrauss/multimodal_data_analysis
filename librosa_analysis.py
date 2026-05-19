'''
useful:
https://towardsdatascience.com/time-series-classification-using-dynamic-time-warping-61dcd9e143f6/
https://towardsdatascience.com/dynamic-time-warping-3933f25fcdd/
https://sassafras13.github.io/EDA/
https://towardsdatascience.com/an-illustrative-introduction-to-dynamic-time-warping-36aa98513b98/
'''

import librosa
import numpy as np
import matplotlib.pyplot as plt


from fastdtw import fastdtw
from dtaidistance import dtw


# from sklearn.decomposition import PCA

# from scipy.interpolate import interp1d
# from dtaidistance import dtw
# from scipy.stats import pearsonr
# import pandas as pd



# ===== normalisation helper =====
def normalise(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x))
    # x = (x - np.min(x)) / (np.max(x) - np.min(x))
    # return np.squeeze(x)



#=====load audio=====
y, a_sr = librosa.load('dataset/emgaudio_22kHz_8jul25_006.wav', mono=False)
print('y shape', np.shape(y))



#=====feature extraction=====
feature_names = ["RMS", "Centroid", "Bandwidth", "Flatness"]
all_features = []


for ch_idx, a_y in enumerate(y):

    print('a_y shape', np.shape(a_y))

    S, _ = librosa.magphase(librosa.stft(a_y))


    a_rms = librosa.feature.rms(S=S)[0]
    a_cent = librosa.feature.spectral_centroid(S=S)[0]
    a_spec_bw = librosa.feature.spectral_bandwidth(S=S)[0]
    a_flatness = librosa.feature.spectral_flatness(S=S)[0]


    a_features = [
        normalise(a_rms),
        normalise(a_cent),
        normalise(a_spec_bw),
        normalise(a_flatness)
    ]


    print('feature shapes:', [f.shape for f in a_features])

    all_features.append(a_features)


all_features = np.array(all_features, dtype=object)  # list of (T,4)
print("num channels:", len(all_features))



#=====DTW=====
results = {}

ref_ch = 0  # ch1

for target_ch in range(1, len(all_features)):  # ch2 → ch7

    key = f"ch1_vs_ch{target_ch+1}"
    results[key] = np.zeros((4, 4))

    for i in range(4):          # feature in ch1
        for j in range(4):      # feature in target ch

            f1 = all_features[ref_ch][i]
            f2 = all_features[target_ch][j]

            # dist, path = fastdtw(f1, f2, dist=lambda x,y: abs(x-y))

            dist = dtw.distance(f1, f2)
            path = dtw.warping_path(f1, f2)

            # TODO normalized distance for comparison across pairs?
            # TODO Add info about variance etc?
            # TODO save plots & audio recording in a unique folder


            results[key][i, j] = dist



#=====heatmaps=====


for key, mat in results.items():


    ch1, ch2 = key.split("_vs_")   # e.g. "ch1", "ch2"

    plt.figure(figsize=(5, 4))
    plt.imshow(mat, cmap="inferno", origin="lower")


    plt.xticks(range(4), feature_names, rotation=45)
    plt.yticks(range(4), feature_names)


    plt.xlabel(f"emg {ch2} features")
    plt.ylabel(f"audio features")


    plt.title(f"DTW: {ch1} vs {ch2}")

    plt.colorbar(label="DTW distance")

    plt.tight_layout()
    plt.show()





























# for a_y in y:

#     #=====audio features=====

#     a_mS, phase = librosa.magphase(librosa.stft(a_y))

#     a_rms = librosa.feature.rms(S=a_mS)
#     a_cent = librosa.feature.spectral_centroid(S=a_mS)
#     a_spec_bw = librosa.feature.spectral_bandwidth(S=a_mS)
#     a_flatness = librosa.feature.spectral_flatness(S=a_mS)


#     # ===== normalise a_features =====
#     a_features = {
#         "RMS": normalise(a_rms),
#         "Centroid": normalise(a_cent),
#         "Bandwidth": normalise(a_spec_bw),
#         "Flatness": normalise(a_flatness)
#     }


    # for name, feat in a_features.items():
    #     print(name, feat.shape)


    # #=====PCA=====

    # X = np.stack(list(a_features.values()), axis=1)
    # X_pca = PCA(n_components=2).fit_transform(X)

    # #print('explained_variance_ratio', PCA.explained_variance_ratio_)
    
    # plt.figure()
    # plt.plot(X_pca[:, 0], X_pca[:, 1])
    # plt.xlabel("PC1")
    # plt.ylabel("PC2")
    # plt.title("Feature trajectory (PCA)")
    # plt.show()



    # # ===== time axis =====
    # times = librosa.times_like(a_rms)

    # # ===== plot =====
    # plt.figure(figsize=(10, 4))

    # for name, feat in a_features.items():
    #     plt.plot(times, feat, label=name)

    # plt.xlabel("Time (s)")
    # plt.ylabel("Normalised value")
    # plt.title(f"signal features (normalised)")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()
