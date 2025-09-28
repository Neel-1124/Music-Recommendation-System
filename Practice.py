import librosa
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances #remove later
from sklearn.metrics.pairwise import cosine_similarity

music_loc = r"C:\Users\gaura\OneDrive\Desktop\Minor Project\VSC project\fma_small\fma_small\000"

#----------Extraction of all music and their features----------
def extract_features(file_path):

    try:
        y, sr = librosa.load(file_path, duration= 30)
        features = {}

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = float(np.atleast_1d(tempo)[0])

        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs, axis=1)
        features['mfccs_mean'] = np.mean(mfccs, axis = 1)
        for i, val in enumerate(mfccs_mean):
            features[f'mfcc_{i+1}'] = float(val)

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        for i, val in enumerate(chroma_mean):
            features[f'chroma_{i+1}'] = float(val)

        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis = 1)
        features['contrast_mean'] = np.mean(contrast, axis = 1)
        for i, val in enumerate(contrast_mean):
            features[f'contrast_{i+1}'] = float(val)

        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        tonnetz_mean = np.mean(tonnetz, axis = 1)
        features['tonnetz-mean'] = np.mean(tonnetz, axis = 1)
        for i, val in enumerate(tonnetz_mean):
            features[f'tonnetz_{i+1}'] = float(val)

        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms, axis = 1)
        features['rms_mean'] = np.mean(rms, axis=1)
        for i, val in enumerate(rms_mean):
            features[f'rms_{i+1}'] = float(val)

        spectralcen = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectralcen_mean = np.mean(spectralcen, axis = 1)
        features['spectralcen_mean'] = np.mean(rms, axis = 1)
        for i, val in enumerate(spectralcen_mean):
            features[f'spectral_{i+1}'] = float(val)

        spectralband = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        spectralband_mean = np.mean(spectralband, axis = 1)
        features['spectralcen_band'] = np.mean(rms, axis = 1)
        for i, val in enumerate(spectralcen_mean):
            features[f'spectral_{i+1}'] = float(val)

        spectralroll = librosa.feature.spectral_rolloff(y=y, sr=sr)
        spectralroll_mean = np.mean(spectralroll, axis = 1)
        features['spectralroll_mean'] = np.mean(rms, axis = 1)
        for i, val in enumerate(spectralroll_mean):
            features[f'spectral_{i+1}'] = float(val)

        zerocrossing = librosa.feature.zero_crossing_rate(y=y)
        zerocrossing_mean = np.mean(zerocrossing, axis = 1)
        features['zerocrossing_mean'] = np.mean(rms, axis = 1)
        for i, val in enumerate(zerocrossing_mean):
            features[f'spectral_{i+1}'] = float(val)        
        return features
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None
    
print("Extraction part complete")

#----------Create a CSV file for all the data, and use it for every other time----------

if os.path.exists("music_features.csv"):
    print("Loading precomputed features....")
    df = pd.read_csv("music_features.csv")
else:
    print("Extracting features from audio files...")
    all_features = []
    
    for f in os.listdir(music_loc):
        if f.endswith(".mp3"):
            file_path = os.path.join(music_loc, f)
            feats = extract_features(file_path)
            all_features.append(feats)
    
    df = pd.DataFrame(all_features)
    df.to_csv("music_features.csv", index=False)
    print("Feature extraction and CSV creation complete.")


# Drop object/list columns and filename
bad_cols = ['mfccs_mean', 'chroma_mean', 'contrast_mean', 'tonnetz-mean', 'filename']

#----------Keep only numeric feature columns----------
feature_cols = [c for c in df.columns if c not in bad_cols]

#----------Standardize----------
scaler = StandardScaler()
X = scaler.fit_transform(df[feature_cols])

# Put back into DataFrame if you want to keep track
df_scaled = pd.DataFrame(X, columns=feature_cols)
df_scaled["filename"] = df["filename"].values

print("Dataframe created")

#----------Order's columns----------
ordered_cols = (

    ["filename", "tempo"] +
    [f"mfcc_{i+1}" for i in range(10)] +
    [f"chroma_{i+1}" for i in range(3)] +
    [f"contrast_{i+1}" for i in range(3)] +
    [f"tonnetz_{i+1}" for i in range(3)]
)

df = df[[c for c in ordered_cols if c in df.columns]]

df.to_csv("music_features.csv", index = False)

print("Columns ordered and final print pushed")

#----------Song to compare to:----------
target_song = input("Enter the song name exactly: ")
#target_song = "000002.mp3"

#----------Song info----------
target_row = df.loc[df["filename"] == target_song].iloc[0]
'''
#----------Vector Feature----------
target_vec = df_scaled.loc[df_scaled["filename"]== target_song, feature_cols].values
print("Vector Features complete")

#----------Finding Distances----------
df_scaled["distance"] = euclidean_distances(df_scaled[feature_cols], target_vec)
print("Distance Scaling complete")
'''
#----------Compute Cosine similarity----------
cos_sim = cosine_similarity(df_scaled[feature_cols].values)

#----------Convert Cos Sim to Dataframe----------
cos_sim_df = pd.DataFrame(cos_sim, index = df['filename'], columns=df['filename'])
#print(cos_sim_df)

#----------Recommendations----------
reccomendations = cos_sim_df[target_song].sort_values(ascending=False)

print("Top 5 similar songs to", target_song)
print(reccomendations.head(6))

#reccomendations = df_scaled.sort_values("distance").head(6)

#print(reccomendations[["filename", "distance"]])