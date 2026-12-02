"""Build the subject-level Parkinson's dataset used in the thesis.
Input : pd_speech_features.csv from the UCI 'Parkinson's Disease Classification' dataset
        (https://archive.ics.uci.edu/dataset/470), 756 recordings = 252 subjects x 3.
Output: parkinson_subject_mean.csv (252 rows x 753 features + Outcome).
The three recordings of each subject are averaged so that no subject appears in both a
training and a test fold."""
import sys, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "pd_speech_features.csv"
d = pd.read_csv(src, header=1)                      # first row holds feature-group names
assert d.groupby("id")["class"].nunique().max() == 1
g = d.groupby("id").mean(numeric_only=True).reset_index(drop=True).rename(columns={"class": "Outcome"})
g["Outcome"] = g["Outcome"].astype(int)
g.to_csv("parkinson_subject_mean.csv", index=False)
print(g.shape, g["Outcome"].value_counts().to_dict())
