import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = "movies_data.csv"
print("Loading CSV...")
df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df)} rows. Columns: {df.columns.tolist()}")

col_map = {c.strip().lower(): c for c in df.columns}
title_col = col_map.get("title") or df.columns[0]

df["title"] = df[title_col].fillna("").astype(str).str.strip()
df = df[df["title"] != ""].drop_duplicates(subset=["title"]).reset_index(drop=True)

id_col = col_map.get("movie_id") or col_map.get("id")
df["movie_id"] = df[id_col] if id_col else df.index

parts = [df["title"]]
for col_name in ["release_date", "vote_average", "popularity"]:
    matched = col_map.get(col_name)
    if matched:
        parts.append(df[matched].fillna("").astype(str))

df["tags"] = pd.concat(parts, axis=1).agg(" ".join, axis=1).str.lower().str.strip()
df.loc[df["tags"] == "", "tags"] = df["title"].str.lower()

print("Vectorizing text with TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000, stop_words="english", token_pattern=r"(?u)\b\w+\b")
vectors = tfidf.fit_transform(df["tags"])

print("Computing cosine similarity...")
similarity = cosine_similarity(vectors)

print("Building top matches...")
top_matches = {}
for idx in range(similarity.shape[0]):
    row = similarity[idx]
    similar_indices = sorted(enumerate(row), key=lambda x: x[1], reverse=True)[1:11]
    top_matches[idx] = [(i[0], round(float(i[1]), 3)) for i in similar_indices]

keep_cols = ["movie_id", "title"]
for extra in ["vote_average", "release_date"]:
    matched = col_map.get(extra)
    if matched:
        df[extra] = df[matched]
        keep_cols.append(extra)

print("Saving pickle files...")
pickle.dump(df[keep_cols], open("movies.pkl", "wb"))
pickle.dump(top_matches, open("top_matches.pkl", "wb"))
print(f"Done! Built recommendations for {len(df)} movies.")
