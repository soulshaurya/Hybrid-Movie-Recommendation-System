import os
import pickle
import torch
import re
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from surprise import SVD

from models.ncf import NCF
from models.ensemble import FusionModel
from models.explainable import AttentionNCF
import requests
import ast

# =========================
# PATH FIX (MOST IMPORTANT)
# =========================

# Project root: Movie_Recommendation_System-main
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def p(*paths):
    return os.path.join(BASE_DIR, *paths)

# =========================
# LOAD ENCODERS
# =========================

with open(p("utils", "encoders.pkl"), "rb") as f:
    user_enc, item_enc = pickle.load(f)

# =========================
# LOAD MODELS
# =========================

svd_model = pickle.load(open(p("models", "svd_model.pkl"), "rb"))

ncf_model = NCF(len(user_enc.classes_), len(item_enc.classes_))
ncf_model.load_state_dict(torch.load(p("models", "ncf_model.pth"), map_location="cpu"))
ncf_model.eval()

fusion_model = FusionModel()
fusion_model.load_state_dict(torch.load(p("models", "fusion_model.pth"), map_location="cpu"))
fusion_model.eval()

attention_model = AttentionNCF(len(user_enc.classes_), len(item_enc.classes_))
attention_model.eval()

# =========================
# LOAD MOVIE DATA
# =========================

movie_df = pd.read_csv(p("data", "Netflix_Movie_Enriched.csv"))

# =========================
# CORE FUNCTIONS
# =========================

def hybrid_predict(user_id, movie_id):
    try:
        uid = user_enc.transform([user_id])[0]
        iid = item_enc.transform([movie_id])[0]
    except ValueError:
        return None, None

    mf_score = svd_model.predict(uid, iid).est

    with torch.no_grad():
        ncf_score = ncf_model(
            torch.LongTensor([uid]),
            torch.LongTensor([iid])
        ).item()

        final_score = fusion_model(
            torch.tensor([mf_score]),
            torch.tensor([ncf_score])
        ).item()

        _, attention = attention_model(
            torch.LongTensor([uid]),
            torch.LongTensor([iid])
        )

    return final_score, attention.item()

def recommend_top_n(user_id, top_n=10, genre_filter="All"):
    movie_ids = movie_df['Movie_ID'].tolist()
    scored_movies = []

    for movie_id in movie_ids:
        score, attn = hybrid_predict(user_id, movie_id)
        if score is not None:
            scored_movies.append((movie_id, score, attn))

    unique = {}
    for m, s, a in scored_movies:
        if m not in unique:
            unique[m] = (s, a)

    sorted_movies = sorted(
        [(m, s, a) for m, (s, a) in unique.items()],
        key=lambda x: x[1],
        reverse=True
    )

    if genre_filter != "All":
        valid_ids = movie_df[
            movie_df['Genre'].str.contains(genre_filter, na=False)
        ]['Movie_ID'].tolist()

        sorted_movies = [m for m in sorted_movies if m[0] in valid_ids]

    return sorted_movies[:top_n]

def find_similar_movies(movie_name_input, top_n=5):
    movie_lookup = dict(zip(movie_df['Name'], movie_df['Movie_ID']))
    matches = [n for n in movie_lookup if movie_name_input.lower() in n.lower()]

    if not matches:
        return []

    base_id = movie_lookup[matches[0]]
    genre = movie_df[movie_df['Movie_ID'] == base_id]['Genre'].values[0]

    genre_movies = movie_df[
        movie_df['Genre'].str.contains(genre.split(",")[0], na=False)
    ]

    genre_movies = genre_movies[genre_movies['Movie_ID'] != base_id]

    return [(row['Movie_ID'], 0.8) for _, row in genre_movies.head(top_n).iterrows()]

# =========================
# TMDB METADATA
# =========================

TMDB_API_KEY = "8d7dff184af1bb11e57559d0cdb6fcdc"

def get_movie_metadata(movie_id):
    row = movie_df[movie_df['Movie_ID'] == movie_id]
    if row.empty:
        return None

    row = row.iloc[0]
    title = row.get("Name", "Unknown")
    year = row.get("Year", "")

    metadata = {
        "Name": title,
        "Genre": row.get("Genre", "Unknown"),
        "Language": row.get("Language", "Unknown"),
        "IMDb_Rating": row.get("IMDb_Rating", "N/A"),
        "IMDb_Votes": row.get("IMDb_Votes", "N/A"),
        "Description": row.get("Description", "N/A"),
        "Year": year,
        "Runtime": row.get("Runtime", "N/A"),
        "Tagline": row.get("Tagline", "N/A"),
        "Poster_URL": None
    }

    try:
        r = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": TMDB_API_KEY, "query": title, "year": year},
            timeout=5
        )
        if r.status_code == 200 and r.json().get("results"):
            poster = r.json()["results"][0].get("poster_path")
            if poster:
                metadata["Poster_URL"] = f"https://image.tmdb.org/t/p/w500{poster}"
    except:
        pass

    return metadata

def get_attention_score(user_id, movie_id):
    try:
        uid = user_enc.transform([user_id])[0]
        iid = item_enc.transform([movie_id])[0]
    except ValueError:
        return None

    with torch.no_grad():
        _, attention = attention_model(
            torch.LongTensor([uid]),
            torch.LongTensor([iid])
        )
        return attention.item()

def get_new_user_recommendations(selected_movie_ids, movie_df, top_k_per_genre=3):
    user_genres = set()
    user_languages = set()

    for movie_id in selected_movie_ids:
        row = movie_df[movie_df['Movie_ID'] == movie_id]
        if row.empty:
            continue

        genres = row.iloc[0]['Genre']
        language = row.iloc[0].get('Language')

        try:
            parsed = ast.literal_eval(genres)
            if isinstance(parsed, list):
                for g in parsed:
                    if isinstance(g, dict) and 'name' in g:
                        user_genres.add(g['name'])
        except:
            pass

        if pd.notna(language):
            user_languages.add(language)

    recommendations = {}
    for genre in user_genres:
        filtered = movie_df[
            movie_df['Genre'].str.contains(genre, case=False, na=False) &
            movie_df['Language'].isin(user_languages)
        ].drop_duplicates('Movie_ID')

        recs = filtered[
            ~filtered['Movie_ID'].isin(selected_movie_ids)
        ].head(top_k_per_genre)['Movie_ID'].tolist()

        if recs:
            recommendations[genre] = recs

    return recommendations