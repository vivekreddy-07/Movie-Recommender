import pickle
import requests
import streamlit as st

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_data
def load_artifacts():
    movies_df = pickle.load(open("movies.pkl", "rb"))
    matches = pickle.load(open("top_matches.pkl", "rb"))
    return movies_df, matches


try:
    movies, top_matches = load_artifacts()
except FileNotFoundError:
    st.error("Missing movies.pkl or top_matches.pkl in this folder. Run the build script first.")
    st.stop()

TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", "")


def fetch_poster(movie_id):
    if not TMDB_API_KEY:
        return "https://via.placeholder.com/500x750?text=Add+TMDB+Key+for+Poster"
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        poster_path = response.json().get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{poster_path}"
    except Exception:
        pass
    return "https://via.placeholder.com/500x750?text=Poster+Unavailable"


def recommend(movie_title):
    idx = movies[movies["title"] == movie_title].index[0]
    results = []
    for match_idx, score in top_matches.get(idx, [])[:5]:
        row = movies.iloc[match_idx]
        title = row["title"]
        movie_id = row.get("movie_id", match_idx)
        rating = row["vote_average"] if "vote_average" in movies.columns else None
        year = str(row["release_date"])[:4] if "release_date" in movies.columns and row["release_date"] else None
        poster = fetch_poster(movie_id)
        results.append({
            "title": title,
            "poster": poster,
            "score": score,
            "rating": rating,
            "year": year,
        })
    return results


st.title("🎬 Content-Based Movie Recommender")
st.write("Pick a movie to see the top 5 similar titles based on plot, genres, and metadata.")

selected_movie = st.selectbox("Select a movie:", movies["title"].values)
selected_id = movies[movies["title"] == selected_movie].iloc[0]["movie_id"]
selected_poster = fetch_poster(selected_id)
st.markdown(f"### You Selected: {selected_movie}")
st.image(selected_poster, width=200)


if st.button("Recommend Movies", type="primary"):
    with st.spinner("Finding similar movies..."):
        recs = recommend(selected_movie)

    if not recs:
        st.warning("No similar movies found for this selection.")
    else:
        cols = st.columns(len(recs))
        for col, item in zip(cols, recs):
            with col:
                st.image(item["poster"], use_container_width=True)
                st.markdown(f"**{item['title']}**")
                meta = [f"Match: {int(item['score'] * 100)}%"]
                if item["year"]:
                    meta.append(item["year"])
                if item["rating"] is not None:
                    meta.append(f"⭐ {item['rating']}")
                st.caption(" • ".join(meta))
