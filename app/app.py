import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import load_npz
import os

# ─── Load saved models & data ───
@st.cache_resource
def load_artifacts():
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)  # Go up one level from app/

    movies = pd.read_csv(os.path.join(project_root, 'models/movies.csv'))
    cosine_sim = np.load(os.path.join(project_root, 'models/cosine_sim.npy'))
    model = joblib.load(os.path.join(project_root, 'models/als_model.pkl'))
    user_item = load_npz(os.path.join(project_root, 'models/user_item.npz'))
    # Load ratings data for user analysis
    ratings = pd.read_csv(os.path.join(project_root, 'data/u.data'), sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])
    return movies, cosine_sim, model, user_item, ratings

movies, cosine_sim, model, user_item, ratings = load_artifacts()

# ─── Helper functions ───
def get_movie_index(title):
    matches = movies[movies['title'].str.contains(title, case=False, na=False, regex=False)]
    if matches.empty:
        return None
    return matches.index[0]

def get_content_recommendations(title, n=10):
    idx = get_movie_index(title)
    if idx is None:
        return ["Movie not found in dataset"]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()

def get_collaborative_recommendations(user_id, n=10):
    # Use implicit's recommend
    user_idx = user_id - 1
    recommendations = model.recommend(user_idx, user_item[user_idx], N=n)
    movie_ids = [idx + 1 for idx in recommendations[0]]  # add 1 back
    return movies[movies['movie_id'].isin(movie_ids)]['title'].tolist()

def get_user_favorite_genres(user_id, min_rating=4, top_n=5):
    """Get the favorite genres for a user based on their highly rated movies."""
    # Get user's ratings
    user_ratings = ratings[ratings['user_id'] == user_id]

    # Filter for highly rated movies
    highly_rated = user_ratings[user_ratings['rating'] >= min_rating]

    if highly_rated.empty:
        return ["No highly rated movies found"]

    # Get movie IDs and merge with movies data
    highly_rated_movies = movies[movies['movie_id'].isin(highly_rated['movie_id'])]

    if highly_rated_movies.empty:
        return ["No genre data available"]

    # Count genres
    genre_counts = {}
    for genres in highly_rated_movies['genres']:
        if pd.isna(genres):
            continue
        for genre in genres.split('|'):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

    # Sort by frequency and return top genres
    sorted_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)
    return [genre for genre, count in sorted_genres[:top_n]]

def get_user_highly_rated_movies(user_id, min_rating=4, top_n=5):
    """Get the highly rated movies for a user."""
    # Get user's ratings
    user_ratings = ratings[ratings['user_id'] == user_id]

    # Filter for highly rated movies and sort by rating
    highly_rated = user_ratings[user_ratings['rating'] >= min_rating].sort_values('rating', ascending=False)

    if highly_rated.empty:
        return []

    # Merge with movies data to get titles
    highly_rated_with_titles = highly_rated.merge(movies[['movie_id', 'title']], on='movie_id')

    # Return top rated movies with their ratings
    return [(row['title'], row['rating']) for _, row in highly_rated_with_titles.head(top_n).iterrows()]

def get_hybrid_recommendations(input_type, value, n=8):
    if input_type == 'movie':
        content_recs = get_content_recommendations(value, n=20)
        if "not found" in content_recs[0].lower():
            return content_recs
        hybrid_scores = []
        for title in content_recs:
            mid = movies[movies['title'] == title]['movie_id'].values[0]
            pred = model.user_factors[196 - 1] @ model.item_factors[mid - 1]  # proxy user
            hybrid_scores.append((title, pred))
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return [t[0] for t in hybrid_scores[:n]]
    elif input_type == 'user':
        return get_collaborative_recommendations(int(value), n=n)
    return ["Invalid input type"]

# ─── Streamlit UI ───
st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("Hybrid Movie Recommendation System")
st.markdown("""

#### How It Works
- **By Movie**: Pick a movie you like → get recommendations based on similar **genres** (content-based) + what similar users enjoyed (collaborative boost).
- **By User ID**: Enter a number 1–943 → see personalized picks based on that user's past ratings (collaborative filtering).  
  (These IDs are of anonymous user from the real dataset; try 196 for a very active user with good results!)


""")


tab1, tab2 = st.tabs(["Recommend by Movie", "Recommend by User ID"])

with tab1:
    movie_options = sorted(movies['title'].unique())
    selected_movie = st.selectbox("Choose a movie you like:", movie_options, index=0)
    if st.button("Get Recommendations", key="movie_btn"):
        with st.spinner("Finding similar movies..."):
            recs = get_hybrid_recommendations('movie', selected_movie)
            st.subheader(f"If you like **{selected_movie}**, try these:")
            for i, rec in enumerate(recs, 1):
                st.write(f"{i}. {rec}")

with tab2:
    with st.expander("What is a User ID here?"):
        st.write("""
            The app uses the MovieLens 100k dataset with exactly 943 real (anonymized) users from the 1990s.
            Each user rated some movies, and the model learned their tastes.
            Enter any number 1–943 to see what the system recommends for that historical user.
            It's for demo purposes only
        """)
    user_id = st.number_input("Enter User ID (1–943):", min_value=1, max_value=943, value=196, step=1)

    # Display user's profile information
    if user_id:
        col1, col2 = st.columns(2)

        with col1:
            # Show highly rated movies
            highly_rated_movies = get_user_highly_rated_movies(user_id)
            if highly_rated_movies:
                st.subheader(f"⭐ User {user_id}'s Highly Rated Movies")
                for title, rating in highly_rated_movies:
                    st.write(f"• **{title}** ({rating}⭐)")
            else:
                st.info(f"📊 **User {user_id}** hasn't rated any movies 4+ stars yet")

        with col2:
            # Show favorite genres
            favorite_genres = get_user_favorite_genres(user_id)
            if favorite_genres and favorite_genres[0] not in ["No highly rated movies found", "No genre data available"]:
                st.subheader(f"🎭 User {user_id}'s Favorite Genres")
                for genre in favorite_genres:
                    st.write(f"• {genre}")
            elif favorite_genres[0] == "No highly rated movies found":
                st.info("No highly rated movies to analyze genres from")

    if st.button("Get Recommendations", key="user_btn"):
        with st.spinner("Generating personalized picks..."):
            recs = get_hybrid_recommendations('user', user_id)
            st.subheader(f"🎯 Top recommendations for user **{user_id}**:")
            for i, rec in enumerate(recs, 1):
                st.write(f"{i}. {rec}")


st.markdown("---")
st.markdown("""
            This project was built with **Python**, **Streamlit**, **scikit-learn**, and **Surprise**\n 
            Dataset: The classic **MovieLens 100k** dataset from 1998 (~100,000 ratings from 943 users on 1,700 movies).
            """)
st.caption("Built by Aashil Hussain")