import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import load_npz

@st.cache_resource
def load_artifacts():
    movies = pd.read_csv('models/movies.csv')
    cosine_sim = np.load('models/cosine_sim.npy')
    model = joblib.load('models/als_model.pkl')
    user_item = load_npz('models/user_item.npz')
    return movies, cosine_sim, model, user_item

movies, cosine_sim, model, user_item = load_artifacts()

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
    user_idx = user_id - 1
    recommendations = model.recommend(user_idx, user_item[user_idx], N=n)
    movie_ids = [idx + 1 for idx in recommendations[0]]
    return movies[movies['movie_id'].isin(movie_ids)]['title'].tolist()

def get_hybrid_recommendations(input_type, value, n=8):
    if input_type == 'movie':
        content_recs = get_content_recommendations(value, n=20)
        if "not found" in content_recs[0].lower():
            return content_recs
        hybrid_scores = []
        for title in content_recs:
            mid = movies[movies['title'] == title]['movie_id'].values[0]
            pred = model.user_factors[196 - 1] @ model.item_factors[mid - 1]
            hybrid_scores.append((title, pred))
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return [t[0] for t in hybrid_scores[:n]]
    elif input_type == 'user':
        return get_collaborative_recommendations(int(value), n=n)
    return ["Invalid input type"]

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("Hybrid Movie Recommendation System")
st.markdown("Content-based + Collaborative Filtering • MovieLens 100k dataset")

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
    user_id = st.number_input("Enter User ID (1–943):", min_value=1, max_value=943, value=196, step=1)
    if st.button("Get Recommendations", key="user_btn"):
        with st.spinner("Generating personalized picks..."):
            recs = get_hybrid_recommendations('user', user_id)
            st.subheader(f"Top recommendations for user **{user_id}**:")
            for i, rec in enumerate(recs, 1):
                st.write(f"{i}. {rec}")

st.markdown("---")
st.caption("Built with Streamlit")