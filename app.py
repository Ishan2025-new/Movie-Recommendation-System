import difflib

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_data
def load_movie_data():
    movies_data = pd.read_csv("movies.csv")
    selected_features = ["genres", "keywords", "tagline", "cast", "director"]

    for feature in selected_features:
        movies_data[feature] = movies_data[feature].fillna("")

    movies_data["combined_features"] = (
        movies_data["genres"]
        + " "
        + movies_data["keywords"]
        + " "
        + movies_data["tagline"]
        + " "
        + movies_data["cast"]
        + " "
        + movies_data["director"]
    )

    vectorizer = TfidfVectorizer()
    feature_vectors = vectorizer.fit_transform(movies_data["combined_features"])
    similarity = cosine_similarity(feature_vectors)

    return movies_data, similarity


movies_data, similarity = load_movie_data()

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.write("Enter a movie name and get similar recommendations based on metadata.")

movie_name = st.text_input("Enter your favourite movie name")

if st.button("Get Recommendations"):
    if not movie_name.strip():
        st.warning("Please enter a movie name.")
    else:
        titles = movies_data["title"].tolist()
        close_match = difflib.get_close_matches(movie_name, titles, n=1, cutoff=0.6)

        if not close_match:
            st.error("No matching movie found. Please try another title.")
        else:
            close_match = close_match[0]
            movie_index = movies_data[movies_data["title"] == close_match].index[0]
            similarity_scores = list(enumerate(similarity[movie_index]))
            sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

            recommended_movies = []
            for movie in sorted_similar_movies[1:11]:
                index = movie[0]
                title = movies_data.iloc[index]["title"]
                recommended_movies.append(title)

            st.success(f"Showing recommendations for: {close_match}")
            if recommended_movies:
                st.write("### Recommended Movies")
                for i, title in enumerate(recommended_movies, start=1):
                    st.write(f"{i}. {title}")
            else:
                st.info("No recommendations available right now.")
