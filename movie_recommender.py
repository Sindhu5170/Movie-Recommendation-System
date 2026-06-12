import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Create dataset directly
data = {
    "title": [
        "Avengers", "Iron Man", "Batman", "Superman",
        "Titanic", "The Notebook", "La La Land",
        "Conjuring", "Insidious", "Annabelle",
        "Interstellar", "Inception", "Gravity"
    ],
    "genre": [
        "Action", "Action", "Action", "Action",
        "Romance", "Romance", "Romance",
        "Horror", "Horror", "Horror",
        "Sci-Fi", "Sci-Fi", "Sci-Fi"
    ]
}

movies = pd.DataFrame(data)

# Convert genres into vectors
cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies["genre"])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation function
def recommend(movie_name):

    movie_name = movie_name.lower()

    if movie_name not in movies["title"].str.lower().values:
        print("Movie not found!")
        return

    index = movies[movies["title"].str.lower() == movie_name].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    for i in scores[1:6]:
        print(movies.iloc[i[0]]["title"])

# User Input
movie = input("Enter Movie Name: ")

recommend(movie)
