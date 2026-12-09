# app/ml/recommender.py
import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader
from app.database import SessionLocal, Rating, Movie
import pickle
import os

class MovieRecommender:
    def __init__(self):
        self.model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
        self.model_path = "app/ml/model.pkl"

    def load_data(self):
        """Load ratings from database"""
        db = SessionLocal()

        ratings = db.query(Rating).all()
        data = [{
            'user_id': r.user_id,
            'movie_id': r.movie_id,
            'rating': r.rating
        } for r in ratings]

        db.close()
        return pd.DataFrame(data)

    def train(self):
        """Train the recommendation model"""
        print("Loading data...")
        ratings_df = self.load_data()

        if ratings_df.empty:
            raise ValueError("No ratings found in database. Import data first.")

        # Prepare data for Surprise library
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(
            ratings_df[['user_id', 'movie_id', 'rating']],
            reader
        )

        print("Training model...")
        trainset = data.build_full_trainset()
        self.model.fit(trainset)

        # Save model
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"Model trained and saved to {self.model_path}")

    def load_model(self):
        """Load trained model. Returns True if successful."""
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            return True
        return False

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a user-movie pair"""
        prediction = self.model.predict(user_id, movie_id)
        return prediction.est

    def get_recommendations(self, user_id: int, n: int = 10):
        """Get top N movie recommendations for a user"""
        db = SessionLocal()

        # Get all movies
        all_movies = db.query(Movie).all()

        # Get movies user has already rated (skip these)
        user_ratings = db.query(Rating).filter(Rating.user_id == user_id).all()
        rated_movie_ids = {r.movie_id for r in user_ratings}

        # Predict ratings for unrated movies
        predictions = []
        for movie in all_movies:
            if movie.id not in rated_movie_ids:
                pred_rating = self.predict_rating(user_id, movie.id)
                predictions.append({
                    'movie_id': movie.id,
                    'title': movie.title,
                    'genres': movie.genres,
                    'predicted_rating': pred_rating
                })

        # Sort by predicted rating, highest first
        predictions.sort(key=lambda x: x['predicted_rating'], reverse=True)

        db.close()
        return predictions[:n]


# Train model when this script is run directly
if __name__ == "__main__":
    recommender = MovieRecommender()
    recommender.train()

