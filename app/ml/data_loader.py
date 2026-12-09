# app/ml/data_loader.py
import pandas as pd
import requests
import zipfile
import os

def download_movielens_data():
    """Download MovieLens 100k dataset"""
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    
    print("Downloading MovieLens dataset...")
    response = requests.get(url)
    
    with open("data/ml-latest-small.zip", "wb") as f:
        f.write(response.content)
    
    # Extract
    with zipfile.ZipFile("data/ml-latest-small.zip", "r") as zip_ref:
        zip_ref.extractall("data/")
    
    print("Dataset downloaded!")

def load_movies():
    """Load movies data"""
    movies = pd.read_csv("data/ml-latest-small/movies.csv")
    return movies

def load_ratings():
    """Load ratings data"""
    ratings = pd.read_csv("data/ml-latest-small/ratings.csv")
    return ratings

if __name__ == "__main__":
    download_movielens_data()
    print("Movies:", load_movies().head())
    print("Ratings:", load_ratings().head())