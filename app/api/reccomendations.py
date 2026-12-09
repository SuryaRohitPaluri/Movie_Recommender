from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import List, Optional
from app.database import get_db, User, Movie, Rating
from app.ml.recommender import MovieRecommender
import logging

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])\
logger = logging.getLogger(__name__)

# Initialize recommender (loads model once)
recommender = MovieRecommender()
model_loaded = recommender.load_model()

if not model_loaded:
    logger.warning("No trained model found. Run 'python -m app.ml.recommender' first")


# GET: Get recommendations for a user
@router.get("/user/{user_id}")
def get_recommendations(
    user_id: int,
    n: int = 10,                        # Number of recommendations
    db: Session = Depends(get_db)
):
    """
    Get movie recommendations for a user
    - user_id: The user to recommend for
    - n: Number of recommendations (default 10, max 50)
    """
    # Validate n
    if n > 50:
        n = 50
    if n < 1:
        n = 1

    # Check user exists
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Check model is loaded
    if not model_loaded:
        # Fallback: return popular movies if no model
        logger.warning("Model not loaded, returning popular movies instead")
        return get_popular_fallback(n, db)

    try:
        # Get recommendations from ML model
        recommendations = recommender.get_recommendations(user_id, n)
        
        return {
            "user_id": user_id,
            "username": user.username,
            "recommendations": recommendations,
            "count": len(recommendations),
            "model": "collaborative_filtering"
        }
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}")
        # Fallback to popular movies
        return get_popular_fallback(n, db)


# GET: Get recommendations by genre preference
@router.get("/genre/{genre}")
def get_genre_recommendations(
    genre: str,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """Get top-rated movies in a specific genre"""
    from sqlalchemy import func

    results = db.query(
        Movie,
        func.avg(Rating.rating).label('avg_rating'),
        func.count(Rating.id).label('rating_count')
    ).join(Rating)\
     .filter(Movie.genres.ilike(f"%{genre}%"))\
     .group_by(Movie.id)\
     .having(func.count(Rating.id) >= 5)\
     .order_by(func.avg(Rating.rating).desc())\
     .limit(limit).all()

    recommendations = []
    for movie, avg_rating, count in results:
        recommendations.append({
            "movie_id": movie.id,
            "title": movie.title,
            "genres": movie.genres,
            "year": movie.year,
            "average_rating": round(avg_rating, 2),
            "rating_count": count
        })

    return {
        "genre": genre,
        "recommendations": recommendations,
        "count": len(recommendations)
    }


# GET: Get similar movies
@router.get("/similar/{movie_id}")
def get_similar_movies(
    movie_id: int,
    n: int = 5,
    db: Session = Depends(get_db)
):
    """Get movies similar to a given movie (same genres)"""
    
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")

    # Find movies with same genres
    genres = movie.genres.split("|")
                            
    similar = []
    for genre in genres:
        genre_movies = db.query(Movie)\
            .filter(Movie.genres.ilike(f"%{genre}%"))\
            .filter(Movie.id != movie_id)\
            .limit(n * 2).all()  # Get extra to deduplicate
        similar.extend(genre_movies)

    # Remove duplicates
    seen = set()
    unique_similar = []
    for m in similar:
        if m.id not in seen:
            seen.add(m.id)
            unique_similar.append({
                "movie_id": m.id,
                "title": m.title,
                "genres": m.genres,
                "year": m.year
            })
        if len(unique_similar) >= n:
            break

    return {
        "movie_id": movie_id,
        "movie_title": movie.title,
        "similar_movies": unique_similar
    }


# GET: Model status
@router.get("/model/status")
def get_model_status():
    """Check if ML model is loaded and ready"""
    return {
        "model_loaded": model_loaded,
        "model_type": "SVD Collaborative Filtering",
        "status": "ready" if model_loaded else "not_trained"
    }


# ─────────────────────────────────
# HELPER FUNCTION
# ─────────────────────────────────
def get_popular_fallback(n: int, db: Session):
    """Fallback: return popular movies if ML model isn't ready"""
    from sqlalchemy import func

    popular = db.query(
        Movie,
        func.avg(Rating.rating).label('avg_rating'),
        func.count(Rating.id).label('count')
    ).join(Rating).group_by(Movie.id)\
     .order_by(func.avg(Rating.rating).desc())\
     .limit(n).all()

    recommendations = []
    for movie, avg, count in popular:
        recommendations.append({
            "movie_id": movie.id,
            "title": movie.title,
            "genres": movie.genres,
            "predicted_rating": round(avg, 2)
        })

    return {
        "recommendations": recommendations,
        "count": len(recommendations),
        "model": "popular_fallback"  # Tells frontend it's using fallback
    }


