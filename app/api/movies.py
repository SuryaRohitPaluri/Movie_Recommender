from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
from app.database import get_db, Movie

router = APIRouter(prefix="/api/movies", tags=["movies"])

# Pydantic models (what the API accepts/returns)
class MovieResponse(BaseModel):
    id: int
    title: str
    genres: str
    year: Optional[int]

    class Config:
        from_attributes = True  # Allows reading from SQLAlchemy models

# GET all movies (with search and filter)
@router.get("/", response_model=List[MovieResponse])
def get_movies(
    search: Optional[str] = None,       # Search by title
    genre: Optional[str] = None,        # Filter by genre
    skip: int = 0,                      # Pagination
    limit: int = 20,                    # How many to return
    db: Session = Depends(get_db)
):

    """
    Get list of movies
    - search: Search by movie title
    - genre: Filter by genre (Action, Comedy, Drama, etc.)
    - skip: Pagination offset
    - limit: Max results (default 20)
    """
    
    query = db.query(Movie)

    # Apply search filter
    if search:
        query = query.filter(Movie.title.ilike(f"%{search}%"))
        # ilike = case-insensitive LIKE

    # Apply genre filter
    if genre:
        query = query.filter(Movie.genres.ilike(f"%{genre}%"))

    # Apply pagination
    movies = query.offset(skip).limit(limit).all()
    return movies


# GET single movie by ID
@router.get("/{movie_id}", response_model=MovieResponse)
def get_movie(movie_id: int, db: Session = Depends(get_db)):
    """Get a specific movie by ID"""
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")
    return movie


# GET all available genres
@router.get("/genres/all")
def get_genres(db: Session = Depends(get_db)):
    """Get list of all unique genres"""
    movies = db.query(Movie).all()
    
    # Extract unique genres
    genres = set()
    for movie in movies:
        for genre in movie.genres.split("|"):
            genres.add(genre)
    
    return {"genres": sorted(list(genres))}


# GET popular movies (most rated)
@router.get("/popular/top")
def get_popular_movies(
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """Get most popular movies by number of ratings"""
    from app.database import Rating
    from sqlalchemy import func

    # Count ratings per movie, order by count
    popular = db.query(
        Movie,
        func.count(Rating.id).label('rating_count'),
        func.avg(Rating.rating).label('avg_rating')
    ).join(Rating).group_by(Movie.id)\
     .order_by(func.count(Rating.id).desc())\
     .limit(limit).all()

    result = []
    for movie, count, avg in popular:
        result.append({
            "id": movie.id,
            "title": movie.title,
            "genres": movie.genres,
            "year": movie.year,
            "rating_count": count,
            "average_rating": round(avg, 2)
        })

    return result
 

