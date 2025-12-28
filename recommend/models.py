"""
Recommendation models and data structures
"""
from typing import List, Optional
from pydantic import BaseModel

class Book(BaseModel):
    id: str
    title: str
    author: str
    description: Optional[str] = None
    genre: Optional[str] = None
    rating: Optional[float] = None

class User(BaseModel):
    id: str
    name: str
    preferences: Optional[List[str]] = None

class RecommendationRequest(BaseModel):
    user_id: str
    limit: int = 10

class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[Book]
    count: int

