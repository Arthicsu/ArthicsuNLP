from fastapi import APIRouter
from .routers import nlp_router

router = APIRouter()

router.include_router(nlp_router.router)