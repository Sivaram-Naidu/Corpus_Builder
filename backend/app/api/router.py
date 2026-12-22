from fastapi import APIRouter

from app.api import curation, datasets, documents, jobs, llm, projects, synthetic, system, training

api_router = APIRouter(prefix="/api")
api_router.include_router(system.router)
api_router.include_router(projects.router)
api_router.include_router(jobs.router)
api_router.include_router(documents.router)
api_router.include_router(curation.router)
api_router.include_router(datasets.router)
api_router.include_router(synthetic.router)
api_router.include_router(llm.router)
api_router.include_router(training.router)
