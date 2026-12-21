"""Point d'entrée HTTP et interface locale."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.service import Catalogue
from src.config import RACINE, charger_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.catalogue = Catalogue(charger_config())
    yield


app = FastAPI(title="Atlas · Recherche documentaire", version="2.0", lifespan=lifespan)
app.include_router(router)
app.mount("/assets", StaticFiles(directory=RACINE / "ui/assets"), name="assets")


@app.get("/", include_in_schema=False)
def accueil():
    return FileResponse(RACINE / "ui/index.html")
