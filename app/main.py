# Application entry point

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import transcribe
from app.routes import textTranscribe

app = FastAPI()

#CORS(for next js frontend)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000","https://voice-app-red.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def root():
    return {"status": "voice-service-backend running"}

#include routers
#handles the audio blob upload
app.include_router(transcribe.router)
#handles the text only upload
app.include_router(textTranscribe.router)