from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import shutil
import os
import logging
from main import run_query, clear_history, upload_paper
from vector_store import get_paper_count


# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI(
	title="Research Paper RAG API",
	description="API for querying research papers using RAG",
	version="1.0.0"
)

# Directory for uploaded files
UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Request/Response models
class QueryRequest(BaseModel):
	query: str

class QueryResponse(BaseModel):
	answer: str

class UploadResponse(BaseModel):
	message: str
	paper_id: str

class MessageResponse(BaseModel):
	message: str


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), filename: str = None):
	"""Upload a PDF research paper to the database."""
	if not file.filename.endswith(".pdf"):
		raise HTTPException(status_code=400, detail="Only PDF files are allowed")

	# Use provided filename or original filename
	save_filename = filename if filename else file.filename
	if not save_filename.endswith(".pdf"):
		save_filename += ".pdf"

	# Generate paper_id from counter
	paper_id = f"paper_{get_paper_count() + 1}"

	# Save file
	file_path = os.path.join(UPLOAD_DIR, save_filename)
	with open(file_path, "wb") as buffer:
		shutil.copyfileobj(file.file, buffer)

	# Process and add to vector store
	try:
		result = upload_paper(file_path, paper_id)
		return UploadResponse(message=result, paper_id=paper_id)
	except Exception as e:
		raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_paper(request: QueryRequest):
	"""Query the uploaded research papers."""
	if not request.query.strip():
		raise HTTPException(status_code=400, detail="Query cannot be empty")

	answer = run_query(request.query)
	return QueryResponse(answer=answer)


@app.post("/clear", response_model=MessageResponse)
async def clear_chat():
	"""Clear conversation history for a new session."""
	clear_history()
	return MessageResponse(message="Conversation history cleared")


@app.get("/health")
async def health_check():
	"""Health check endpoint."""
	return {"status": "healthy"}


if __name__ == "__main__":
	import uvicorn
	uvicorn.run(app, host="0.0.0.0", port=8000)
