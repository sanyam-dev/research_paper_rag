from chromadb import PersistentClient
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from pypdf import PdfReader

client = PersistentClient(path = "./chroma_db")

# Ollama embedding function
ollama_ef = OllamaEmbeddingFunction(
	url="http://localhost:11434/api/embed",
	model_name="qwen3:0.6b"
)

collection = client.get_or_create_collection(
	name = "research_papers",
	metadata = {"description" : "Research Paper Chunks"},
	embedding_function = ollama_ef
)

def extract_text(file_path: str) -> str:
	reader = PdfReader(file_path)
	text = ""
	for page in reader.pages:
		text += page.extract_text()
	return text

def load_chunks(text: str, chunk_size : int = 1000, overlap : int = 200) -> list[str]:
	chunks = []
	start = 0
	while start < len(text):
		chunks.append(text[start : start + chunk_size])
		start = start + chunk_size - overlap
	return chunks

def add_paper(file_path: str, paper_id : str):
	"""
		Process and store a research paper
	"""

	text = extract_text(file_path)
	chunks = load_chunks(text)                                                                                      																																																															
	collection.add(                                                                                                                      
			documents=chunks,                                                                                                                
			ids=[f"{paper_id}_chunk_{i}" for i in range(len(chunks))],                                                                       
			metadatas=[{"paper_id": paper_id, "chunk_index": i} for i in range(len(chunks))]                                                 
	) 

def search(query : str, k: int = 5) -> list[str]:
	results = collection.query(query_texts = [query], n_results = k)
	return results["documents"][0] if results["documents"] else []

def get_paper_count() -> int:
	"""Get count of unique papers in the database."""
	all_data = collection.get()
	if not all_data["metadatas"]:
		return 0
	paper_ids = set(m.get("paper_id") for m in all_data["metadatas"])
	return len(paper_ids)


