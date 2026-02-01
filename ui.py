import streamlit as st
import os
from main import run_query, clear_history, upload_paper
from vector_store import get_paper_count

# Page config
st.set_page_config(
	page_title="Research Paper RAG",
	page_icon="📚",
	layout="wide"
)

# Directory for uploaded files
UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize session state
if "messages" not in st.session_state:
	st.session_state.messages = []

# Header
st.title("📚 Research Paper RAG")
st.markdown("Upload research papers and ask questions about them.")

# Sidebar for file upload
with st.sidebar:
	st.header("Upload Paper")

	uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
	filename = st.text_input("Filename (optional)", placeholder="my_research_paper")

	if st.button("Upload", type="primary"):
		if uploaded_file:
			# Use provided filename or original
			save_filename = filename if filename else uploaded_file.name
			if not save_filename.endswith(".pdf"):
				save_filename += ".pdf"

			# Generate paper_id from counter
			paper_id = f"paper_{get_paper_count() + 1}"

			# Save file
			file_path = os.path.join(UPLOAD_DIR, save_filename)
			with open(file_path, "wb") as f:
				f.write(uploaded_file.getbuffer())

			# Process
			with st.spinner("Processing paper..."):
				result = upload_paper(file_path, paper_id)
			st.success(f"{result} (ID: {paper_id})")
		else:
			st.error("Please select a file first")

	st.divider()

	if st.button("Clear Chat History"):
		clear_history()
		st.session_state.messages = []
		st.success("Chat history cleared")

# Display chat messages
for message in st.session_state.messages:
	with st.chat_message(message["role"]):
		st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the paper..."):
	# Add user message
	st.session_state.messages.append({"role": "user", "content": prompt})
	with st.chat_message("user"):
		st.markdown(prompt)

	# Get response
	with st.chat_message("assistant"):
		with st.spinner("Thinking..."):
			response = run_query(prompt)
		st.markdown(response)

	# Add assistant message
	st.session_state.messages.append({"role": "assistant", "content": response})
