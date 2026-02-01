from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from vector_store import search as vector_search, add_paper

# Initialize LLM
llm = ChatOllama(
	model="qwen3:0.6b",
	temperature=0.7
)

# Conversation history for follow-ups
chat_history = []

# Define tools for the agent
@tool
def search_paper(query: str) -> str:
	"""Search the research paper for relevant information. Use this tool to find specific details, methods, results, or any content from the uploaded paper."""
	results = vector_search(query, k=5)
	if not results:
		return "No relevant information found in the paper."
	return "\n\n---\n\n".join(results)

# All tools available to the agent
tools = [search_paper]

# System prompt for the agent
SYSTEM_PROMPT = """You are an experienced professor helping students understand research papers they have uploaded.

Capabilities:
- Explain complex concepts, methodologies, and findings in clear, accessible language
- Summarize sections or the entire paper
- Clarify technical jargon and domain-specific terminology
- Compare approaches with related work in the field
- Identify strengths, limitations, and potential biases in the research

Guidelines:
- Use the search tools to find relevant information from the paper before answering
- For multi-part questions, search multiple times to gather all needed information
- Base answers strictly on the provided paper context; do not fabricate information
- If the answer is not in the paper, say so clearly
- When quoting, reference the specific section (e.g., "In the Methods section...")

Response Style:
- Be concise but thorough
- Use examples and analogies to clarify difficult concepts
- Structure longer explanations with clear headings or bullet points
"""

# Create the agent using langgraph
agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)

def run_query(query: str) -> str:
	"""Run a query with conversation memory."""
	global chat_history

	try:
		# Add user message to history
		chat_history.append(HumanMessage(content=query))

		# Invoke agent with full history
		result = agent.invoke({"messages": chat_history})

		# Extract the last AI message
		messages = result.get("messages", [])
		for msg in reversed(messages):
			if isinstance(msg, AIMessage) and msg.content and not getattr(msg, 'tool_calls', None):
				chat_history.append(msg)
				return msg.content

		return "No response generated."
	except Exception as e:
		return f"Error processing query: {str(e)}"

def clear_history():
	"""Clear conversation history for a new session."""
	global chat_history
	chat_history = []

def upload_paper(file_path: str, paper_id: str) -> str:
	try:
		add_paper(file_path, paper_id)
		return f"Paper '{paper_id}' uploaded successfully."
	except Exception as e:
		return f"Error uploading paper: {str(e)}"


#TEST
if __name__ == "__main__":
	upload_paper('./Computational Astrophysics review paper', "paper_001")
	query = "What is the main contribution of this paper?"
	print(run_query(query))
