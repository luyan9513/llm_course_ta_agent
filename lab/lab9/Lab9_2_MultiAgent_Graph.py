# LAB 2: MULTI-AGENT STATE MACHINE
import chromadb
import json
from Lab9_0_Text_Generation_Model import ask_model_with_streaming

#################
# Setup ChromaDB
#################
chroma_client = chromadb.PersistentClient(path="./my_db")
collection_name = "company_policies_v2"

collection = chroma_client.get_or_create_collection(name=collection_name)
collection.add(
    documents=["The company Q3 revenue was $2.4 million.", "The new CEO is John Doe."],
    metadatas=[{"source": "q3_report"}, {"source": "hr_update"}],
    ids=["1", "2"]
)

#################
# Define the "State" (The shared dictionary passed between nodes)
#################
state = {
    "user_query": "Who is the new CEO and what was our Q3 revenue?",
    "research_data": "",
    "final_report": ""
}

#################
# Node 1: Researcher Agent (Python Logic instead of LLM for search)
#################
def researcher_node(current_state):
    print("\n[Node 1 Active]: Researcher Agent is querying ChromaDB...")
    results = collection.query(
        query_texts=[current_state["user_query"]],
        n_results=2
    )
    found_docs = " ".join(results["documents"][0])
    current_state["research_data"] = found_docs
    print(f"   -> Extracted Data: {found_docs}")
    return current_state

#################
# Node 2: Writer Agent (Uses the LLM)
#################
def writer_node(current_state):
    print("\n[Node 2 Active]: Writer Agent is drafting the report...")
    writer_messages = [
        {"role": "system", "content": "You are an executive assistant. Write a 1-sentence summary using ONLY the provided data."},
        {"role": "user", "content": f"User Query: {current_state['user_query']}\nData: {current_state['research_data']}"}
    ]
    
    draft = ask_model_with_streaming(writer_messages)
    current_state["final_report"] = draft
    return current_state

#################
# Execute the Graph (Sequential Topology)
#################
print("\n--- Executing Graph Workflow ---")
state = researcher_node(state)  # Pass state to Node 1
state = writer_node(state)      # Pass state to Node 2

print("\n**Final State Dictionary (What the computer sees):")
print(json.dumps(state, indent=2))
print(f"\n**Final Output to User:\n{state['final_report']}")
