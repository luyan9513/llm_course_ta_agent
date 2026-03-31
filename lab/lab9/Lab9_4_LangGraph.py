import os
import torch
import json
import uuid
from typing import TypedDict
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import chromadb

# pip install langgraph
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver 

from Lab9_0_Text_Generation_Model import ask_model_with_streaming

print("\n" + "="*60)
print("CAPSTONE LAB: RAG + Multi-Agent + HITL Governance")
print("="*60)
    
#################
# SETUP KNOWLEDGE BASE (ChromaDB)
#################
chroma_client = chromadb.PersistentClient(path="./my_db")
collection_name = "product_knowledge"

collection = chroma_client.get_or_create_collection(name=collection_name)
# Mock data for the Researcher Agent to find
collection.add(
    documents=[
        "Our new software is called AgenticOS.", 
        "Key features of AgenticOS include LangGraph integration, Human-in-the-Loop safety, and local offline LLM support."
    ],
    metadatas=[{"doc": "product_name"}, {"doc": "features"}],
    ids=["1", "2"]
)

#################
# PART 3: LANGGRAPH NODES & STATE
#################

# Define the State
class AgentState(TypedDict):
    user_query: str
    research_data: str
    draft: str
    status: str

# Node 1: Researcher Agent
def researcher_node(state: AgentState) -> AgentState:
    print("\n--- [Node 1 Active]: Researcher Agent querying ChromaDB ---")
    results = collection.query(
        query_texts=[state["user_query"]],
        n_results=2
    )
    found_docs = " ".join(results["documents"][0])
    print(f"   -> Retrieved Context: {found_docs}")
    
    return {"research_data": found_docs}

# Node 2: Writer Agent
def writer_node(state: AgentState) -> AgentState:
    print("\n--- [Node 2 Active]: Writer Agent drafting content ---")
    
    writer_messages = [
        {"role": "system", "content": "You are a social media manager. Write an exciting 1-sentence tweet with hashtags based ONLY on the provided context."},
        {"role": "user", "content": f"Task: {state['user_query']}\nContext: {state['research_data']}"}
    ]
    
    draft_tweet = ask_model_with_streaming(writer_messages)
    return {"draft": draft_tweet, "status": "pending_approval"}

# Node 3: The Publishing Tool
def publish_node(state: AgentState) -> AgentState:
    print("\n--- [Node 3 Active]: Publisher Tool ---")
    
    if state.get("status") == "approved":
        print(f"**[API EXECUTED]: Successfully posted to Social Media!")
        return {"status": "published"}
    else:
        print("**[API BLOCKED]: Post aborted due to human rejection.")
        return {"status": "rejected"}

#################
# PART 4: COMPILE THE GRAPH WITH HITL
#################
print("\n--- Compiling LangGraph Workflow ---")
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("researcher", researcher_node)
workflow.add_node("writer", writer_node)
workflow.add_node("publisher", publish_node)

# Add Edges (Linear workflow)
workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", "publisher")
workflow.add_edge("publisher", END)

# Add Memory and Compile with HITL Pause
memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["publisher"]  # <--- The graph will hard-pause before this node
)

#################
# PART 5: EXECUTION
#################
# Test Example: Write a tweet announcing our new product and its features.
user_input = input("Enter your prompt: ")
while user_input != '\\quit':
    unique_id = str(uuid.uuid4())
    thread = {"configurable": {"thread_id": unique_id}}
    
    initial_state = {
        "user_query": user_input,
        "research_data": "",
        "draft": "",
        "status": ""
    }
    
    # --- PHASE 1: Autonomous Execution ---
    print("\n>>> Phase 1: Initiating Autonomous Graph...")
    # This will run Researcher -> Writer, then pause before Publisher
    app.invoke(initial_state, thread)
    
    # --- PHASE 2: Human-in-the-Loop ---
    print("\n" + "!"*60)
    print("**GRAPH PAUSED: HUMAN IN THE LOOP REQUIRED 🚨")
    
    current_state = app.get_state(thread).values
    print(f"\nThe AI used internal DB data: '{current_state['research_data']}'")
    print(f"To draft this tweet:\n\n\"{current_state['draft']}\"")
    print("!"*60)
    
    user_decision = input("\nDo you approve publishing this to the live internet? (Type 'approve' or 'reject'): ").strip().lower()
    if user_decision == 'approve':
        app.update_state(thread, {"status": "approved"})
    else:
        app.update_state(thread, {"status": "rejected"})
        
    # --- PHASE 3: Resume Graph ---
    print("\n>>> Phase 3: Resuming Graph Execution...")
    final_state = app.invoke(None, thread)

    print("\n**Final LangGraph State Dictionary:")
    print(json.dumps(final_state, indent=2))

    user_input = input("Enter your prompt: ")
