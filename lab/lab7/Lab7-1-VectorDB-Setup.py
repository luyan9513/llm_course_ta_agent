import chromadb # Installation: pip install chromadb

# ==========================================
# SETUP CHROMADB (The Vector Database)
# ==========================================
print("Setting up ChromaDB...")
chroma_client = chromadb.PersistentClient(path="./my_db")

# Create or load a persistent collection
collection = chroma_client.get_or_create_collection(name="corporate_knowledge")

# Add some data to our database
my_documents = [
    "To resolve VPN connection error 404 on Windows 11, restart the IPsec service and check your proxy settings.",
    "The company refund policy allows returns within 30 days of purchase. Customers must provide a valid receipt.",
    "Employees get 20 days of paid time off (PTO) per year. Unused days do not roll over to the next year.",
    "The cafeteria serves lunch from 11:30 AM to 1:30 PM. The daily special is usually pizza on Fridays.", 
    "To request a new laptop, you must fill out form IT-3442 and submit it to the helpdesk.",
    "Employees have 1.5 days of Paid Time Off (PTO) every month.",
    "The Q3 marketing budget was increased by 15%.",
]
# Be careful on the differences between .add and .upsert
collection.add(
    documents=my_documents,
    ids=["doc1", "doc2", "doc3", "doc4", "doc5", "doc6", "doc7"]
)

# You can check the VectorDB content
# print (collection.get(include=["documents"]))

# Loop for asking search query for testing purpose
user_input = input("Enter a Search Query: ")
while user_input != "\\quit":
    # Perform Vector Search in the VectorDB Collection
    RAG_results = collection.query(query_texts=[user_input], n_results=3)
    # You can append the result to the prompt for chatbot conversations as in-context learning (RAG)
    print (RAG_results) 
    user_input = input("Enter a Search Query: ")
