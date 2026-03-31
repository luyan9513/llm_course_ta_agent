import os
import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer # import TextIteratorStreamer instead of TextStreamer
from threading import Thread # We need Thread for stream output in streamlit

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(page_title="IS6620 Local Chatbot")
st.title("IS6620 Local Chatbot")

# ---------------------------------------------------------
# 2. CACHE THE MODEL LOADING
# ---------------------------------------------------------
# @st.cache_resource ensures the model is only loaded ONCE into memory.
# Without this, Streamlit will re-download/re-load the model every time the user types!
@st.cache_resource
def load_model():
    # Set visible GPU (change depending on devices, or comment out for CPU)
    os.environ["CUDA_VISIBLE_DEVICES"] = "6" 
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    return model, tokenizer, device

# Load the model (this will take a few seconds the first time, then stay in memory)
model, tokenizer, device = load_model()

# ---------------------------------------------------------
# 3. INITIALIZE SESSION STATE (MEMORY)
# ---------------------------------------------------------
# This is our Short-Term Buffer. It survives Streamlit re-runs.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]

# ---------------------------------------------------------
# 4. DRAW THE EXISTING CHAT HISTORY
# ---------------------------------------------------------
# We skip displaying the "system" prompt to the user
for msg in st.session_state.messages:
    if msg["role"] != "system":
        # Display the message using markdown format
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# ---------------------------------------------------------
# 5. CHAT INPUT & GENERATION
# ---------------------------------------------------------
user_input = st.chat_input("Type your message here...")
# The if condition is True when user_input is a non-empty string
if user_input:
    
    # A. Save user input to memory & display it
    st.session_state.messages.append({"role": "user", "content": user_input})
    # Display the user message
    with st.chat_message("user"):
        st.write(user_input)

    # B. Prepare the prompt for the model
    # Notice we pass the ENTIRE st.session_state.messages list here
    tokenized_chat = tokenizer.apply_chat_template(
        st.session_state.messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt", 
        return_dict=True
    ).to(device)

    # C. Setup the Streamer
    # skip_prompt=True automatically slices out the old history, leaving only new text!
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    # D. Define generation settings
    generation_kwargs = dict(
        **tokenized_chat,
        streamer=streamer,
        max_new_tokens=1024,
        do_sample=False,
        temperature=1.0,
    )

    # E. Run Generation in a Background Thread
    # This prevents the Streamlit UI from freezing while the model thinks
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # F. Stream the response to the UI
    with st.chat_message("assistant"):
        # st.write_stream listens to the streamer and types it out character-by-character
        full_response = st.write_stream(streamer)

    # G. Save the final complete AI response to memory
    st.session_state.messages.append({"role": "assistant", "content": full_response})
