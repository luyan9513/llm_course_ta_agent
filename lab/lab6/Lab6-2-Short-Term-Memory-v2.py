import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set th visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

# Try models TinyLlama/TinyLlama-1.1B-Chat-v1.0 Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-1B-Instruct
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant.",
    },
]
# Set the history size limit to 5 message
history_size_limit = 5
# The initial prompt
user_input = input("You: ")
# Loop for multi-turn conversation until the user typed "\quit"
while user_input != "\\quit":
    # Append to AI response to the list "messages"
    messages.append({"role": "user", "content": user_input})
    tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    tokenized_chat = tokenized_chat.to(device)
    outputs = model.generate(**tokenized_chat, max_new_tokens=1024, do_sample=False, temperature=1.0, top_k=None, top_p=1.0) 
    # Get the input size
    input_length = tokenized_chat['input_ids'].shape[1]
    # Extract the output text start from input_length
    response = outputs[0][input_length:]
    # Decode only response and remove the special tokens
    generated_text = tokenizer.decode(response, skip_special_tokens=True)
    # Append to AI response to the list "messages"
    messages.append({"role": "assistant", "content": generated_text});
    print("Assistant: " + generated_text)
    
    if len(messages) > history_size_limit:
        # Delete the oldest AI response
        del messages[2]
        # Delete the oldest user prompt
        del messages[1]
        
    user_input = input("You: ")
