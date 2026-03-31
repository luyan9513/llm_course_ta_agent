import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# SYSTEM SETUP & BASE MODEL LOADING (Similar to our previous lab examples)

# Set the visible gpu (change it depending on your devices)
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

# pip install gguf
folder = "my_finetuned_model_gguf"
gguf_filename = "qwen2.5-1.5b-instruct.Q4_K_M-fine-tuned.gguf"
print(f"Loading {gguf_filename}...")

tokenizer = AutoTokenizer.from_pretrained(folder, gguf_file=gguf_filename)
model = AutoModelForCausalLM.from_pretrained(folder, gguf_file=gguf_filename)
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def ask_model_with_streaming(messages):
    # The base generation function provided by the user.
    tokenized_chat = tokenizer.apply_chat_template(
        messages, tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt", return_dict=True,
    )
    tokenized_chat = tokenized_chat.to(device)
    
    print("Assistant:", end=" ")
    
    outputs = model.generate(
        **tokenized_chat, 
        streamer=streamer, 
        max_new_tokens=1024, 
        do_sample=False, 
        temperature=1.0, 
        top_k=None, 
        top_p=1.0
    ) 
    
    input_length = tokenized_chat['input_ids'].shape[1]
    response = outputs[0][input_length:]
    generated_text = tokenizer.decode(response, skip_special_tokens=True)
    
    return generated_text

messages = [
    {
        "role": "system",
        "content": "detailed thinking off",
    },
]

# Set the history size limit to 5 message
history_size_limit = 10
# The initial prompt
user_input = input("You: ")
# Loop for multi-turn conversation until the user typed "\quit"
while user_input != "\\quit":
    # Append to AI response to the list "messages"
    messages.append({"role": "user", "content": user_input})
    generated_text = ask_model_with_streaming(messages)
    # Append to AI response to the list "messages"
    messages.append({"role": "assistant", "content": generated_text});
    
    if len(messages) > history_size_limit:
        # Delete the oldest AI response
        del messages[2]
        # Delete the oldest user prompt
        del messages[1]
        
    user_input = input("You: ")
