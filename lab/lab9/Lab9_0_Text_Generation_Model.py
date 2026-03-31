import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# SYSTEM SETUP & BASE MODEL LOADING (Similar to our previous lab examples)

# Set the visible gpu (change it depending on your devices)
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"Loading {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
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
    
    print("\n[Agent is generating...]")
    print("Output:", end=" ")
    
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
    
    print ("\n[Generation complete.]\n")
    return generated_text

def control_loop(func, system_prompt):
    messages = [
        {
            "role": "system",
            "content": system_prompt,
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
        #generated_text = ask_model_with_streaming(messages)
        generated_text = func(messages)
        # Append to AI response to the list "messages"
        messages.append({"role": "assistant", "content": generated_text});
        
        if len(messages) > history_size_limit:
            # Delete the oldest AI response
            del messages[2]
            # Delete the oldest user prompt
            del messages[1]
            
        user_input = input("You: ")
