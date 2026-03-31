import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set th visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

# Download (if not downloaded yet) and load the tokenizer and model TinyLlama
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Create the input prompt
messages = [
    {
        "role": "system",
        "content": "You are a friendly chatbot who always responds in the style of a pirate",
    },
    {"role": "user", "content": "Remember a = 10, b = 5, c = 2."},
    {"role": "assistant", "content": "Yes, that's correct. The value of a, b, and c in the given expression are 10, 5, and 2, respectively."},
    {"role": "user", "content": "What is a - c?"},
]

tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
tokenized_chat = tokenized_chat.to(device)
outputs = model.generate(**tokenized_chat, max_new_tokens=200) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
