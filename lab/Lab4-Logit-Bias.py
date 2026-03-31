import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set th visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

# Try models TinyLlama/TinyLlama-1.1B-Chat-v1.0 Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-1B-Instruct
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

user_input = "Hello, how are you today?"

messages = [
    {
        "role": "system",
        "content": "You are a sentiment classifier. You must classify the review as either 'Positive' or 'Negative'. Do not use any other words.",
    },
    {"role": "user", "content": user_input},
]

target_labels = ["Positive", "Negative"]
bias_map = {}

# Bias the EOS token (So it can stop!)
bias_map[(tokenizer.eos_token_id,)] = 100.0

for label in target_labels:
    # Encode the WHOLE label to find all its parts
    # e.g., "Technical Support" -> [123, 456, 789]
    token_ids = tokenizer.encode(label, add_special_tokens=False)
    
    # Add EVERY part to the bias map
    for tid in token_ids:
        bias_map[(tid,)] = 100.0

tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
tokenized_chat = tokenized_chat.to(device)
outputs = model.generate(**tokenized_chat, max_new_tokens=200, do_sample=True, temperature=0.8, sequence_bias=bias_map) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
