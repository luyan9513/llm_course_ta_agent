import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set th visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

messages = [
    {"role": "user", "content": "Give me a single word."},
]

tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
tokenized_chat = tokenized_chat.to(device)
outputs = model.generate(**tokenized_chat, max_new_tokens=200, do_sample=True, temperature=1) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
