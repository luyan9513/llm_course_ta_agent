import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set the visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

user_input = "John picks up 2 apples. He sees 3 oranges. He drops 1 apple. He buys 5 bananas. He eats 1 orange. How many pieces of fruit is he holding? Note that seeing an item does not mean pick up the item."

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant.",
    },
    {"role": "user", "content": user_input},
]

tokenized_chat = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
tokenized_chat = tokenized_chat.to(device)
# When do_sample is set to False, it will not use the temperature, top_k, and top_p values
# The temperature, top_k, top_p settings here are set to avoid warnings.
outputs = model.generate(**tokenized_chat, max_new_tokens=5000, do_sample=False, temperature=1.0, top_k=None, top_p=1.0) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
