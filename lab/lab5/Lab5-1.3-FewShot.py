import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set the visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

user_input = """Q: Alice buys 2 pens. She buys 3 pencils. She buys 1 eraser. How many items does she have?
A: Let's think step by step.
1. Alice buys 2 pens. Total is 2.
2. She buys 3 pencils. 2 + 3 = 5.
3. She buys 1 eraser. 5 + 1 = 6.
Answer: 6

Q: Bob finds 5 rocks. He finds 2 sticks. He finds 1 shell. How many items does he have?
A: Let's think step by step.
1. Bob finds 5 rocks. Total is 5.
2. He finds 2 sticks. 5 + 2 = 7.
3. He finds 1 shell. 7 + 1 = 8.
Answer: 8

Q: John picks up 2 apples. He sees 3 oranges. He drops 1 apple. He buys 5 bananas. He eats 1 orange. How many pieces of fruit is he holding? Note that seeing an item does not mean pick up the item.
A: Let's think step by step.
"""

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
outputs = model.generate(**tokenized_chat, max_new_tokens=1024, do_sample=False, temperature=1.0, top_k=None, top_p=1.0) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
