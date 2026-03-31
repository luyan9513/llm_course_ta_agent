import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set the visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

user_input = """
Instruction: Extract the names and ages.
Constraints: Use the format Name: [NAME] | Age: [AGE]. For multiple entities, use comma to separate them. The age must be output in numeric form.

Input: "John is 40 years old."
Thought:
1. Identify entities: "John" (Name) | "40" (Age).
2. The instruction requires the age must in numeric form, the age "40" is already in numeric form.
3. Check format constraints: Must use pipes "|".
4. Construct string.
Output: Name: John | Age: 40

Input: "Alice is ten years old."
Thought:
1. Identify entities: "Alice" (Name) | "ten" (Age).
2. The instruction requires the age must in numeric form, the age "ten" has to be converted to "10".
3. Check format constraints: Must use pipes "|".
4. Construct string.
Output: Name: Alice | Age: 10

Input: "Denny is seven years old and Jessica is 15 years old"
Thought:
1. Identify entities: "Denny" (Name) | "seven" (Age), "Jessica" (Name) | "15" (Age).
2. The instruction requires the age must in numeric form, the age "five" has to be converted to "7", the age "15" is already in numeric form.
3. Check format constraints: Must use pipes "|".
4. Construct string.
Output: Name: Denny | Age: 7, Name: Jessica | Age: 15

Input: "Denny is 13 years old and Jessica is twelve years old"
Thought:
1. Identify entities: "Denny" (Name) | "13" (Age), "Jessica" (Name) | "twelve" (Age).
2. The instruction requires the age must in numeric form, the age "13" is already in numberic form, the age "twelve" has to be converted to "12".
3. Check format constraints: Must use pipes "|".
4. Construct string.
Output: Name: Denny | Age: 13, Name: Jessica | Age: 12

Input: "Sarah is twenty-five years old and Mike is 30 years old."
Thought:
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
