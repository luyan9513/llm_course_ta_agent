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

user_input = """
I have a very dumb AI model (0.5B parameters).
I need it to read customer emails and extract intents into a specific JSON format.

Here is the Target JSON Schema I need:
[
  {
    "intent": "Billing" | "Technical Support" | "Feedback" | "General",
    "priority": "High" | "Medium" | "Low",
    "details": "string summary"
  }
]

Please write a robust **System Prompt** for this dumb model.
To ensure it follows instructions:
1. Define a clear Persona.
2. Provide 3 diverse Few-Shot examples mapping emails to this exact JSON schema.
3. Instruct the model to comprehensively read the customer's email, do not miss any complain.
4. Instruct the model to classify the user intent and mark the summary accurately and carefully.
5. Explicitly forbid conversational text (e.g., "Here is your JSON").
6. Use XML tags to separate the instructions.
7. Instruct the model to output using my target JSON Schema.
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
outputs = model.generate(**tokenized_chat, max_new_tokens=5000, do_sample=False, temperature=1.0, top_k=None, top_p=1.0) 

generated_text = tokenizer.decode(outputs[0])
print(generated_text)
