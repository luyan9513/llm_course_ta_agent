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
Email:
Subject: URGENT!! Issue with my account and also a compliment

Hi Support Team,

I'm writing because I'm really frustrated. My cloud storage bill for March was $500 but it should be $50. You guys charged me ten times the amount!! I need a refund immediately or I am canceling my subscription. My account ID is 8842-B.

On a separate note, I just wanted to say that your new mobile app UI looks fantastic. The dark mode is really sleek. Please pass my thanks to the design team.

Also, I'm trying to upload a large video file (4GB) but it keeps failing at 99%. Is there a server outage? I have a client presentation tomorrow so this is critical.

Thanks,
Denny

Question: Read this email and extract intents in the following JSON format.
[
  {
    "intent": "Billing" | "Technical Support" | "Feedback" | "General",
    "priority": "High" | "Medium" | "Low",
    "details": "string summary"
  }
]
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
