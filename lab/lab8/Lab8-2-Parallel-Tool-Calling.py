import json # JSON parser
import re # Regular expression
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer # import TextStreamer for streaming output

# Set th visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 

def execute_qwen_tool(llm_response, available_tools):
    # Qwen 2.5 usually wraps tool calls in <tool_call> tags or just outputs raw JSON
    # This regex finds the content between <tool_call> tags OR any JSON-like block
    json_pattern = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"
    
    # re.DOTALL ensures it matches across multiple lines
    all_matches = re.findall(json_pattern, llm_response, re.DOTALL)
    
    if not all_matches:
        return None

    results = []
    
    # Loop through every match found
    for json_str in all_matches:
        try:
            tool_data = json.loads(json_str.strip())
            func_name = tool_data.get("name")
            args = tool_data.get("arguments", {})

            if func_name in available_tools:
                print(f"--- Parallel Executing: {func_name}(**{args}) ---")
                output = available_tools[func_name](**args)
                results.append(f"Tool {func_name} output: {output}")
            else:
                results.append(f"Error: Tool '{func_name}' not found.")
                
        except json.JSONDecodeError:
            results.append("Error: Failed to parse a tool call JSON.")

    return "\n".join(results)

# Tool 1
def get_stock_price(symbol):
    # In a real app, you'd call an API here
    prices = {"AAPL": 150, "NVDA": 800, "TSLA": 200}
    return f"The price of {symbol} is ${prices.get(symbol.upper(), 'unknown')}."

# Tool 2
def convert_currency(amount, from_currency, to_currency):
    # Simulated exchange rates
    rates = {"USD_HKD": 7.8, "HKD_USD": 0.13}
    pair = f"{from_currency.upper()}_{to_currency.upper()}"
    rate = rates.get(pair, 1.0)
    return f"{amount} {from_currency} is equal to {amount * rate} {to_currency}."

# Tool 3
def get_company_info(symbol):
    info = {
        "NVDA": "Name: NVIDIA Corporation, HQ: Santa Clara, CA",
        "AAPL": "Name: Apple Inc , HQ: Cupertino, CA"
    }
    return info.get(symbol.upper(), "Company info not found.")

# Mapping for the execution engine
AVAILABLE_TOOLS = {
    "get_stock_price": get_stock_price,
    "convert_currency": convert_currency,
    "get_company_info": get_company_info
}

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# Download (if not downloaded yet) and load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
# Define the streamer from tokenizer
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# if GPU is available, then use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant.",
    },
]

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Ticker, e.g. AAPL"}
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "The amount to convert"},
                    "from_currency": {"type": "string", "description": "3-letter ISO code, e.g. USD"},
                    "to_currency": {"type": "string", "description": "3-letter ISO code, e.g. HKD"}
                },
                "required": ["amount", "from_currency", "to_currency"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_company_info",
            "description": "Get the company name and headquarters location of a company",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Ticker symbol, e.g. NVDA"}
                },
                "required": ["symbol"]
            }
        }
    }
]

# Set the history size limit to 5 message
history_size_limit = 10
# The initial prompt
user_input = input("You: ")
# Loop for multi-turn conversation until the user typed "\quit"
while user_input != "\\quit":
    # Append to AI response to the list "messages"
    messages.append({"role": "user", "content": user_input})
    tokenized_chat = tokenizer.apply_chat_template(
        messages, tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt", return_dict=True,
        tools=tools
    )
    tokenized_chat = tokenized_chat.to(device)
    # Pass our streamer to the parameter "streamer", it will automatically print the response in stream way.
    # So, we only need to print "Assistant: "
    print("Assistant:", end=" ")
    outputs = model.generate(**tokenized_chat, streamer=streamer, max_new_tokens=1024, do_sample=False, temperature=1.0, top_k=None, top_p=1.0) 
    # Get the input size
    input_length = tokenized_chat['input_ids'].shape[1]
    # Extract the output text start from input_length
    response = outputs[0][input_length:]
    # Decode only response and remove the special tokens
    generated_text = tokenizer.decode(response, skip_special_tokens=True)
    # Check for tools, and run it if tool calling is requested
    call_res = execute_qwen_tool(generated_text, AVAILABLE_TOOLS)
    if call_res is not None:
        print (call_res)
    # Append to AI response to the list "messages"
    messages.append({"role": "assistant", "content": generated_text});
    
    if len(messages) > history_size_limit:
        # Delete the oldest AI response
        del messages[2]
        # Delete the oldest user prompt
        del messages[1]
        
    user_input = input("You: ")
