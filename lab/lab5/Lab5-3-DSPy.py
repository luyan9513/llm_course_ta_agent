import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import dspy
from dspy.evaluate import Evaluate
from dspy.teleprompt import BootstrapFewShot

# Set the visible gpu (change it depending on your devices)
# Nothing to change if you have no gpu
os.environ["CUDA_VISIBLE_DEVICES"] = "6" 


# 1. Define the Task Signature (The Logic)
class SentimentAnalysis(dspy.Signature):
    """Classify the sentiment of a movie review and explain why."""
    review = dspy.InputField(desc="The movie review text")
    sentiment = dspy.OutputField(desc="Positive or Negative")
    reasoning = dspy.OutputField(desc="Short explanation")

# 2. Define the Module (The Pipeline)
class SentimentModule(dspy.Module):
    def __init__(self):
        super().__init__()
        # ChainOfThought forces the model to think before answering
        self.prog = dspy.ChainOfThought(SentimentAnalysis)

    def forward(self, review):
        return self.prog(review=review)

def sentiment_match(example, pred, trace=None):
    return example.sentiment.lower() == pred.sentiment.lower()
    
# 3. Small Training Dataset (The Data)
trainset = [
    dspy.Example(review="This movie was a waste of time.", sentiment="Negative", reasoning="Reviewer expresses regret and boredom."),
    dspy.Example(review="I loved the acting, even if the plot was weak.", sentiment="Positive", reasoning="Acting quality outweighed plot issues."),
    dspy.Example(review="Not my cup of tea.", sentiment="Negative", reasoning="Idiom indicates dislike."),
    dspy.Example(review="I guess it was okay, if you like that sort of thing.", sentiment="Negative", reasoning="Passive indifference"),
    dspy.Example(review="Five stars for the soundtrack alone.", sentiment="Positive", reasoning="Music quality"),
    dspy.Example(review="I wanted to leave after 10 minutes.", sentiment="Negative", reasoning="Immediate dislike"),
    dspy.Example(review="Not the best, but definitely not the worst.", sentiment="Positive", reasoning="Mild approval"),
    dspy.Example(review="A triumphant return to form for the director.", sentiment="Positive", reasoning="Director's skill"),
    dspy.Example(review="Wait for it to come out on streaming.", sentiment="Negative", reasoning="Not worth theater price"),
    dspy.Example(review="I cried, I laughed, I cheered.", sentiment="Positive", reasoning="Emotional impact"),
    dspy.Example(review="Soulless cash grab.", sentiment="Negative", reasoning="Lack of artistic integrity"),
    dspy.Example(review="The trailer was better than the movie.", sentiment="Negative", reasoning="Disappointment"),
    dspy.Example(review="Instant cult classic.", sentiment="Positive", reasoning="Unique appeal"),
]

# Apply with_inputs to the whole list
trainset = [d.with_inputs('review') for d in trainset]

lm = dspy.LM(model="ollama_chat/qwen2.5:0.5b", api_base="http://localhost:11434", api_key="")
dspy.settings.configure(lm=lm)

# Compile!  
optimizer = BootstrapFewShot(metric=sentiment_match)
compiled_model_1 = optimizer.compile(SentimentModule(), trainset=trainset)

# Test it
print(compiled_model_1("The popcorn was the best part of the film."))

print("--- Model 1's Optimized Prompt ---")
compiled_model_1.inspect_history(n=1)
