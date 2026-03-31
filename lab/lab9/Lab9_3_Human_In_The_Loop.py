import json
from Lab9_0_Text_Generation_Model import control_loop, ask_model_with_streaming

def publish_post_to_twitter(post):
    # This is a fake function, 
    # implement the actual function to pubish post to twitter
    print("[Tool Execution]: Successfully posted to Twitter!")

def return_post_for_manual_review(post):
    # This is a fake function, 
    # implement the actual function to return the post draft for manual review
    print("[Agent]: Returning draft to the queue for manual review.")

# LAB 3: HUMAN-IN-THE-LOOP (HITL)
def lab3_human_in_the_loop(agent_messages):
    print("\n--- [Agent]: Thinking and drafting content ---")
    draft_tweet = ask_model_with_streaming(agent_messages)
    
    # The Shared State
    state = {
        "draft": draft_tweet,
        "status": "pending_approval"
    }
    
    # 2. The HITL Pause (The Gatekeeper)
    print("\n" + "!"*60)
    print("**HUMAN IN THE LOOP REQUIRED**")
    print(f"The Agent wants to publish this tweet:\n\n{state['draft']}")
    print("!"*60)
    
    # Wait for human input (Pauses Python execution)
    user_decision = input("\nDo you approve this action? (Type 'approve' or 'reject'): ").strip().lower()
    
    # 3. Graph Routing based on Human Input
    if user_decision == 'approve':
        state['status'] = "published"
        print("\n[Human approved]. Agent is executing the 'Publish' tool...")
        publish_post_to_twitter(state['draft'])
    else:
        state['status'] = "rejected"
        print("\n[Human rejected]. The graph execution has been halted.")
        return_post_for_manual_review(state['draft'])

    print("\nFinal State Update:")
    print(json.dumps(state, indent=2))
    return draft_tweet

control_loop(
    lab3_human_in_the_loop, 
    "You are a social media manager. Write an exciting short tweet with hashtags."
)
# Test example: Write a tweet announcing our new AI Agent product launch.
