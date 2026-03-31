from Lab9_0_Text_Generation_Model import control_loop, ask_model_with_streaming

# LAB 1: REFLECTION & SELF-CORRECTION

def lab1_critic_loop(messages_input):
    # Make a copy of the message
    writer_messages = messages_input.copy() 
    print("\n--- [Writer Agent]: Drafting Initial Email ---")
    current_draft = ask_model_with_streaming(writer_messages)
    
    # Define the Critic Agent's Rules
    critic_sys_prompt = """You are a strict QA Reviewer. Review the email draft against this rubric:
    1. Must be professional.
    2. Must explicitly include salutation.
    3. Must explicitly include sign-off.
    4. Must NOT exceed 3 sentences.
    5. Ensure the sender's name and receiver's name are correct, and they are NOT placeholder.
    6. NO placeholder in the email body.
    7. MUST contain the exact phrase: "Thank you for your continued partnership".
    
    If it fails in ANY ONE of the above rules, output EXACTLY the word: FAIL, followed by the reason.
    If it passes ALL the rules above, output EXACTLY the word: PASS.
    """

    max_iterations = 3
    
    # The Autonomous Loop
    for i in range(max_iterations):
        print(f"\n--- [Critic Agent]: Reviewing Draft (Iteration {i+1}) ---")
        
        # Critic gets a fresh context window to evaluate the current draft
        critic_messages = [
            {"role": "system", "content": critic_sys_prompt},
            {"role": "user", "content": f"Review this draft according to the provided rules in the system prompt:\n{current_draft}"}
        ]
        evaluation = ask_model_with_streaming(critic_messages)
        
        if "PASS" in evaluation.upper():
            print("**Quality Check Passed** Final Approved Output reached.")
            break
        else:
            print("--Critic rejected the draft-- Sending feedback back to the Writer...")
            
            # Update the Writer's memory with its own draft and the Critic's feedback
            writer_messages.append({"role": "assistant", "content": current_draft})
            writer_messages.append({"role": "user", "content": f"The QA reviewer rejected the draft with this feedback: {evaluation}\n\nPlease rewrite the email to fix these issues."})
            
            print(f"\n--- [Writer Agent]: Rewriting Email ---")
            current_draft = ask_model_with_streaming(writer_messages)
    return current_draft

control_loop(
    lab1_critic_loop, 
    "You are a corporate email writer. Write a concise email based on the user's request. If you receive feedback, rewrite the email to fix the issues."
)
# Test Example: Write a short email to a client named Sarah confirming our meeting for next Tuesday.
