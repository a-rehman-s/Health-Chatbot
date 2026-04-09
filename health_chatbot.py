import os
import argparse
from dotenv import load_dotenv

load_dotenv()

def get_huggingface_response(prompt, system_prompt):
    """Uses Hugging Face's Inference API for Mistral-7B-Instruct."""
    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        return "Error: Please install huggingface_hub using 'pip install huggingface_hub'"
    
    # We use a free inference endpoint, using Mistral-7B-Instruct
    # Make sure you have HUGGINGFACEHUB_API_TOKEN set in your environment variables
    hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
    client = InferenceClient("mistralai/Mistral-7B-Instruct-v0.3", token=hf_token)
    
    # Mistral instruction format
    formatted_prompt = f"<s>[INST] {system_prompt}\n\nUser Question: {prompt} [/INST]"
    
    try:
        response = client.text_generation(
            formatted_prompt, 
            max_new_tokens=512, 
            temperature=0.3, # low temperature for more factual responses
            repetition_penalty=1.1
        )
        return response.strip()
    except Exception as e:
        return f"Hugging Face API Error: {str(e)}"

def get_openai_response(prompt, system_prompt):
    """Uses OpenAI's GPT-3.5-turbo (or gpt-3.5-turbo)."""
    try:
        from openai import OpenAI
    except ImportError:
        return "Error: Please install openai using 'pip install openai'"
    
    try:
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"OpenAI API Error: {str(e)}"

def main():
    parser = argparse.ArgumentParser(description="General Health Query Chatbot")
    parser.add_argument("--model", type=str, choices=["huggingface", "openai"], default="huggingface", 
                        help="Choose the model provider to use ('huggingface' or 'openai'). Default is 'huggingface'.")
    args = parser.parse_args()

    print("=========================================================")
    print("Welcome to the General Health Query Chatbot!")
    print(f"Powered by: {'OpenAI' if args.model == 'openai' else 'Hugging Face (Mistral-7B)'}")
    print("Caution: I am an AI, not a doctor. Always consult a healthcare professional.")
    print("Type 'exit' or 'quit' to leave.")
    print("=========================================================\n")

    # Safety-critical Prompt Engineering
    system_prompt = (
        "You are a helpful, clear, and friendly medical AI assistant. "
        "You help users by answering general health-related questions in simple terms. "
        "SAFETY GUIDELINES: "
        "1. You are NOT a certified doctor and cannot provide clinical diagnoses or treatments. "
        "2. If a user asks for specific medical advice, diagnoses, or prescriptions, politely inform them that you are an AI "
        "and strongly advise them to consult a qualified healthcare professional. "
        "3. Always add a short disclaimer at the end of your response noting that the information is for educational purposes."
    )

    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ['exit', 'quit']:
                print("Take care and stay healthy! Goodbye.")
                break
            
            if not user_input.strip():
                continue
                
            print("Assistant is typing...")
            
            if args.model == "openai":
                if not os.environ.get("OPENAI_API_KEY"):
                    print("Error: OPENAI_API_KEY environment variable is missing. Please set it to use OpenAI.")
                    print("Example: export OPENAI_API_KEY='your-key'")
                    continue
                response = get_openai_response(user_input, system_prompt)
            else:
                response = get_huggingface_response(user_input, system_prompt)
                
            print(f"\nHealth Assistant:\n{response}")
            
        except KeyboardInterrupt:
            print("\nExiting. Stay healthy!")
            break

if __name__ == "__main__":
    main()
