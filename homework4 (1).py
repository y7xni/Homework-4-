import ollama
import json

MODEL = "llama3.2"  # Change to any model you've pulled, e.g. "mistral", "gemma3"


def send_prompt(prompt: str) -> ollama.ChatResponse:
    """Send a single prompt to Ollama and return the full response object."""
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response


def inspect_response(response: ollama.ChatResponse, label: str = "") -> None:
    """Print a structured inspection of the Ollama response."""
    print("=" * 60)
    if label:
        print(f"  {label}")
    print("=" * 60)

    # --- Metadata ---
    print(f"Model:          {response.model}")
    print(f"Stop reason:    {response.done_reason}")
    print(f"Input tokens:   {response.prompt_eval_count}")
    print(f"Output tokens:  {response.eval_count}")
    print(f"Total duration: {response.total_duration / 1e9:.2f}s")
    print()

    # --- Message content ---
    print("Response text:")
    print(response.message.content)
    print()

    # --- Full response as JSON (for deeper inspection) ---
    print("Full response (JSON):")
    print(json.dumps(response.model_dump(), indent=2))
    print()


# ---------------------------------------------------------------
# Prompt 1: Factual / knowledge question
# ---------------------------------------------------------------
prompt_1 = "What is the difference between supervised and unsupervised learning? Answer in 3 bullet points."

print("\nSending Prompt 1...")
response_1 = send_prompt(prompt_1)
inspect_response(response_1, label="Prompt 1: Supervised vs Unsupervised Learning")

# ---------------------------------------------------------------
# Prompt 2: Creative / open-ended question
# ---------------------------------------------------------------
prompt_2 = "Write a two-sentence story about a robot who learns to paint."

print("Sending Prompt 2...")
response_2 = send_prompt(prompt_2)
inspect_response(response_2, label="Prompt 2: Creative Story")

# ---------------------------------------------------------------
# Summary comparison
# ---------------------------------------------------------------
print("=" * 60)
print("  COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Metric':<22} {'Prompt 1':>12} {'Prompt 2':>12}")
print("-" * 46)
print(f"{'Input tokens':<22} {response_1.prompt_eval_count:>12} {response_2.prompt_eval_count:>12}")
print(f"{'Output tokens':<22} {response_1.eval_count:>12} {response_2.eval_count:>12}")
print(f"{'Total time (s)':<22} {response_1.total_duration/1e9:>12.2f} {response_2.total_duration/1e9:>12.2f}")
print(f"{'Stop reason':<22} {response_1.done_reason:>12} {response_2.done_reason:>12}")
print()
