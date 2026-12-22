"""Ask the analyst assistant a question.

    python3 scripts/ask.py "which tracks are flagged right now, and why?"

Needs ANTHROPIC_API_KEY in the environment, and the tracker service at
AIR_PICTURE_URL (default http://localhost:8001) for live questions.
"""
import sys

from air_picture.assistant import ask

question = " ".join(sys.argv[1:]) or "What is this system for, and what can't it do?"
print(f"Q: {question}\n")
result = ask(question, verbose=True)
print(f"\nA: {result['answer']}\n")
cites = result["citations"] or {}
print(f"cited: {', '.join(cites.get('cited', [])) or 'nothing'}")
if cites.get("unsupported"):
    print(f"WARNING, cited but never returned by a tool: {', '.join(cites['unsupported'])}")
u = result["usage"]
print(f"stop: {result['stop_reason']}, model: {result.get('model')}, tokens in/out: {u['input_tokens']}/{u['output_tokens']}")
