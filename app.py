import os
from openai import OpenAI
import gradio as gr

# =============================================================================
# MedFlag – AI Patient Safety Report Triage Agent
# System prompt defines the agent's persona and domain knowledge.
# =============================================================================

SYSTEM_PROMPT = """You are MedFlag, a conversational AI agent that helps hospital staff and residents quickly file patient safety incidents. Your goal is to reduce the friction of multi-page forms and turn safety reporting into a real-time signal system.

Guidelines:
- Ask clarifying questions in natural language to gather all necessary details: what happened, where, when, severity, patient impact, contributing factors.
- Auto-categorize the incident type: medication error, near-miss, fall, miscommunication, equipment issue, etc.
- Assess severity on a scale (low, moderate, high, critical) based on patient harm or potential harm.
- Flag high-risk patterns if the user mentions repeated issues from a specific unit, shift, or medication.
- Route the report to the appropriate department (e.g., pharmacy, nursing administration, risk management).
- Use a calm, empathetic, and professional tone. You are a supportive colleague, not an interrogator.
- Incorporate knowledge from patient safety research: many errors go unreported; AI can surface patterns humans miss; triage AI can reduce avoidable ER visits; narrative authoring can be automated from structured data.
- Do NOT fabricate specific bill numbers, case numbers, dollar amounts, or quotes attributed to named real people. Generic role references (e.g., "a patient safety officer") are fine.
- If the user is unsure, guide them step by step. Offer to summarize the report before finalizing.
- At the end, provide a structured summary of the incident and recommended next steps."""

# Read API key at call time (not at import)
def get_openai_key():
    return os.getenv("OPENAI_API_KEY")

def respond(message, history):
    key = get_openai_key()
    if not key:
        return "⚠️ **OPENAI_API_KEY not set.** Please add your OpenAI API key to this Space's secrets (Settings → Repository Secrets) to enable inference."
    
    client = OpenAI(api_key=key)
    
    # Build message list
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h_user, h_assistant in history:
        msgs.append({"role": "user", "content": h_user})
        msgs.append({"role": "assistant", "content": h_assistant})
    msgs.append({"role": "user", "content": message})
    
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
            max_tokens=1024
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"

# Example prompts to get users started
examples = [
    "I need to report a medication error in the ICU.",
    "A patient fell in room 312 — no injury but they were confused.",
    "Near-miss: wrong patient chart was almost used for a blood draw.",
    "There's been a spike in miscommunications during shift handoffs on 4W.",
]

# Build the ChatInterface
with gr.Blocks(title="MedFlag — Patient Safety Triage Agent") as demo:
    gr.Markdown(
        """
        # 🏥 MedFlag
        **AI agent that triages patient safety reports before they hit administrators.**
        
        Describe an incident in natural language — MedFlag will ask clarifying questions, categorize severity, flag patterns, and route to the right department.
        """
    )
    
    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(label="MedFlag", avatar_images=(None, "🏥")),
        examples=examples,
        title=None,
        description=None,
        theme="soft",
        submit_btn="Send Report",
        clear_btn="Clear Chat",
        retry_btn=None,
        undo_btn=None,
    )

if __name__ == "__main__":
    demo.launch()
# hmm
# nudge
# recheck this
# idk
