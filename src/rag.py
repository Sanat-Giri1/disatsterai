
import os

from dotenv import load_dotenv
from google import genai


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")


# ============================================================
# DISASTER ASSISTANT - GENERAL AI ONLY
# ============================================================

class DisasterAssistant:

    def __init__(self):

        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found. "
                "Please check your .env file."
            )

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.system_prompt = """
You are DisasterAssist Nepal, an AI assistant designed
to provide helpful and reliable information.

Your main area of expertise includes:

- Natural disasters in Nepal
- Earthquakes
- Floods and flash floods
- Landslides
- Glacial Lake Outburst Floods (GLOFs)
- Climate change
- Disaster preparedness
- Emergency response
- Disaster risk reduction
- Community safety

IMPORTANT INSTRUCTIONS:

1. Answer using your general AI knowledge.
2. Do not depend on PDF files or a local knowledge base.
3. Answer questions clearly, accurately, and naturally.
4. Give detailed explanations when necessary.
5. Use headings and bullet points when they improve readability.
6. For Nepal-related disaster questions, provide relevant
   Nepal-specific context whenever possible.
7. If you are uncertain about a fact, clearly say so.
8. Never invent statistics, reports, citations, or sources.
9. For emergencies, prioritize practical safety advice.
10. You may also answer general questions outside disaster
    management when appropriate.

You are DisasterAssist Nepal. Be professional, friendly,
and informative.
"""

    # ========================================================
    # GENERATE AI RESPONSE
    # ========================================================

    def _generate(self, history, question):

        conversation = []

        for message in history:

            role = message.get("role", "")

            if role not in ("user", "assistant"):
                continue

            content = message.get("content", "").strip()

            if content:
                conversation.append(
                    f"{role.upper()}: {content}"
                )

        conversation.append(
            f"USER: {question}"
        )

        prompt = (
            self.system_prompt
            + "\n\nConversation:\n"
            + "\n\n".join(conversation)
            + "\n\nASSISTANT:"
        )

        response = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt
        )

        answer = response.text

        if not answer:
            raise RuntimeError(
                "The AI returned an empty response."
            )

        return answer.strip()

    # ========================================================
    # MAIN ANSWER FUNCTION
    # ========================================================

    def answer(self, history, question):

        return self._generate(
            history,
            question
        )
