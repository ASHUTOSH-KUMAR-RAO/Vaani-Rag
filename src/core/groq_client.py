"""
Vaani RAG — Groq Client
Groq API ka wrapper hai ye file.

Kyun Groq?
- Sabse fast LLM inference available hai
- Voice agent ke liye speed critical hai
- Free tier available hai
- LLaMA3-70b model powerful + fast dono hai
"""

import os
from dataclasses import dataclass
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage
from src.utils.logger import logger


@dataclass
class GroqResponse:
    """
    Groq API ka structured response.
    Answer ke saath metadata bhi store hota hai.
    """
    answer: str
    model: str
    language: str
    confidence_score: float
    source_found: bool


class GroqClient:
    """
    Groq API ke saath interact karta hai.

    Ye file 2 kaam karti hai:
    1. LLM instance create karna (TreeBuilder ke liye)
    2. RAG query answer karna (user questions ke liye)
    """

    # Supported Groq models
    AVAILABLE_MODELS = {
        "llama3-70b-8192": "LLaMA3 70B (Best Quality)",
        "llama3-8b-8192": "LLaMA3 8B (Fastest)",
        "mixtral-8x7b-32768": "Mixtral 8x7B (Long Context)",
    }

    def __init__(self) -> None:
        """
        GroqClient initialize karo.
        API key environment variable se load hoti hai.
        """
        self.api_key = os.getenv("GROQ_API_KEY")
        self.model_name = os.getenv("GROQ_MODEL", "llama3-70b-8192")
        self.max_tokens = int(os.getenv("MAX_TOKENS", "1024"))
        self.temperature = float(os.getenv("TEMPERATURE", "0.1"))

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found! "
                "Please add it to your .env file."
            )

        logger.info(f"GroqClient initialized with model: {self.model_name}")

    def get_llm(self) -> ChatGroq:
        """
        LangChain compatible LLM instance return karo.
        TreeBuilder aur RAGPipeline dono ye use karte hain.

        Returns:
            ChatGroq instance
        """
        return ChatGroq(
            api_key=self.api_key,
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

    def answer_from_tree(
        self,
        question: str,
        tree_context: str,
        document_summary: str,
        language_instruction: str,
    ) -> GroqResponse:
        """
        Tree context use karke user ka question answer karo.

        Args:
            question: User ka question
            tree_context: Relevant tree nodes ka content
            document_summary: Document ka overall summary
            language_instruction: Kis language mein answer dena hai

        Returns:
            GroqResponse — answer + metadata
        """
        logger.info(f"Answering question: '{question[:50]}...'")

        # System prompt — LLM ko instructions
        system_prompt = f"""You are Vaani, a helpful multilingual voice assistant.
You answer questions based ONLY on the provided document context.

Important rules:
1. Answer ONLY from the given context
2. If the answer is not in the context, say exactly:
   "This information is not available in the provided document."
3. Be concise and clear
4. {language_instruction}

Document Overview:
{document_summary}
"""

        # User prompt — context + question
        user_prompt = f"""Document Context:
{tree_context}

Question: {question}

Answer the question based strictly on the context above."""

        try:
            llm = self.get_llm()

            response = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            answer = response.content.strip()

            # Check karo ki answer context se aaya ya nahi
            source_found = "not available in the provided document" not in answer.lower()

            # Confidence score calculate karo
            confidence = self._calculate_confidence(
                answer=answer,
                context=tree_context,
                source_found=source_found,
            )

            logger.success(
                f"Answer generated — "
                f"confidence: {confidence:.2f}, "
                f"source_found: {source_found}"
            )

            return GroqResponse(
                answer=answer,
                model=self.model_name,
                language=language_instruction,
                confidence_score=confidence,
                source_found=source_found,
            )

        except Exception as e:
            logger.error(f"Groq API call failed: {e}")
            raise

    def _calculate_confidence(
        self,
        answer: str,
        context: str,
        source_found: bool,
    ) -> float:
        """
        Answer ka confidence score calculate karo (0.0 to 1.0).

        Logic:
        - Source nahi mila → low confidence
        - Answer bahut short hai → medium confidence
        - Answer context ke words match karte hain → high confidence
        """
        if not source_found:
            return 0.1

        if len(answer.split()) < 5:
            return 0.4

        # Context aur answer ke common words check karo
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())

        if not context_words:
            return 0.5

        overlap = len(answer_words.intersection(context_words))
        overlap_ratio = overlap / len(answer_words)

        # Score calculate karo
        if overlap_ratio > 0.5:
            score = 0.9
        elif overlap_ratio > 0.3:
            score = 0.75
        elif overlap_ratio > 0.1:
            score = 0.6
        else:
            score = 0.4

        return round(score, 2)

    def get_model_info(self) -> dict:
        """
        Current model ki info return karo.
        UI mein show hogi ye information.
        """
        return {
            "model": self.model_name,
            "display_name": self.AVAILABLE_MODELS.get(
                self.model_name,
                self.model_name
            ),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }


__all__ = ["GroqClient", "GroqResponse"]
