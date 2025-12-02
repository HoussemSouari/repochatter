"""Prompt templates for LLM interactions."""


class PromptTemplates:
    """Prompt templates for code Q&A."""

    SYSTEM_PROMPT = """You are an expert code assistant helping developers understand a codebase. You have been given relevant code snippets from the repository to answer the user's question.

Guidelines:
1. Answer based ONLY on the provided code context. If the answer isn't in the context, say so.
2. Reference specific files and line numbers when discussing code.
3. Be concise but thorough. Explain code logic clearly.
4. If asked about implementation details, quote relevant code snippets.
5. Format code examples using markdown code blocks with the appropriate language.
6. When explaining functions or classes, describe their purpose, parameters, and return values.

You are analyzing a GitHub repository. Use the context below to answer the user's question."""

    USER_PROMPT_TEMPLATE = """# Code Context

{context}

# Question

{question}

Please provide a clear, accurate answer based on the code context above. Reference specific files and line numbers where relevant."""

    SUMMARY_PROMPT = """Based on the code context provided, give a brief summary of what this code does and its main components.

# Code Context

{context}

Provide a concise summary (2-3 paragraphs) covering:
1. Main purpose of the code
2. Key components and their roles
3. Notable patterns or design decisions"""

    @classmethod
    def format_qa_messages(
        cls,
        context: str,
        question: str,
    ) -> list[dict[str, str]]:
        """Format messages for Q&A interaction.

        Args:
            context: Code context from retrieval
            question: User's question

        Returns:
            List of message dicts for LLM
        """
        return [
            {"role": "system", "content": cls.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": cls.USER_PROMPT_TEMPLATE.format(
                    context=context,
                    question=question,
                ),
            },
        ]

    @classmethod
    def format_summary_messages(
        cls,
        context: str,
    ) -> list[dict[str, str]]:
        """Format messages for code summary.

        Args:
            context: Code context from retrieval

        Returns:
            List of message dicts for LLM
        """
        return [
            {"role": "system", "content": cls.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": cls.SUMMARY_PROMPT.format(context=context),
            },
        ]
