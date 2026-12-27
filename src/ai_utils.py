"""OpenAI Commit Message Summarizer Module

This module provides a function to summarize an author's software development
contributions based on their Git commit messages using the OpenAI API.

"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import BadRequestError

# Models that rejected a custom temperature value (e.g. models that only
# support the default sampling temperature).
_TEMPERATURE_SUPPORTED: dict[str, bool] = {}


def _create_model(api_key: str, ai_model: str) -> ChatOpenAI:
    """Create the chat model, omitting temperature when unsupported."""
    if _TEMPERATURE_SUPPORTED.get(ai_model, True):
        return ChatOpenAI(model=ai_model, temperature=0.2, api_key=api_key)
    return ChatOpenAI(model=ai_model, api_key=api_key)


def _is_temperature_error(error: BadRequestError) -> bool:
    """Return True when *error* reports an unsupported temperature."""
    return 'temperature' in str(error).lower()


def summarize_commit_messages(api_key: str, commit_messages_string: str,
                              n_months: int, author_name: str, ai_model: str) -> str:
    """Summarizes a string of commit messages using OpenAI's API.

    Args:
        api_key (str): Your OpenAI API key.
        commit_messages_string (str): A string containing all commit messages from an author.
        n_months (int): The period in months for which the commits were made.
        author_name (str): The author of commit message.

    Returns:
        str: A summary of the author's contributions based on the commit messages.

    """
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(
                content=(
                    'You are a Technical Lead creating executive summaries of engineering contributions. '
                    'Your goal is to produce a strict, factual, and concise report of the work done.\n\n'
                    '### STYLE GUIDELINES:\n'
                    "1. **Tone:** Clinical and technical. No fluff, no adjectives "
                    "describing effort (e.g., remove words like 'meticulous', "
                    "'significant', 'comprehensive', 'showcasing').\n"
                    "2. **Structure:** Use active verbs to start sentences "
                    "(e.g., 'Updated', 'Fixed', 'Refactored').\n"
                    f"3. **Identity:** Refer to the author ONLY as '{author_name}'. "
                    "Do not use ANY pronouns (he, she, they, their, his). "
                    "If a reference is needed, repeat the name or rephrase "
                    "the sentence to be passive.\n"
                    "4. **Content:** Focus strictly on the *what* and *why* "
                    "(technical changes and business value). Do not describe "
                    "the *how* (e.g., do not mention 'instructions were "
                    "included' unless it is a documentation task).\n"
                )
            ),
            HumanMessage(
                content=(
                    f"Author: {author_name}\n"
                    f"Timeframe: {n_months} months\n"
                    'Task: Summarize the following commit messages into a concise technical paragraph (max 4 sentences).\n\n'
                    f"Commit Messages:\n---\n{commit_messages_string}\n---"
                )
            ),
        ],
    )

    # Create a chain from the prompt and the model
    chain = prompt | _create_model(api_key, ai_model)

    # Invoke the chain with the formatted input
    inputs = {
        'author_name': author_name,
        'n_months': n_months,
        'commit_messages_string': commit_messages_string,
    }
    try:
        try:
            response = chain.invoke(inputs)
        except BadRequestError as e:
            if not _is_temperature_error(e):
                raise
            _TEMPERATURE_SUPPORTED[ai_model] = False
            chain = prompt | _create_model(api_key, ai_model)
            response = chain.invoke(inputs)
        return response.content
    except (ConnectionError, TimeoutError, OSError, ValueError) as e:
        return f"An unexpected error occurred: {e}"
