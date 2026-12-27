"""Minimal Markdown formatting helpers."""


def header(text, level=1):
    """Return *text* formatted as a Markdown header of *level*."""
    return f"{'#' * level} {text}"


def bold(text):
    """Return *text* formatted as bold Markdown."""
    return f"**{text}**"


def italics(text):
    """Return *text* formatted as italic Markdown."""
    return f"_{text}_"


def inline_code(text):
    """Return *text* formatted as inline code."""
    return f"`{text}`"


def code_block(text, language=""):
    """Return *text* wrapped in a fenced code block for *language*."""
    return f"```{language}\n{text}\n```"


def link(text, url):
    """Return a Markdown link with *text* and *url*."""
    return f"[{text}]({url})"


def blockquote(text):
    """Return *text* formatted as a Markdown blockquote."""
    return "\n".join(f"> {line}" for line in text.split("\n"))


def unordered_list(items):
    """Return *items* formatted as a Markdown unordered list."""
    return "\n".join(f"- {item}" for item in items)


def ordered_list(items):
    """Return *items* formatted as a Markdown ordered list."""
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))


def horizontal_rule():
    """Return a Markdown horizontal rule."""
    return "---"


def esc_format(text):
    """Escape underscores and asterisks so Markdown shows them literally."""
    return str(text).replace("_", r"\_").replace("*", r"\*")
