def header(text, level=1):
    return f"{'#' * level} {text}"

def bold(text):
    return f"**{text}**"

def italics(text):
    return f"_{text}_"

def inline_code(text):
    return f"`{text}`"

def code_block(text, language=""):
    return f"```{language}\n{text}\n```"

def link(text, url):
    return f"[{text}]({url})"

def blockquote(text):
    return "\n".join(f"> {line}" for line in text.split("\n"))

def unordered_list(items):
    return "\n".join(f"- {item}" for item in items)

def ordered_list(items):
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))

def horizontal_rule():
    return "---"

def esc_format(text):
    """Escape underscores and asterisks so Markdown shows them literally."""
    return str(text).replace("_", r"\_").replace("*", r"\*")
