"""Configuration loader – reads repository and AI settings from INI files.

Supports [GitConfig] (repo_urls with optional ``?branches=[...]`` suffix,
company_identifier, months_back, deploy_dir) and [OpenAi] (ai_apikey, ai_model)
sections.
"""

import configparser
import re

_BRANCHES_SUFFIX_RE = re.compile(
    r'^(?P<url>.+?)\?branches=\[(?P<branches>[^\]]*)\]$', re.IGNORECASE)


def _split_repo_entries(value: str) -> list[str]:
    """Split *value* on commas outside ``[...]`` branch lists."""
    entries = []
    current = []
    bracket_depth = 0
    for char in value:
        if char == '[':
            bracket_depth += 1
        elif char == ']' and bracket_depth > 0:
            bracket_depth -= 1
        if char == ',' and bracket_depth == 0:
            entry = ''.join(current).strip()
            if entry:
                entries.append(entry)
            current = []
        else:
            current.append(char)
    entry = ''.join(current).strip()
    if entry:
        entries.append(entry)
    return entries


def _parse_repo_entry(entry: str) -> tuple[str, list[str]]:
    """Parse a repo entry into (url, branches) from ``URL?branches=[a,b]``."""
    entry = entry.strip()
    match = _BRANCHES_SUFFIX_RE.match(entry)
    if not match:
        return entry, []
    url = match.group('url').strip()
    branches = [
        branch.strip() for branch in match.group('branches').split(',')
        if branch.strip()
    ]
    return url, branches


def load_config_from_ini(file_path: str) -> dict | None:
    """Loads configuration from an INI file.

    Args:
        file_path: The path to the INI configuration file.

    Returns:
        A dictionary containing the configuration, or None if the file cannot be read.

    """
    config = configparser.ConfigParser()
    try:
        config.read(file_path)
        git_config = {}
        branches = {}
        if 'GitConfig' in config:
            repo_urls_str = config['GitConfig'].get('repo_urls', '')
            repo_urls = []
            for entry in _split_repo_entries(repo_urls_str):
                repo_url, repo_branches = _parse_repo_entry(entry)
                if not repo_url:
                    continue
                repo_urls.append(repo_url)
                if repo_branches:
                    branches[repo_url.rstrip('/')] = repo_branches
            git_config['repo_urls'] = repo_urls
            git_config['company_identifier'] = (
                config['GitConfig'].get('company_identifier', '').strip()
            )
            git_config['months_back'] = config['GitConfig'].getint(
                'months_back', None)
            git_config['deploy_dir'] = config['GitConfig'].get(
                'deploy_dir', None)
        git_config['branches'] = branches
        if 'OpenAi' in config:
            git_config['ai_apikey'] = config['OpenAi'].get('ai_apikey', None)
            git_config['ai_model'] = config['OpenAi'].get('ai_model', None)
        return git_config
    except (configparser.Error, OSError) as e:
        print(f"Error reading INI file {file_path}: {e}")
        return None
