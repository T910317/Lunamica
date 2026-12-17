"""Stage a Hermes-compatible profile in memory, with no file or service access."""
import re
from copy import deepcopy
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Target:
    path: tuple
    provider: str
    model: str
    url: str


@dataclass(frozen=True)
class Destination:
    provider: str
    model: str
    url: str
    context_length: int


def _path_allowed(path):
    if type(path) is not tuple:
        return False
    if path in (('model',), ('auxiliary', 'title_generation'), ('auxiliary', 'compression')):
        return True
    if len(path) == 2 and path[0] == 'fallback_providers':
        return type(path[1]) is int and path[1] >= 0
    return (len(path) == 4 and path[:3] == ('platforms', 'a2a', 'channel_overrides')
            and isinstance(path[3], str) and bool(path[3]))


def _endpoint(url):
    if not isinstance(url, str) or any(c.isspace() for c in url):
        raise ValueError('invalid endpoint')
    parsed = urlsplit(url)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.port == 0 or
            parsed.username is not None or parsed.query or parsed.fragment or
            parsed.path.rstrip('/') != '/v1'):
        raise ValueError('expected a plain API base URL')
    return url.rstrip('/')


def _typed_equal(a, b):
    """Config values are plain scalars, lists and string-keyed dictionaries."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def _alias(text):
    return str(text).strip().casefold().removeprefix('custom:').replace('_', '-')


def _references(tree, alias):
    if isinstance(tree, list):
        return any(_references(v, alias) for v in tree)
    if isinstance(tree, dict):
        return (_alias(tree.get('provider', '')) == alias or
                any(_references(v, alias) for v in tree.values()))
    return False


def _detached_row(mapping, path):
    """Detach each selected container. A YAML alias may be used outside this path."""
    for key in path:
        if not ((isinstance(key, str) and type(mapping) is dict) or
                (type(key) is int and type(mapping) is list)):
            raise ValueError('unexpected container')
        try:
            mapping[key] = deepcopy(mapping[key])
        except (KeyError, IndexError) as exc:
            raise ValueError('missing entry') from exc
        mapping = mapping[key]
    if type(mapping) is not dict:
        raise ValueError('expected a route object')
    return mapping


def _move(cfg, target, dst):
    src = cfg['providers'].get(target.provider)
    name = 'default' if target.path == ('model',) else 'model'
    row = _detached_row(cfg, target.path)
    known = {name, 'provider', 'api_mode', 'base_url', 'context_length', 'timeout',
             'idle_compact_after_seconds', 'reasoning_effort', 'prefer_fast_model', 'language'}
    if type(src) is not dict or src.get('api_mode', 'chat_completions') != 'chat_completions':
        raise ValueError('expected a chat-completions source')
    models = src.get('models', {})
    if type(models) not in (dict, list):
        raise ValueError('invalid model registry')
    if (set(row) - known or row.get('api_mode', 'chat_completions') != 'chat_completions' or
            row.get('provider') != target.provider or row.get(name) != target.model or
            _endpoint(src.get('base_url', '')) != _endpoint(target.url) or
            _endpoint(row.get('base_url', target.url)) != _endpoint(target.url) or
            (target.model not in (src.get('model'), src.get('default_model')) and
             target.model not in models)):
        raise ValueError('route or provider does not match the reviewed source')
    row['provider'], row[name] = dst.provider, dst.model
    if 'base_url' in row:
        row['base_url'] = dst.url
    if 'context_length' in row or name == 'default':
        row['context_length'] = dst.context_length


class _Change:
    def __init__(self, before, after):
        self._before = deepcopy(before)
        self._after = after

    def candidate(self):
        return deepcopy(self._after)

    def restore(self, current):
        """Reject intervening edits, including a new reference to the staged provider."""
        if not _typed_equal(current, self._after) and not _typed_equal(current, self._before):
            raise ValueError('profile has drifted')
        return deepcopy(self._before)


def stage(profile, targets, dst):
    """Return a reversible candidate for a reviewed, non-secret config projection."""
    if (not re.fullmatch('[a-z][a-z0-9-]+', dst.provider) or not dst.model.strip()
            or type(dst.context_length) is not int or dst.context_length < 1):
        raise ValueError('invalid destination')
    _endpoint(dst.url)
    cfg = deepcopy(profile)
    providers = _detached_row(cfg, ('providers',))
    names = [_alias(k) for k in providers]
    if (cfg.get('custom_providers') or len(set(names)) != len(names) or
            dst.provider in names or _references(profile, dst.provider)):
        raise ValueError('ambiguous provider registry')
    seen = set()
    for target in targets:
        if not _path_allowed(target.path) or target.path in seen:
            raise ValueError('unexpected or repeated target')
        _move(cfg, target, dst)
        seen.add(target.path)
    if not seen:
        raise ValueError('empty selection')
    providers[dst.provider] = dict(base_url=dst.url, model=dst.model, default_model=dst.model,
                                   models={dst.model: dict(context_length=dst.context_length)},
                                   api_mode='chat_completions')
    return _Change(profile, cfg)
