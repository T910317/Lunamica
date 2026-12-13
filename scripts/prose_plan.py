"""Opt-in terms from one trusted room schema. No history or cross-room cache."""
from collections.abc import Mapping


def build_keep(tags, *, folders=(), images=(), names=()):
    """Return a whole room's terms or None to omit this room from Adapter.prose.

    Supply only components and image keys already allowed by the renderer.
    Never infer privileges from a message. Exempting pieces changes logits,
    it cannot require valid markup or filter the output.
    """
    if not isinstance(tags, Mapping):
        return None
    groups = (folders, images, names)
    if any(not isinstance(g, (list, tuple)) for g in groups):
        return None
    seen = {}

    def add(term):
        if not isinstance(term, str) or not term.strip() or not term.isprintable():
            return False
        if len(term.encode('utf-8')) > 64:
            return False
        seen[term] = None
        return len(seen) <= 128

    for tag, props in tags.items():
        if not add(tag) or not add('<' + tag):
            return None
        if not isinstance(props, (list, tuple)) or not all(map(add, props)):
            return None
    if folders:
        if not add('{{URL}}') or not add('.webp'):
            return None
        for folder in folders:
            if not add(folder) or not add('/' + folder):
                return None
    if images and (not add('img') or not all(map(add, images))):
        return None
    if not all(map(add, names)):
        return None
    if sum(len(term.encode('utf-8')) for term in seen) > 4096:
        return None
    return tuple(seen) or None
