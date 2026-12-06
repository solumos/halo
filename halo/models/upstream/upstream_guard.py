"""The guard on a toolkit replacement written against one upstream release (transformers, PEFT), so a release that
moved what it replaces fails at load."""

import contextlib
import functools
import inspect
import weakref

_LEGACY_CACHE_NAMES = ("past_key_values", "cache_params")

_cache_name_by_fn: weakref.WeakKeyDictionary[object, str] = weakref.WeakKeyDictionary()


def takes_legacy_cache_names(forward):
    """``forward`` with ``past_key_values=`` and ``cache_params=`` taken as ``cache=``, as transformers' own forwards
    take them. A replacement naming ``cache`` would otherwise take a legacy cache into ``**kwargs`` and run, or refuse,
    as if it had none."""

    @functools.wraps(forward)
    def with_legacy_cache_names(*args, **kwargs):
        for name in _LEGACY_CACHE_NAMES:
            if name in kwargs:
                if "cache" in kwargs:
                    raise ValueError(f"You cannot specify both `cache` and `{name}`. Use `cache` only.")
                kwargs["cache"] = kwargs.pop(name)
        return forward(*args, **kwargs)

    return with_legacy_cache_names


def resolve_cache_name(forward) -> str:
    """The keyword ``forward`` takes a cache under, and returns it under: ``cache`` on a forward transformers ships, else
    the legacy name a remote-code forward declares. A forward declaring none takes ``cache`` through ``**kwargs``."""
    key = getattr(forward, "__func__", forward)
    try:
        cached = _cache_name_by_fn.get(key)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    parameters = inspect.signature(forward).parameters
    name = next((candidate for candidate in ("cache", *_LEGACY_CACHE_NAMES) if candidate in parameters), "cache")
    with contextlib.suppress(TypeError):
        _cache_name_by_fn[key] = name
    return name


def verify_upstream_parameters(function, expected: tuple[str, ...], patch: str) -> None:
    """Raise when ``function`` no longer takes ``expected``, in order; ``patch`` names the replacement written for it."""
    names = tuple(inspect.signature(function).parameters)
    if names != expected:
        library = function.__module__.partition(".")[0]
        raise RuntimeError(
            f"{function.__qualname__} takes {names} in this {library} release, but the toolkit's replacement "
            f"({patch}) is written for {expected}: re-derive it on this release's code."
        )
