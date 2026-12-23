class LLMError(Exception):
    """The provider could not return a usable reply."""


class LLMUnavailable(LLMError):
    pass


class LLMTimeout(LLMError):
    pass


class LLMInvalidResponse(LLMError):
    pass
