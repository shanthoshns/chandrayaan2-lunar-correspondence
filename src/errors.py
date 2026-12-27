"""User-facing errors for the correspondence prototype."""


class CorrespondenceError(Exception):
    """Raised when a pipeline stage cannot continue."""

    def __init__(self, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.code = code
