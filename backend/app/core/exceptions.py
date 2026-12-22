"""Domain exceptions. Each carries an HTTP status and a user-facing message."""

from __future__ import annotations


class CorpusForgeError(Exception):
    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class JobCancelled(CorpusForgeError):
    """Raised at a job's next checkpoint after someone asked to cancel it."""


class NotFoundError(CorpusForgeError):
    status_code = 404


class ConflictError(CorpusForgeError):
    status_code = 409


class ValidationFailed(CorpusForgeError):
    status_code = 422


class FileRejected(CorpusForgeError):
    """An uploaded file failed validation and was not stored."""

    status_code = 415


class ExtractionError(CorpusForgeError):
    """A stored file could not be extracted (corrupted, encrypted, empty...)."""

    status_code = 422


class StorageError(CorpusForgeError):
    status_code = 500
