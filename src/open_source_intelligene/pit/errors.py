"""Typed point-in-time build failures used for deterministic exclusions."""


class PointInTimeBuildError(ValueError):
    """Base class for one candidate observation that cannot be retained."""


class EntrySessionUnavailableError(PointInTimeBuildError):
    """No fully evidenced execution session is available after the receipt."""


class InsufficientContextError(PointInTimeBuildError):
    """The locked source does not contain the required eligible lookback."""


class IdentityUnresolvedError(PointInTimeBuildError):
    """No exact eligible instrument identity resolves the disclosure ticker."""


class IdentityAmbiguousError(PointInTimeBuildError):
    """More than one identity row satisfies an exact expected key."""


class IdentityContinuityError(PointInTimeBuildError):
    """The exact daily identity path is missing or crosses an ISIN boundary."""


class ContextBarError(PointInTimeBuildError):
    """A required input bar is missing, duplicated, or inconsistent."""


class LabelBarError(PointInTimeBuildError):
    """A required future label bar or identity is missing or inconsistent."""


class EntryOpenError(PointInTimeBuildError):
    """The first eligible execution bar has no positive opening price."""
