from datetime import datetime, timezone
from unittest.mock import patch

from pipeline import core_notify


def test_digest_follows_local_day_on_utc_runner():
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            utc = cls(2026, 12, 12, 23, 58, tzinfo=timezone.utc)
            return utc.astimezone(tz) if tz else utc.replace(tzinfo=None)

    with patch.object(core_notify, "datetime", Clock):
        assert "Dec 13" in core_notify.format_match_digest([], [dict(title="Dev")])[2]
        assert "Dec 13" in core_notify.build_email_subject(1)
