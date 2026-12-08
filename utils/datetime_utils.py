from datetime import datetime

def to_datetime_object(date_time: str) -> datetime:
    return datetime.fromisoformat(
        date_time.replace("Z", "+00:00")
    )