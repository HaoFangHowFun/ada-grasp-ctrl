"""Validate the frozen job identities and completion markers without invoking a worker."""

import batch


def validate_only(jobs):
    assert all(batch.completed(batch.D, j) for j in jobs)
    print(len(jobs), "verified, none pending")


if __name__ == "__main__":
    batch.execute = validate_only
    batch.main()
