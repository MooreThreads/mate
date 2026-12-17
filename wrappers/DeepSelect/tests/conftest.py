"""Register MATE pytest markers for standalone wrapper test runs."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "mate_dry_run: test is safe and required to complete in MATE dry-run mode",
    )
