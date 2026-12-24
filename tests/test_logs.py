import logging

import pytest

from cliplens import logs
from cliplens.cli import main


@pytest.fixture(autouse=True)
def restore():
    yield
    logger = logging.getLogger("cliplens")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()


def test_file_gets_details_that_the_terminal_does_not(tmp_path, capsys):
    path = tmp_path / "logs" / "cliplens.log"
    logs.setup(path, logging.INFO)
    logs.setup(path, logging.INFO)  # must not print everything twice
    logging.getLogger("cliplens.web.jobs").info("shown")
    logging.getLogger("cliplens.llm").debug("hidden")
    shown = capsys.readouterr().err
    assert shown.count("shown") == 1 and "hidden" not in shown
    assert "shown" in path.read_text() and "hidden" in path.read_text()


def test_an_unwritable_log_file_does_not_stop_the_app(tmp_path, capsys):
    (tmp_path / "logs").write_text("a file, not a folder")
    assert main(["--data", str(tmp_path), "clips"]) == 0
    assert "Cannot write the log file" in capsys.readouterr().err
