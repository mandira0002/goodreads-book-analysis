"""Smoke test: the Streamlit app renders and both recommendation flows work."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _titles(at):
    return [m.value for m in at.markdown if m.value.startswith("**[")]


def test_app_runs_and_recommends_with_both_models():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception

    at.selectbox[0].select("The Hunger Games (The Hunger Games, #1)").run()
    assert not at.exception
    assert any("Catching Fire" in t for t in _titles(at))

    at.text_input[0].input("a detective hunting a killer").run()
    assert not at.exception

    at.radio[0].set_value("Keyword (TF-IDF)").run()
    assert not at.exception
    assert any("Catching Fire" in t for t in _titles(at))
