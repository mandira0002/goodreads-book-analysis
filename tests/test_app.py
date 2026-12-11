"""Smoke test: the Streamlit app renders and both recommendation flows work."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_recommends():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception

    at.selectbox[0].select("The Hunger Games (The Hunger Games, #1)").run()
    assert not at.exception
    links = [m.value for m in at.markdown if m.value.startswith("**[")]
    assert any("Catching Fire" in link for link in links)

    at.text_input[0].input("detective murder").run()
    assert not at.exception
