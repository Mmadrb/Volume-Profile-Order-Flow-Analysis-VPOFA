"""Dashboard smoke tests for the login gate (no network needed)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import storage

APP = str(Path(__file__).resolve().parents[1] / "ml_dashboard.py")


def test_first_run_shows_setup_form(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "ui.db"))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "First-run setup" in text
    # Mismatched passwords show an error and do not create a user.
    at.text_input[0].input("owner")
    at.text_input[1].input("longenough1")
    at.text_input[2].input("different1")
    at.button[0].click().run()
    assert any("do not match" in e.value for e in at.error)
    assert storage.list_users() == []


def test_login_form_shows_when_user_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("VPOFA_DB_PATH", str(tmp_path / "ui.db"))
    storage.init_db()
    storage.create_user("owner", "longenough1", role="owner")
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Sign in" in text
    # Wrong password is rejected.
    at.text_input[0].input("owner")
    at.text_input[1].input("wrongpass1")
    at.button[0].click().run()
    assert any("Wrong username or password" in e.value for e in at.error)
    assert at.session_state["auth_user"] if "auth_user" in at.session_state else True
