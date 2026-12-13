"""Entry point for gunicorn: ``gunicorn tweetclf.app.wsgi:app``."""

from tweetclf.app import create_app

app = create_app()
