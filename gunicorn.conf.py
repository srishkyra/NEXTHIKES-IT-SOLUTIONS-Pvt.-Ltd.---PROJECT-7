"""gunicorn settings. Run with:  gunicorn -c gunicorn.conf.py tweetclf.app.wsgi:app"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = int(os.environ.get("WEB_CONCURRENCY", "2"))
threads = int(os.environ.get("GUNICORN_THREADS", "2"))
timeout = 30
graceful_timeout = 20
keepalive = 5
preload_app = True                 # the model is loaded and verified once, before the workers are forked
limit_request_line = 4094
limit_request_fields = 50
accesslog = None                   # the application writes one log line per request (lengths and predictions only)
errorlog = "-"
loglevel = "warning"
worker_tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
control_socket_disable = True      # gunicorn 27 would open a control socket in the home folder; a read-only container has none and does not need one
