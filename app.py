"""EE471 speech studio — skeleton (filled by feature branches)."""
from flask import Flask

app = Flask(__name__)


@app.route("/")
def index():
    return "<p>Speech studio skeleton</p>"


if __name__ == "__main__":
    app.run(debug=True, port=5000)
