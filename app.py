from flask import Flask, jsonify, render_template, request
from service import get_direction_config, translate_text

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    direction = request.args.get("direction", "id_to_en")
    cfg = get_direction_config(direction)
    return render_template("index.html", direction=direction, cfg=cfg)


@app.route("/api/translate", methods=["POST"])
def api_translate():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    direction = payload.get("direction", "id_to_en")

    result = translate_text(text=text, direction=direction)
    status_code = 200 if result["ok"] else 400
    return jsonify(result), status_code


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8000)