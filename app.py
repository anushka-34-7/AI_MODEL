import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are Jaswanth's GPT, a helpful, clear, and friendly AI assistant."


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages", [])

    messages = [
        {"role": m["role"], "content": str(m["content"])}
        for m in raw_messages
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and m.get("content")
    ]

    if not messages:
        return {"error": "No messages provided."}, 400

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY environment variable is not set."}, 500

    client = Groq(api_key=api_key)

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                stream=True,
            )

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    payload = json.dumps({"content": delta})
                    yield f"data: {payload}\n\n"
        except Exception as exc:
            error_payload = json.dumps({"error": str(exc)})
            yield f"data: {error_payload}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)