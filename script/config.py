import json, shlex, sys
from urllib.parse import urlsplit

cfg = json.load(open(sys.argv[1]))
model = cfg["model"]

frontend = cfg.get("frontend", {})
if not isinstance(frontend, dict):
    raise ValueError("frontend must be a JSON object")

transport = cfg.get("transport", {})
if not isinstance(transport, dict):
    raise ValueError("transport must be a JSON object")

served = frontend.get("served_model_name") or model.rstrip("/").rsplit("/", 1)[-1]
endpoint = urlsplit(transport.get("handshake_address", "tcp://127.0.0.1:29550"))
if endpoint.port is None:
    raise ValueError("transport.handshake_address must include an explicit port")

tool_call_parser = frontend.get("tool_call_parser") or ""
if not isinstance(tool_call_parser, str):
    raise ValueError("frontend.tool_call_parser must be a string")

reasoning_parser = frontend.get("reasoning_parser") or ""
if not isinstance(reasoning_parser, str):
    raise ValueError("frontend.reasoning_parser must be a string")

chat_kwargs = frontend.get("default_chat_template_kwargs")
if chat_kwargs is None:
    chat_kwargs_json = ""
elif isinstance(chat_kwargs, dict):
    chat_kwargs_json = json.dumps(chat_kwargs, separators=(",", ":"))
elif isinstance(chat_kwargs, str):
    chat_kwargs_json = chat_kwargs
else:
    raise ValueError(
        "frontend.default_chat_template_kwargs must be a JSON object or string"
    )

print("HANDSHAKE_PORT=%d" % int(endpoint.port))
print("MODEL=" + shlex.quote(model))
print("SERVED_NAME=" + shlex.quote(served))
print("HOST=" + shlex.quote(frontend.get("host", "127.0.0.1")))
print("PORT=%d" % int(frontend.get("port", 8000)))
print("READY_TIMEOUT=%d" % int(frontend.get("engine_ready_timeout_secs", 1800)))
print("CFG_TOOL_CALL_PARSER=" + shlex.quote(tool_call_parser))
print("CFG_REASONING_PARSER=" + shlex.quote(reasoning_parser))
print("CFG_CHAT_TEMPLATE_KWARGS=" + shlex.quote(chat_kwargs_json))
print("TP=%d" % int(cfg.get("engine", {}).get("tensor_parallel_size", 1)))
