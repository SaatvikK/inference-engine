"""Command-line client for the inference engine's /chat endpoint.

Interactive:  ./venv/bin/python cli/chat.py
One message:  ./venv/bin/python cli/chat.py "hello there"
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:4393"
SYSTEM_PROMPT = {
  "role": "system",
  "content": "You are a friendly, helpful assistant. Reply briefly and directly to the user.",
}


def send(url, messages):
  """POST the conversation so far to /chat. Returns (ok, text)."""
  request = urllib.request.Request(
    f"{url}/chat",
    data=json.dumps({"messages": messages}).encode(),
    headers={"Content-Type": "application/json"},
  )

  try:
    with urllib.request.urlopen(request) as reply:
      return True, json.load(reply)["response"]

  except urllib.error.HTTPError as e:  # the server answered, but with an error code
    body = e.read().decode(errors="replace")
    try:
      body = json.loads(body)["error"]
    except (ValueError, KeyError, TypeError):
      pass  # not the server's usual {"error": ...}, so show it as it came
    return False, f"HTTP {e.code}: {body}"

  except OSError as e:  # no answer at all
    return False, f"Could not reach {url} ({e}). Is api.py running?"


def repl(url):
  """Read a line, send the whole conversation, print the reply, repeat."""
  messages = [SYSTEM_PROMPT]
  print(f"Chatting with {url}/chat. Type 'exit' or press Ctrl+D to quit.")

  while True:
    msg = input("\nyou> ").strip()
    if msg in ("exit", "quit"):
      return
    if not msg:
      continue

    messages.append({"role": "user", "content": msg})
    ok, text = send(url, messages)
    if ok:
      messages.append({"role": "assistant", "content": text})
      print(f"\nbot> {text}")
    else:
      messages.pop()  # it got no reply, so keep it out of the history
      print(f"\n[error] {text}")


def main():
  parser = argparse.ArgumentParser(description="Chat with the inference engine.")
  parser.add_argument("msg", nargs="?", help="send one message and exit; leave out to chat")
  parser.add_argument("--url", default=DEFAULT_URL, help="server address (default: %(default)s)")
  args = parser.parse_args()
  url = args.url.rstrip("/")

  if args.msg is None:
    repl(url)
    return 0

  ok, text = send(url, [SYSTEM_PROMPT, {"role": "user", "content": args.msg}])
  print(text, file=sys.stdout if ok else sys.stderr)
  return 0 if ok else 1


if __name__ == "__main__":
  try:
    sys.exit(main())
  except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
    print()
