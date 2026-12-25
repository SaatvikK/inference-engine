from fastapi import FastAPI
from fastapi.responses import JSONResponse
import pydantic as pyd
import infeng
import sys

app = FastAPI()
ie = infeng.InferenceEngine("./model")
result, resp = ie.loadModel()

class Message(pyd.BaseModel):
  role: str
  content: str
  #project: str = "None"

class ChatRequest(pyd.BaseModel):
  #model: str
  messages: list[Message] = pyd.Field(default_factory = list)
  #stream: bool = False


@app.post("/chat")
def chat(req: ChatRequest):
  if result == False:
    return JSONResponse(content = {"error": resp}, status_code = 503)

  try: 
    convo = []
    for msg in req.messages:
      convo.append({"role": msg.role, "content": msg.content})

    # engine pass
    res, responseText = ie.engine(convo)
    key = "response" if res == True else "error"
    code = 200 if res == True else 503
    return JSONResponse(content = {key: responseText}, status_code = code)

  except Exception as e:
    print(f"Error during chat generation: {e}", file=sys.stderr)
    return JSONResponse(content = {"error": f"Error during generation: {e}"}, status_code = 503)

if __name__ == "__main__":
  import uvicorn
  uvicorn.run(app, host = "127.0.0.1", port = 4393)

