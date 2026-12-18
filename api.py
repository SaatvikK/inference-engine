from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import infeng
import sys

app = FastAPI()
ie = infeng.InferenceEngine("./model")
result, resp = ie.loadModel()

class ChatRequest(BaseModel):
  msg: str

@app.post("/chat")
def chat(req: ChatRequest):
  if result == False:
    return JSONResponse(content = {"error": resp}, status_code = 503)

  try: 
    msg = req.msg
    # engine pass
    res, responseText = ie.engine(msg)
    key = "response" if res == True else "error"
    code = 200 if res == True else 503
    return JSONResponse(content = {key: responseText}, status_code = code)

  except Exception as e:
    print(f"Error during chat generation: {e}", file=sys.stderr)
    return JSONResponse(content = {"error": f"Error during generation: {e}"}, status_code = 503)

if __name__ == "__main__":
  import uvicorn
  uvicorn.run(app, host = "127.0.0.1", port = 4393)

