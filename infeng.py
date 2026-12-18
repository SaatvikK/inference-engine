from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class InferenceEngine():
  def __init__(self, MODEL_PATH):
    self.tokeniser = None
    self.MODEL_PATH = MODEL_PATH
    self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
  
  def loadModel(self):
    try:
      self.tokeniser = AutoTokenizer.from_pretrained(self.MODEL_PATH, local_files_only=True, trust_remote_code=False)

      self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH, local_files_only=True, trust_remote_code=False)

      self.model.eval() ## why do we not collect outputs???

      try:
        self.model.to(self.DEVICE)
        res = f"Model loaded from {self.MODEL_PATH} onto {self.DEVICE.upper()}"
        print(res)
        return True, res
        
      except Exception as noGPU:
        res = f"Model loaded successfully from {self.MODEL_PATH} but could not move to {self.DEVICE.upper()} because: {noGPU}"
        print(res)
        return False, res
    
    except Exception as e:
      res = f"Failed to load model because: {e}"
      print(res)
      return False, res

  def engine(self, msg):
    # tokeniser
    # model pass
    # detokeniser
    # return

    try:
      inps, inLen = self.tokenise(msg)
      genIDs = self.modelRunner(inps, inLen)
      out = self.detokenise(genIDs)

      return True, out

    except Exception as e:
      res = f"Error during inference: {e}"
      print(res)
      return False, res

  def tokenise(self, msg):
    inputs = self.tokeniser(msg, return_tensors = "pt").to(self.DEVICE)
    inputLen = inputs["input_ids"].shape[1]

    return inputs, inputLen

  def modelRunner(self, inputs, inputLen):
    with torch.no_grad():
      outs = self.model.generate(
        **inputs,
        max_new_tokens=1000,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95
      )
    

    genIDs = outs[0][inputLen:]
    
    return genIDs

  def detokenise(self, genIDs):
    res = self.tokeniser.decode(genIDs, skip_special_tokens = True)
    return res
