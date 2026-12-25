import transformers as hf
import sys
from returner import retJSON


# Tokeniser/Detokeniser Tokeniser

class TDTokeniser:
  def __init__(self, MODEL_PATH: str, DEVICE: str, tokeniser = None):
    self.tokeniser = tokeniser

    if DEVICE != "cpu" and DEVICE != "cuda":
      print(retJSON(False, "Invalid DEVICE. DEVICE : ['cpu', 'cuda'] only."))
      sys.exit(1)
    
    self.DEVICE = DEVICE

    # Now try to make the tokeniser. Tokeniser requires the tokeniser config files
    # from the model pull.
    # Iaf we cant find those with the provided model path then the whole thing cant work.
    try:
      if self.tokeniser == None:
        self.tokeniser = hf.AutoTokenizer.from_pretrained(
          MODEL_PATH, local_files_only=True, trust_remote_code=False
        )
      self.MODEL_PATH = MODEL_PATH
    except OSError as ose:
      print(retJSON(False, "Could not instantiate tokeniser.", ose))
      sys.exit(1)
    except ValueError as vale:
      print(retJSON(False, "Could not instantiate tokeniser.", vale))
      sys.exit(1)

  def tokenise(self, convo):
    inputs = self.tokeniser.apply_chat_template(
      convo, add_generation_prompt = True, return_tensors = "pt",
      tokenize = True, return_dict = True
    ).to(self.DEVICE)

    #print(self.tokeniser.decode(inputs["input_ids"][0]))

    inputLen = inputs["input_ids"].shape[1]

    return inputs, inputLen

  def detokenise(self, genIDs):
    res = self.tokeniser.decode(genIDs, skip_special_tokens = True)
    return res
