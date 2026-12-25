def retJSON(res: bool = False, reason: str = None, error: Exception = None, data = None):
  if type(res) != bool or type(reason) != str or not (error is None or isinstance(error, Exception)):
    return {"result": False, "reason": "Params must be of correct types: result == bool, reason == str, error == Exception", "error": None, "data": None}
  return {"result": res, "reason": reason, "error": error, "data": data}