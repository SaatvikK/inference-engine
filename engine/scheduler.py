import numpy as np 
import queue as q
from returner import retJSON
import copy as cp 


class StaticBatcher:
  def __init__(self, batchSize: int, maxQueueSize: int = None, seqlen: int = None):
    self.batchSize = batchSize
    #self.wb = np.zeros((1, batchSize), dtype=np.int64) # working batch
    self.wb = np.array([]) # (1,batchSize) array of one batch

    self.queue = q.Queue(maxsize = 0 if maxQueueSize is None else maxQueueSize)
  
  def addBatch(self, batch: np.array):
    try:
      if batch.shape[1] != 1 or len(batch.shape) != 2 or batch.shape[0] > self.batchSize:
        return retJSON(False, "Batch shape must be [1, batchSize]")
      
      self.queue.put(batch)
      return retJSON(True, "Batch added to queue.")
    
    except Exception as e:
      return retJSON(False, "Could not put batch in queue.", e)
  
  def serveWholeBatch(self):
    try:
      batch = self.queue.get_nowait()

      return retJSON(True, "ok", data = batch)

    except q.Empty as qerr:
      return retJSON(False, "batch queue empty", qerr)

    except Exception as err:
      return retJSON(False, "Error during batch serving.", err)
  
  def mvToWB(self):
    try:
      # if wb is either None itself (as in init) or all elems are None (it's empty)
      # THIS IS THE IF-STATEMENT THAT MAKES IT A STATIC BATCHER!
      if np.all(self.wb == None):
        batch = self.queue.get_nowait()
        self.wb = batch.astype(object)
        return retJSON(True, "ok", data = self.wb)
      else: # If wb still has reqs in it
        return retJSON(False, "Cannot move new batch into WB whilst WB is not empty.")

    except q.Empty as qerr:
      return retJSON(False, "batch queue empty", qerr)

    except Exception as err:
      return retJSON(False, "Error moving batch to wb.", err)
  
  def serveItemInWB(self):
    if np.all(self.wb == None):
      return retJSON(False, "Nothing in working batch. Try StaticBatcher.mvToWB().")

    req = None

    for i in range(len(self.wb)):
      req = cp.deepcopy(self.wb[i])
      if req != None:
        self.wb[i] = None
        break

    return retJSON(True, reason = "ok", data = req)



class Scheduler:
  def __init__(self, batchSize):
    pass