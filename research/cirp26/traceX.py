import sys,traceback,unittest
def audit(event,args):
 if event in ('subprocess.Popen','os.system','socket.connect','socket.getaddrinfo','socket.sendto','socket.bind') or event=='import' and args[0].split('.')[0] in ('llama_cpp','torch','transformers','onnxruntime'):
  print(event,str(args[0])[:65]);traceback.print_stack(limit=6)
sys.addaudithook(audit)
from testX import T
unittest.main(verbosity=2)

