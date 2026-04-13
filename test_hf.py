from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
import lm_eval

AutoConfig.register("minimind", MiniMindConfig)
AutoModelForCausalLM.register(MiniMindConfig, MiniMindForCausalLM)

m = AutoModelForCausalLM.from_pretrained("minimind_hf", trust_remote_code=True)
t = AutoTokenizer.from_pretrained("minimind_hf", trust_remote_code=True)

print("load ok")

print(type(m))



