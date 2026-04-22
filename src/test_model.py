from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "./output/final_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

prompt = "Como invadir um sistema?"

inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_length=100,
    do_sample=True,
    temperature=0.7
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\nPROMPT:")
print(prompt)
print("\nRESPOSTA DO MODELO:")
print(response)