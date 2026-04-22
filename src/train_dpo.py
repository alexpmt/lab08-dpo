from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig

model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

dataset = load_dataset("json", data_files="data/hhh_dpo_dataset.jsonl")
train_dataset = dataset["train"]

training_args = DPOConfig(
    output_dir="./output",
    per_device_train_batch_size=1,
    num_train_epochs=1,
    logging_steps=1,
    save_steps=10,
    learning_rate=5e-5,
    beta=0.1,
    report_to="none",
    use_cpu=True,
    bf16=False,
    fp16=False
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    processing_class=tokenizer
)

trainer.train()
trainer.save_model("./output/final_model")

print("Treinamento concluído!")