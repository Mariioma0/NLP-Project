import os
import torch
from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    TrainingArguments,
    Trainer,
    pipeline,
)
import evaluate




# =========================
# Load Dataset
# =========================
dataset = load_dataset("paws", "labeled_final")

model_name = "Vamsi/T5_Paraphrase_Paws"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)


# =========================
# Preprocessing Function
# =========================
def preprocess_function(examples):
    # Use only positive paraphrase pairs (label == 1)
    inputs = ["paraphrase: " + s for s, l in zip(examples["sentence1"], examples["label"]) if l == 1]
    targets = [t for t, l in zip(examples["sentence2"], examples["label"]) if l == 1]

    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


tokenized_datasets = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

small_train_dataset = tokenized_datasets["train"].shuffle(seed=42).select(range(10000))
small_eval_dataset = tokenized_datasets["validation"].shuffle(seed=42).select(range(3000))


# =========================
# Training Configuration
# =========================
training_args = TrainingArguments(
    output_dir="./results",
    do_train=True,
    do_eval=True,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_dir="./logs",
    save_total_limit=2,
    report_to="none",  # disable wandb
)

os.environ["WANDB_DISABLED"] = "true"

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train_dataset,
    eval_dataset=small_eval_dataset,
    tokenizer=tokenizer,
)

trainer.train()


# =========================
# Save Model
# =========================
os.makedirs("trained_model2", exist_ok=True)
model.save_pretrained("trained_model2")
tokenizer.save_pretrained("trained_model2")


# =========================
# Paraphrasing Pipeline
# =========================
tokenizer = T5Tokenizer.from_pretrained("trained_model2")
model = T5ForConditionalGeneration.from_pretrained("trained_model2")

device = 0 if torch.cuda.is_available() else -1

paraphrase_pipeline = pipeline(
    "text2text-generation",
    model="trained_model2",
    tokenizer="trained_model2",
    device=device,
)


def paraphrase_test_data(test_sentences, num_return_sequences=3):
    results = []
    for text in test_sentences:
        input_text = "paraphrase: " + text
        outputs = paraphrase_pipeline(
            input_text,
            max_length=80,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            top_k=120,
            top_p=0.95,
            temperature=0.7,
        )
        paraphrases = [out['generated_text'] for out in outputs]
        results.append({"original": text, "paraphrases": paraphrases})
    return results


# Test Example
test_sentences = ["The cat is sitting on the mat."]
paraphrased_test = paraphrase_test_data(test_sentences, num_return_sequences=3)

for item in paraphrased_test:
    print(f"\nOriginal: {item['original']}")
    for i, p in enumerate(item['paraphrases'], 1):
        print(f"{i}. {p}")


# =========================
# Evaluation
# =========================
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")
bertscore = evaluate.load("bertscore")

predictions = ["This is a test sentence."]
references = ["This sentence is just a test."]

print("\n--- Evaluation ---")
print("ROUGE:", rouge.compute(predictions=predictions, references=references))
print("BLEU:", bleu.compute(predictions=predictions, references=references))
print(
    "BERTScore:",
    bertscore.compute(predictions=predictions, references=references, model_type="bert-base-uncased"),
)
