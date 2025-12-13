from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# 1. Login is already handled by huggingface-cli, so we don't need notebook_login()

# 2. Load your local model
local_path = "./models" 
tokenizer = DistilBertTokenizerFast.from_pretrained(local_path)
model = DistilBertForSequenceClassification.from_pretrained(local_path)

# 3. Push to the Hub
repo_name = "noor3800/Multi-label-emotion-classification" 

print("Pushing to Hub... This might take a few minutes.")
model.push_to_hub(repo_name)
tokenizer.push_to_hub(repo_name)

print(f"✅ Model uploaded successfully to: https://huggingface.co/{repo_name}")