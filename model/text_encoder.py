
import torch
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification
)


class TextEncoder:

    def __init__(self):

        print("Loading RoBERTa model...")

        self.roberta_tokenizer = AutoTokenizer.from_pretrained(
            "FacebookAI/roberta-base"
        )

        self.roberta_model = AutoModel.from_pretrained(
            "FacebookAI/roberta-base"
        )

        print("Loading Toxic-BERT model...")

        self.toxic_tokenizer = AutoTokenizer.from_pretrained(
            "unitary/toxic-bert"
        )

        self.toxic_model = AutoModelForSequenceClassification.from_pretrained(
            "unitary/toxic-bert"
        )

        # Use GPU if available, otherwise CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.roberta_model.to(self.device)
        self.toxic_model.to(self.device)

        self.roberta_model.eval()
        self.toxic_model.eval()

        print("Both text models loaded successfully!")

    def get_embedding(self, text):

        inputs = self.roberta_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.roberta_model(**inputs)

            # Mean pooling with attention mask
            token_embeddings = outputs.last_hidden_state

            attention_mask = inputs["attention_mask"]

            mask = attention_mask.unsqueeze(-1).expand(
                token_embeddings.size()
            ).float()

            summed = torch.sum(token_embeddings * mask, dim=1)

            counts = torch.clamp(mask.sum(dim=1), min=1e-9)

            embedding = summed / counts

        return embedding.squeeze(0).cpu().numpy().tolist()

    def get_toxicity_score(self, text):

        inputs = self.toxic_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.toxic_model(**inputs)

            probabilities = torch.sigmoid(
                outputs.logits
            ).squeeze(0)

        labels = self.toxic_model.config.id2label

        scores = {
            str(labels[i]).lower(): float(probabilities[i].item())
            for i in range(len(labels))
        }

        # Group related Toxic-BERT categories
        toxicity_labels = [
            "toxic",
            "severe_toxic",
            "obscene",
            "insult"
        ]

        threat_labels = ["threat"]

        identity_labels = [
            "identity_hate",
            "identity_attack"
        ]

        def category_score(category_labels):

            values = [
                scores[label]
                for label in category_labels
                if label in scores
            ]

            return max(values) if values else 0.0

        category_scores = {
            "toxicity": category_score(toxicity_labels),
            "threat": category_score(threat_labels),
            "identity_attack": category_score(identity_labels)
        }

        highest_score = max(category_scores.values())

        return highest_score

    def encode(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        embedding = self.get_embedding(text)

        toxicity_score = self.get_toxicity_score(text)

        harmful_flag = toxicity_score >= 0.5

        result = {
            "embedding": embedding,
            "score": float(toxicity_score),
            "modality": "text",
            "harmful": bool(harmful_flag)
        }

        return result


if __name__ == "__main__":

    encoder = TextEncoder()

    sample_text = "You are a wonderful person!"

    result = encoder.encode(sample_text)

    print("\nText Encoder Result:")
    print("Embedding dimensions:", len(result["embedding"]))
    print("Toxicity Score:", result["score"])
    print("Modality:", result["modality"])
    print("Harmful:", result["harmful"])
