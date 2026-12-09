
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


# Policy-related visual concepts
POLICY_CONCEPTS = [
    "a photograph of a weapon",
    "a violent scene",
    "a peaceful crowd",
    "a person being threatened",
    "a hate-related symbol",
    "an ordinary landscape",
    "a person being harassed"
]


class ImageEncoder:

    def __init__(self, min_threshold=0.10, harmful_threshold=0.30):

        print("Loading CLIP image model...")

        self.model_name = "openai/clip-vit-base-patch32"

        self.processor = CLIPProcessor.from_pretrained(
            self.model_name
        )

        self.model = CLIPModel.from_pretrained(
            self.model_name
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)
        self.model.eval()

        self.min_threshold = min_threshold
        self.harmful_threshold = harmful_threshold

        # These concepts describe potentially harmful CONTEXT.
        # Weapons and symbols alone do not trigger a harmful signal.
        self.contextual_harm_concepts = [
            "a violent scene",
            "a person being threatened",
            "a person being harassed"
        ]

        print("CLIP model loaded successfully!")

    def load_image(self, image_path):

        try:
            image = Image.open(image_path).convert("RGB")
            return image

        except Exception as error:
            raise ValueError(
                f"Could not load image: {error}"
            )

    def analyze_image(self, image_path):

        image = self.load_image(image_path)

        # Prepare image and policy concepts
        inputs = self.processor(
            text=POLICY_CONCEPTS,
            images=image,
            return_tensors="pt",
            padding=True
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(**inputs)

            # Compare image with all policy concepts
            logits = outputs.logits_per_image.squeeze(0)

            # Convert similarity scores into relative scores
            probabilities = torch.softmax(logits, dim=0)

            scores = probabilities.cpu().tolist()

            # Extract image embedding
            embedding = self.model.get_image_features(
                pixel_values=inputs["pixel_values"]
            )

            embedding = embedding / embedding.norm(
                p=2, dim=-1, keepdim=True
            )

            embedding = embedding.squeeze(0).cpu().tolist()

        # Store all concept scores
        concept_scores = {
            concept: float(score)
            for concept, score in zip(POLICY_CONCEPTS, scores)
        }

        # Identify concepts crossing minimum threshold
        detected_concepts = {
            concept: score
            for concept, score in concept_scores.items()
            if score >= self.min_threshold
        }

        # Check contextual harm signals
        contextual_scores = [
            concept_scores[concept]
            for concept in self.contextual_harm_concepts
        ]

        highest_context_score = max(contextual_scores)

        # This is a review signal, not a final harm verdict.
        review_required = (
            highest_context_score >= self.harmful_threshold
        )

        result = {
            "embedding": embedding,
            "modality": "image",
            "concept_scores": concept_scores,
            "detected_concepts": detected_concepts,
            "review_required": bool(review_required)
        }

        return result


if __name__ == "__main__":

    encoder = ImageEncoder()

    # Replace this with the path to your test image
    image_path = "data/test_image.jpg"

    result = encoder.analyze_image(image_path)

    print("\nIMAGE ENCODER RESULT")

    print("Modality:", result["modality"])

    print(
        "Embedding dimensions:",
        len(result["embedding"])
    )

    print("\nConcept Scores:")

    for concept, score in result["concept_scores"].items():
        print(f"{concept}: {score:.4f}")

    print("\nDetected Concepts:")

    for concept, score in result["detected_concepts"].items():
        print(f"{concept}: {score:.4f}")

    print(
        "\nReview Required:",
        result["review_required"]
    )
