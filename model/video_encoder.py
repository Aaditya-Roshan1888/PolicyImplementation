
import cv2
import torch
import numpy as np

from transformers import (
    CLIPProcessor,
    CLIPModel,
    VideoMAEImageProcessor,
    VideoMAEModel
)


# Policy-related concepts for CLIP
POLICY_CONCEPTS = [
    "a photograph of a weapon",
    "a violent scene",
    "a peaceful crowd",
    "a person being threatened",
    "a hate-related symbol",
    "an ordinary landscape",
    "a person being harassed"
]


class VideoEncoder:

    def __init__(self, frame_interval=2):

        print("Initializing Video Encoder...")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.frame_interval = frame_interval

        # Load CLIP
        print("Loading CLIP model...")

        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.clip_model.to(self.device)
        self.clip_model.eval()

        # Load VideoMAE
        print("Loading VideoMAE model...")

        self.video_processor = VideoMAEImageProcessor.from_pretrained(
            "MCG-NJU/videomae-base"
        )

        self.video_model = VideoMAEModel.from_pretrained(
            "MCG-NJU/videomae-base"
        )

        self.video_model.to(self.device)
        self.video_model.eval()

        print("CLIP and VideoMAE loaded successfully!")

    # --------------------------------
    # STEP 1: EXTRACT VIDEO FRAMES
    # --------------------------------

    def extract_frames(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Unable to open video file.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise ValueError("Invalid video or missing frame information.")

        duration = total_frames / fps

        frames = []
        timestamps = []

        try:
            # Sample one frame every few seconds
            for timestamp in np.arange(
                0, duration, self.frame_interval
            ):

                frame_number = int(round(timestamp * fps))

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

                success, frame = cap.read()

                if not success:
                    continue

                # OpenCV uses BGR; convert to RGB
                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                frames.append(frame)
                timestamps.append(float(timestamp))

                # Limit initial processing workload
                if len(frames) >= 64:
                    break

        finally:
            cap.release()

        if not frames:
            raise ValueError("No frames could be extracted.")

        print("Frames extracted:", len(frames))

        return frames, timestamps

    # --------------------------------
    # STEP 2: PROCESS FRAMES THROUGH CLIP
    # --------------------------------

    def analyze_frames_with_clip(self, frames, timestamps):

        frame_results = []

        for frame, timestamp in zip(frames, timestamps):

            inputs = self.clip_processor(
                text=POLICY_CONCEPTS,
                images=frame,
                return_tensors="pt",
                padding=True
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.no_grad():

                outputs = self.clip_model(**inputs)

                logits = outputs.logits_per_image

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                ).squeeze(0)

            concept_scores = {
                concept: float(score)
                for concept, score in zip(
                    POLICY_CONCEPTS,
                    probabilities.cpu().tolist()
                )
            }

            frame_results.append({
                "timestamp": timestamp,
                "concept_scores": concept_scores
            })

        return frame_results

    # --------------------------------
    # STEP 3: PREPARE FRAMES FOR VIDEOMAE
    # --------------------------------

    def prepare_videomae_frames(self, frames):

        # VideoMAE base expects 16 frames.
        # Select 16 frames in temporal order.

        if len(frames) >= 16:

            indices = np.linspace(
                0,
                len(frames) - 1,
                num=16
            ).astype(int)

            selected_frames = [
                frames[i] for i in indices
            ]

        else:

            # Repeat the last frame if fewer than 16
            # frames are available.

            selected_frames = list(frames)

            while len(selected_frames) < 16:

                selected_frames.append(frames[-1])

        return selected_frames

    # --------------------------------
    # STEP 4: PROCESS VIDEO THROUGH VIDEOMAE
    # --------------------------------

    def extract_videomae_features(self, frames):

        selected_frames = self.prepare_videomae_frames(
            frames
        )

        inputs = self.video_processor(
            selected_frames,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.video_model(**inputs)

            # Mean pool temporal representation
            video_embedding = outputs.last_hidden_state.mean(
                dim=1
            )

        return video_embedding.squeeze(0).cpu().tolist()

    # --------------------------------
    # STEP 5: COMPLETE VIDEO ANALYSIS
    # --------------------------------

    def encode(self, video_path):

        print("Processing video:", video_path)

        # Extract frames
        frames, timestamps = self.extract_frames(
            video_path
        )

        # CLIP analysis
        print("Running CLIP frame analysis...")

        frame_features = self.analyze_frames_with_clip(
            frames,
            timestamps
        )

        # VideoMAE analysis
        print("Running VideoMAE temporal analysis...")

        video_embedding = self.extract_videomae_features(
            frames
        )

        # Final result
        result = {
            "modality": "video",
            "sampled_timestamps": timestamps,
            "frame_features": frame_features,
            "videomae_embedding": video_embedding
        }

        return result


# --------------------------------
# TEST THE VIDEO ENCODER
# --------------------------------

if __name__ == "__main__":

    encoder = VideoEncoder(frame_interval=2)

    video_path = "data/test_video.mp4"

    result = encoder.encode(video_path)

    print("\n========== VIDEO ENCODER RESULT ==========")

    print("Modality:", result["modality"])

    print(
        "Number of sampled frames:",
        len(result["frame_features"])
    )

    print(
        "VideoMAE embedding dimensions:",
        len(result["videomae_embedding"])
    )

    print("\nFrame Analysis:")

    for frame in result["frame_features"]:

        print("\nTimestamp:", frame["timestamp"])

        for concept, score in frame["concept_scores"].items():

            print(f"{concept}: {score:.4f}")

    print("\nVideo processing completed!")
