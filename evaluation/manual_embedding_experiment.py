
import numpy as np
import torch
import torch.nn.functional as F

from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from backend.core.config import settings

MODEL_NAME = settings.embedding_model_name
MODEL_REVISION = settings.embedding_model_revision


def main() -> None:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    sentences = [
        "Machine learning algorithms learn patterns from data.",
        "Deep neural networks learn complex representations.",
        "Cooking pasta requires boiling water.",
        "Semantic search.",
    ]

    print("LOADING TOKENIZER AND ENCODER")
    print("-" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )

    encoder = AutoModel.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )

    encoder.to("cpu")
    encoder.eval()

    print("Model:", MODEL_NAME)
    print("Revision:", MODEL_REVISION)
    print("Architecture:", type(encoder).__name__)

    print("\nTOKENIZATION")
    print("-" * 60)

    inputs = tokenizer(
        sentences,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    if inputs["input_ids"].shape[1] > 512:
        raise ValueError("Input exceeds model capacity.")

    print("Input IDs shape:", inputs["input_ids"].shape)
    print("Attention mask shape:", inputs["attention_mask"].shape)

    for index, sentence in enumerate(sentences):
        tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][index].tolist()
        )

        print(f"\nSentence {index + 1}: {sentence}")
        print("Tokens:", tokens)
        print(
            "Attention mask:",
            inputs["attention_mask"][index].tolist(),
        )

    print("\nMANUAL FORWARD PASS")
    print("-" * 60)

    with torch.inference_mode():
        outputs = encoder(**inputs)

        hidden_states = outputs.last_hidden_state

        cls_embeddings = hidden_states[:, 0,:]

        normalized_embeddings = F.normalize(
            cls_embeddings,
            p=2,
            dim=1,
        )

    print("Hidden states shape:", hidden_states.shape)
    print("CLS embeddings shape:", cls_embeddings.shape)

    print(
        "Original CLS norms:",
        torch.linalg.vector_norm(
            cls_embeddings,
            dim=1,
        ).tolist(),
    )

    print(
        "Normalized CLS norms:",
        torch.linalg.vector_norm(
            normalized_embeddings,
            dim=1,
        ).tolist(),
    )

    manual_embeddings = normalized_embeddings.cpu().numpy()

    # Release the first model before loading another.
    del outputs
    del hidden_states
    del cls_embeddings
    del normalized_embeddings
    del encoder

    print("\nSENTENCE TRANSFORMERS COMPARISON")
    print("-" * 60)

    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )

    model.eval()

    with torch.inference_mode():
        reference_embeddings = model.encode(
            sentences,
            batch_size=4,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    differences = np.abs(
        manual_embeddings - reference_embeddings
    )

    row_similarities = np.sum(
        manual_embeddings * reference_embeddings,
        axis=1,
    )

    print("Manual embedding shape:", manual_embeddings.shape)
    print("Reference embedding shape:", reference_embeddings.shape)

    print(
        "Maximum absolute difference:",
        float(differences.max()),
    )

    print(
        "Mean absolute difference:",
        float(differences.mean()),
    )

    print(
        "Corresponding vector similarities:",
        row_similarities,
    )

    print("\nMANUAL SIMILARITY MATRIX")
    print("-" * 60)

    similarity_matrix = (
        manual_embeddings @ manual_embeddings.T
    )

    print(np.round(similarity_matrix, 6))

    checks = {
        "Correct hidden dimension":
            manual_embeddings.shape == (4, 384),

        "All values finite":
            bool(np.isfinite(manual_embeddings).all()),

        "Manual vectors normalized":
            bool(np.allclose(
                np.linalg.norm(manual_embeddings, axis=1),
                1.0,
                atol=1e-5,
            )),

        "Manual and reference embeddings match":
            bool(np.allclose(
                manual_embeddings,
                reference_embeddings,
                atol=1e-5,
                rtol=1e-4,
            )),

        "Corresponding vector similarities near one":
            bool(np.allclose(
                row_similarities,
                1.0,
                atol=1e-5,
            )),

        "Similarity matrix symmetric":
            bool(np.allclose(
                similarity_matrix,
                similarity_matrix.T,
                atol=1e-5,
            )),
    }

    print("\nVALIDATION CHECKS")
    print("-" * 60)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(f"\nChecks passed: {sum(checks.values())}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
