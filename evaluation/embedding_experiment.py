
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"


def main() -> None:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    print("Loading embedding model...")

    start = perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )

    model.eval()

    load_seconds = perf_counter() - start

    sentences = [
        "Machine learning algorithms learn patterns from data.",
        "Artificial intelligence models identify relationships in datasets.",
        "Deep neural networks can learn complex representations.",
        "The chef prepared a delicious Italian dinner.",
        "Cooking pasta requires boiling water.",
        "Machine learning algorithms learn patterns from data.",
    ]

    print("\nMODEL INFORMATION")
    print("-" * 60)

    print("Model:", MODEL_NAME)
    print("Device:", model.device)
    print("Dimensions:", model.get_embedding_dimension())
    print("Maximum sequence length:", model.max_seq_length)
    print("Loading time:", round(load_seconds, 4), "seconds")
    print("PyTorch threads:", torch.get_num_threads())

    print("\nGENERATING EMBEDDINGS")
    print("-" * 60)

    start = perf_counter()

    with torch.inference_mode():
        embeddings = model.encode(
            sentences,
            batch_size=4,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    inference_seconds = perf_counter() - start

    norms = np.linalg.norm(embeddings, axis=1)

    print("Input sentences:", len(sentences))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)
    print("Memory usage:", embeddings.nbytes, "bytes")
    print("Inference time:", round(inference_seconds, 4), "seconds")
    print(
        "Throughput:",
        round(len(sentences) / inference_seconds, 2),
        "sentences/second",
    )

    print("All values finite:", np.isfinite(embeddings).all())
    print("Vector norms:", norms)
    print("All vectors normalized:", np.allclose(norms, 1.0, atol=1e-5))

    print("\nFIRST EMBEDDING")
    print("-" * 60)

    print("Sentence:", sentences[0])
    print("First 20 dimensions:")
    print(embeddings[0][:20])

    print("\nCOSINE SIMILARITY MATRIX")
    print("-" * 60)

    similarity_matrix = embeddings @ embeddings.T

    print(np.round(similarity_matrix, 4))

    print("\nPAIRWISE COMPARISONS")
    print("-" * 60)

    comparisons = [
        (0, 1, "Related AI sentences"),
        (0, 2, "Machine learning vs deep learning"),
        (0, 3, "Machine learning vs cooking"),
        (3, 4, "Related cooking sentences"),
        (0, 5, "Identical sentences"),
    ]

    for i, j, description in comparisons:
        print(
            f"{description}: "
            f"{similarity_matrix[i, j]:.6f}"
        )

    print("\nSEMANTIC CHECKS")
    print("-" * 60)

    checks = {
        "Correct embedding shape":
            embeddings.shape == (len(sentences), 384),

        "Finite embedding values":
            bool(np.isfinite(embeddings).all()),

        "FP32 embeddings":
            embeddings.dtype == np.float32,

        "Unit vector norms":
            bool(np.allclose(norms, 1.0, atol=1e-5)),

        "Identical sentence similarity":
            bool(np.isclose(
                similarity_matrix[0, 5],
                1.0,
                atol=1e-5,
            )),

        "Symmetric similarity matrix":
            bool(np.allclose(
                similarity_matrix,
                similarity_matrix.T,
                atol=1e-5,
            )),

        "Related AI text ranks above unrelated text":
            bool(
                similarity_matrix[0, 1]
                > similarity_matrix[0, 3]
            ),

        "Related cooking text ranks above unrelated text":
            bool(
                similarity_matrix[3, 4]
                > similarity_matrix[3, 0]
            ),
    }

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed_count = sum(checks.values())

    print(f"\nChecks passed: {passed_count}/{len(checks)}")

    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
