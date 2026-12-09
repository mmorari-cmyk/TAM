import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from etapas.etapa_2_modelo_ml import (
    _embed_with_cache,
    _score_candidate_against_vacancy,
    _term_in_text,
    classify_stage2_verdict,
    compute_semantic_vectors,
)


class TestStage2VerdictAndFeatures(unittest.TestCase):
    """Verify Stage 2 verdict boundaries, token matching, and fallback vectorization."""

    def test_verdict_high_affinity_low_uncertainty_approved(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.82, uncertainty=0.10, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "aprobado_filtro_1")
        self.assertFalse(unc_high)

    def test_verdict_high_affinity_high_uncertainty_passes_for_validation(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.85, uncertainty=0.28, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "pasa_por_incertidumbre")
        self.assertTrue(unc_high)

    def test_verdict_medium_affinity_high_uncertainty_passes(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.66, uncertainty=0.25, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "pasa_por_incertidumbre")
        self.assertTrue(unc_high)

    def test_verdict_medium_affinity_low_uncertainty_rejected(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.66, uncertainty=0.10, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "descartado_filtro_1")
        self.assertFalse(unc_high)

    def test_verdict_low_affinity_high_uncertainty_rejected(self) -> None:
        verdict, unc_high = classify_stage2_verdict(
            affinity=0.40, uncertainty=0.35, threshold=0.70, unc_cutoff=0.22
        )
        self.assertEqual(verdict, "descartado_filtro_1")
        self.assertTrue(unc_high)

    def test_term_in_text_respects_token_boundaries(self) -> None:
        cv_lower = "experiencia en django, react y c++ con python."
        self.assertFalse(_term_in_text("go", cv_lower))
        self.assertFalse(_term_in_text("c", cv_lower))
        self.assertTrue(_term_in_text("c++", cv_lower))
        self.assertTrue(_term_in_text("python", cv_lower))

    def test_score_candidate_feature_bounds(self) -> None:
        feat, xai = _score_candidate_against_vacancy(
            cv_md="Ingeniero con experiencia en Python, C++ y Docker.",
            sim_global_val=0.75,
            sim_blocks_row=np.array([0.6, 0.8], dtype=np.float32),
            vacancy_terms=["python", "go", "c++", "docker"],
        )
        self.assertEqual(len(feat), 4)
        self.assertTrue(all(0.0 <= val <= 1.0 for val in feat))
        self.assertEqual(xai["terminos_coincidentes"], ["python", "c++", "docker"])
        self.assertEqual(xai["terminos_faltantes"], ["go"])

    def test_compute_semantic_vectors_requires_embedder(self) -> None:
        texts = [
            "Ingeniero de sistemas con experiencia en Python y ML",
            "Desarrollador Python con experiencia en modelos de aprendizaje",
        ]
        with self.assertRaises(RuntimeError):
            compute_semantic_vectors(texts, embedder=None, embed_model=None)

    def test_compute_semantic_vectors_raises_when_embedder_fails(self) -> None:
        class _FailingEmbedder:
            def embed_documents(self, docs: list[str]) -> list[list[float]]:
                raise ConnectionError("Ollama no responde")

        with self.assertRaises(RuntimeError) as ctx:
            compute_semantic_vectors(["texto único no cacheado 12345"], embedder=_FailingEmbedder(), embed_model="nomic")
        self.assertIn("nomic", str(ctx.exception))

    def test_embed_with_cache_avoids_reembedding_cached_texts(self) -> None:
        class _CountingEmbedder:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            def embed_documents(self, docs: list[str]) -> list[list[float]]:
                self.calls.append(docs)
                return [[float(len(d)), 1.0] for d in docs]

        embedder = _CountingEmbedder()
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_file = Path(tmp_dir) / "embed_cache.joblib"
            first = _embed_with_cache(["cv uno", "cv dos"], embedder, "nomic", cache_path=cache_file)
            second = _embed_with_cache(["cv uno", "cv dos"], embedder, "nomic", cache_path=cache_file)
            self.assertEqual(first, second)
            self.assertEqual(len(embedder.calls), 1)
            third = _embed_with_cache(["cv uno", "cv tres"], embedder, "nomic", cache_path=cache_file)
            self.assertEqual(len(embedder.calls), 2)
            self.assertEqual(embedder.calls[1], ["cv tres"])
            self.assertEqual(len(third), 2)


if __name__ == "__main__":
    unittest.main()
